"""Fast numpy inference for X1 arms (used by search). Sparse arms run only chosen specialists."""
from __future__ import annotations

import numpy as np
import torch

from . import features as F
from .models import QK, build


def relu(a):
    return np.maximum(a, 0, out=a)


class Net:
    def __init__(self, arm: str, path: str):
        model, _ = build(arm)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        self.arm = arm
        sd = {k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()}
        self.sd = sd
        L = lambda p: (np.ascontiguousarray(sd[p + ".weight"].T), sd[p + ".bias"])  # noqa: E731
        self.L = L
        self.team = arm in ("S", "Hn", "H")
        self.topk = None if arm == "S" else 2 if self.team else None
        self.msg = arm == "H"
        if not self.team:
            self.trunk = [L("trunk.0"), L("trunk.2"), L("trunk.4")]
        else:
            self.gate = [L("gate.0"), L("gate.2")]
            self.specs = []
            for i in range(5):
                p = f"specs.{i}"
                self.specs.append(dict(l1=L(p + ".l1"), l2=L(p + ".l2"), l3=L(p + ".l3"), msg=L(p + ".msg_out") if self.msg else None))
            self.proj = L("proj")
        self.q, self.k, self.v1 = L("main.q"), L("main.k"), L("main.v1")
        self.v2, self.v2b = sd["main.v2"], sd["main.v2b"]
        self.stacks = self.v2.shape[0]

    @staticmethod
    def lin(x, wb):
        return x @ wb[0] + wb[1]

    def embed(self, x):
        n = x.shape[0]
        if not self.team:
            h = x
            for wb in self.trunk:
                h = relu(self.lin(h, wb))
            return h, None
        logits = self.lin(relu(self.lin(x, self.gate[0])), self.gate[1])
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        if self.topk is None:
            mask = np.ones_like(p, dtype=bool)
            w = p
        else:
            top = np.argsort(-logits, 1)[:, : self.topk]
            mask = np.zeros_like(p, dtype=bool)
            np.put_along_axis(mask, top, True, 1)
            w = np.where(mask, p, 0)
            w /= w.sum(1, keepdims=True)
        mixed = np.zeros((n, 128), np.float32)
        h1 = {}
        for i, s in enumerate(self.specs):
            idx = np.nonzero(mask[:, i])[0]
            if len(idx):
                h1[i] = (idx, relu(self.lin(x[idx], s["l1"])))
        if self.msg:
            msgs = np.zeros((n, 5, 16), np.float32)
            for i, (idx, h) in h1.items():
                msgs[idx, i] = self.lin(h, self.specs[i]["msg"])
            total = msgs.sum(1)
            for i, (idx, h) in list(h1.items()):
                h1[i] = (idx, np.concatenate([h, total[idx] - msgs[idx, i]], 1))
        for i, (idx, h) in h1.items():
            s = self.specs[i]
            e = relu(self.lin(relu(self.lin(h, s["l2"])), s["l3"]))
            mixed[idx] += w[idx, i:i + 1] * e
        return relu(self.lin(mixed, self.proj)), w

    def __call__(self, x, stack):
        """x: (n, PLANES) float32. Returns q (n,64,QK), k (n,64,QK), wdl probs (n,3), err (n,), gate."""
        e, gate = self.embed(x)
        n = e.shape[0]
        q = self.lin(e, self.q).reshape(n, 64, QK)
        k = self.lin(e, self.k).reshape(n, 64, QK)
        h = relu(self.lin(e, self.v1)).reshape(n, self.stacks, 64)
        idx = stack if self.stacks > 1 else np.zeros(n, dtype=np.int64)
        out = np.einsum("ni,nio->no", h[np.arange(n), idx], self.v2[idx]) + self.v2b[idx]
        wdl = np.exp(out[:, :3] - out[:, :3].max(1, keepdims=True))
        wdl /= wdl.sum(1, keepdims=True)
        err = 1 / (1 + np.exp(-out[:, 3]))
        return q, k, wdl, err, gate
