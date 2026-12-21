"""X1 arms: G, Gs, S, Hn, H. All share heads and targets; they differ in routing."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .features import AUX_HEADS, PLANES, SPECIALISTS

EMB = 256   # shared embedding the main heads read
QK = 8      # low-rank policy: logit(from,to) = q[from] . k[to]
SPEC_EMB = 128
MSG = 16


def aux_out(name):
    kind, n, _ = AUX_HEADS[name]
    return n


class MainHeads(nn.Module):
    def __init__(self, stacks: int = 1, emb: int = EMB, hid: int = 64):
        super().__init__()
        self.q = nn.Linear(emb, 64 * QK)
        self.k = nn.Linear(emb, 64 * QK)
        self.promo = nn.Linear(emb, 1)  # bias for under-promotions
        self.stacks, self.hid = stacks, hid
        self.v1 = nn.Linear(emb, hid * stacks)
        self.v2 = nn.Parameter(torch.randn(stacks, hid, 4) * 0.05)  # 3 WDL + 1 error
        self.v2b = nn.Parameter(torch.zeros(stacks, 4))

    def forward(self, e, stack=None):
        n = e.shape[0]
        q = self.q(e).view(n, 64, QK)
        k = self.k(e).view(n, 64, QK)
        pol = torch.bmm(q, k.transpose(1, 2)).view(n, 4096)
        h = Fn.relu(self.v1(e)).view(n, self.stacks, self.hid)
        if self.stacks == 1:
            idx = torch.zeros(n, dtype=torch.long, device=e.device)
        else:
            idx = stack.long()
        hs = h[torch.arange(n), idx]
        out = torch.einsum("ni,nio->no", hs, self.v2[idx]) + self.v2b[idx]
        wdl = out[:, :3]
        err = torch.sigmoid(out[:, 3])
        return pol, wdl, err, self.promo(e).squeeze(1)


class AuxHeads(nn.Module):
    def __init__(self, dim, names):
        super().__init__()
        self.heads = nn.ModuleDict({n: nn.Linear(dim, aux_out(n)) for n in names})

    def forward(self, e):
        return {n: h(e) for n, h in self.heads.items()}


class General(nn.Module):
    """G (stacks=1), Gs (stacks=8) and the X2 speed-shaped variants (w2, emb, hid smaller)."""

    def __init__(self, width: int, stacks: int = 1, w2: int | None = None, emb: int = EMB, hid: int = 64):
        super().__init__()
        w2 = w2 or width
        self.trunk = nn.Sequential(nn.Linear(PLANES, width), nn.ReLU(), nn.Linear(width, w2), nn.ReLU(), nn.Linear(w2, emb), nn.ReLU())
        self.main = MainHeads(stacks, emb, hid)
        self.aux = AuxHeads(emb, list(AUX_HEADS))

    def forward(self, x, stack=None, **_):
        e = self.trunk(x)
        pol, wdl, err, promo = self.main(e, stack)
        return dict(pol=pol, wdl=wdl, err=err, promo=promo, aux=self.aux(e), gate=None)


class Specialist(nn.Module):
    def __init__(self, width: int, name: str, msg: bool):
        super().__init__()
        self.l1 = nn.Linear(PLANES, width)
        self.msg_out = nn.Linear(width, MSG) if msg else None
        self.l2 = nn.Linear(width + (MSG if msg else 0), width)
        self.l3 = nn.Linear(width, SPEC_EMB)
        self.aux = AuxHeads(SPEC_EMB, [n for n, v in AUX_HEADS.items() if v[2] == name])


class Team(nn.Module):
    """S (dense gate, no messages), Hn (top-2, no messages), H (top-2 + messages)."""

    def __init__(self, width: int, topk: int | None, msg: bool):
        super().__init__()
        self.topk, self.msg = topk, msg
        self.specs = nn.ModuleList([Specialist(width, s, msg) for s in SPECIALISTS])
        self.gate = nn.Sequential(nn.Linear(PLANES, 64), nn.ReLU(), nn.Linear(64, len(SPECIALISTS)))
        self.proj = nn.Linear(SPEC_EMB, EMB)
        self.main = MainHeads(1)

    def gate_weights(self, x):
        logits = self.gate(x)
        probs = torch.softmax(logits, -1)
        if self.topk is None:
            return probs, probs, torch.ones_like(probs, dtype=torch.bool)
        top = torch.topk(logits, self.topk, -1).indices
        mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, top, True)
        w = torch.where(mask, probs, torch.zeros_like(probs))
        w = w / w.sum(-1, keepdim=True)
        return w, probs, mask

    def forward(self, x, train_all: bool = True, **_):
        w, probs, mask = self.gate_weights(x)
        h1 = [Fn.relu(s.l1(x)) for s in self.specs]
        if self.msg:
            msgs = torch.stack([s.msg_out(h) for s, h in zip(self.specs, h1)], 1)  # n,5,MSG
            msgs = msgs * mask.unsqueeze(-1)
            total = msgs.sum(1, keepdim=True)
            inbox = total - msgs  # sum of the OTHER active specialists' messages
            h1 = [torch.cat([h, inbox[:, i]], -1) for i, h in enumerate(h1)]
        embs, aux = [], {}
        for s, h in zip(self.specs, h1):
            e = Fn.relu(s.l3(Fn.relu(s.l2(h))))
            embs.append(e)
            aux.update(s.aux(e))  # aux heads always trained on every specialist (equal signals)
        E = torch.stack(embs, 1)
        mixed = (w.unsqueeze(-1) * E).sum(1)
        pol, wdl, err, promo = self.main(Fn.relu(self.proj(mixed)))
        # switch-style load balancing: fraction routed x mean prob
        frac = mask.float().mean(0)
        balance = len(self.specs) * (frac * probs.mean(0)).sum() / (self.topk or len(self.specs))
        return dict(pol=pol, wdl=wdl, err=err, promo=promo, aux=aux, gate=w, balance=balance)


def count(m):
    return sum(p.numel() for p in m.parameters())


# X2 speed-shaped arms (prereg/x2.json): fixed shapes, first layer runs incrementally in the C engine
SHAPES = {"F1": dict(width=768, w2=128, emb=128, hid=64), "F2": dict(width=512, w2=64, emb=64, hid=32),
          "F3": dict(width=1024, w2=64, emb=64, hid=32)}


def build(arm: str, target: int = 1_100_000):
    if arm in SHAPES:
        return General(**SHAPES[arm]), SHAPES[arm]["width"]

    def make(w):
        return {"G": lambda: General(w, 1), "Gs": lambda: General(w, 8), "S": lambda: Team(w, None, False),
                "Hn": lambda: Team(w, 2, False), "H": lambda: Team(w, 2, True)}[arm]()
    lo, hi = 8, 2048
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(make(mid)) <= target:
            lo = mid
        else:
            hi = mid - 1
    return make(lo), lo


if __name__ == "__main__":
    for a in ["G", "Gs", "S", "Hn", "H", *SHAPES]:
        m, w = build(a)
        print(a, w, count(m))
