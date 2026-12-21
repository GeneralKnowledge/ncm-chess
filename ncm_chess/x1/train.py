"""Train one X1 arm. Same targets, loss weights, data, schedule for every arm."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from . import features as F
from .models import build, count

EPOCHS = 4
BATCH = 1024
LR = 1e-3
AUX_W = 0.5
ERR_W = 1.0
BAL_W = 0.01
ENDGAME_W = 2.0
NPM_ENDGAME = 13


def load(split: str):
    d = np.load(f"data/x1/{split}.npz")
    return {k: d[k] for k in d.files}


def batch(d, idx):
    x = torch.from_numpy(np.unpackbits(d["x"][idx], axis=1)[:, : F.PLANES].astype(np.float32))
    t = {
        "move": torch.from_numpy(d["move"][idx].astype(np.int64)),
        "wdl": torch.from_numpy(d["wdl"][idx].astype(np.int64)),
        "stack": torch.from_numpy(d["stack"][idx].astype(np.int64)),
        "endgame": torch.from_numpy((d["npm"][idx] <= NPM_ENDGAME).astype(np.float32)),
    }
    for h in F.MULTI:
        t[h] = torch.from_numpy(np.unpackbits(d[h][idx], axis=1)[:, :64].astype(np.float32))
    for h in F.CLASS:
        t[h] = torch.from_numpy(d[h][idx].astype(np.int64))
    return x, t


def losses(out, t):
    pol = Fn.cross_entropy(out["pol"], t["move"])
    vw = 1.0 + (ENDGAME_W - 1.0) * t["endgame"]
    val = (Fn.cross_entropy(out["wdl"], t["wdl"], reduction="none") * vw).sum() / vw.sum()
    p = torch.softmax(out["wdl"], -1).detach()
    q = p[:, 2] - p[:, 0]
    qt = t["wdl"].float() - 1.0
    err = Fn.mse_loss(out["err"], (q - qt) ** 2 / 4.0)
    aux = []
    for h in F.MULTI:
        aux.append(Fn.binary_cross_entropy_with_logits(out["aux"][h], t[h]))
    for h in F.CLASS:
        aux.append(Fn.cross_entropy(out["aux"][h], t[h]))
    aux = torch.stack(aux).mean()
    total = pol + val + ERR_W * err + AUX_W * aux + BAL_W * out.get("balance", torch.tensor(0.0))
    return total, dict(pol=pol.item(), val=val.item(), err=err.item(), aux=aux.item())


@torch.no_grad()
def evaluate(model, d, n=50000):
    model.eval()
    idx = np.arange(min(n, len(d["wdl"])))
    tot, top1, cnt = {}, 0, 0
    for s in range(0, len(idx), 4096):
        x, t = batch(d, idx[s:s + 4096])
        out = model(x, stack=t["stack"])
        _, parts = losses(out, t)
        k = len(t["wdl"])
        for a, b in parts.items():
            tot[a] = tot.get(a, 0) + b * k
        top1 += (out["pol"].argmax(1) == t["move"]).sum().item()
        cnt += k
    model.train()
    r = {a: b / cnt for a, b in tot.items()}
    r["top1"] = top1 / cnt
    return r


def train(arm: str, seed: int, outdir="runs/x1", epochs: int = EPOCHS, tag: str | None = None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    tr, va = load("train"), load("val")
    model, width = build(arm)
    n = len(tr["wdl"])
    steps_per_epoch = n // BATCH
    total = epochs * steps_per_epoch
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total, pct_start=0.05)
    rng = np.random.default_rng(seed)
    log = []
    t0 = time.time()
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(steps_per_epoch):
            idx = np.sort(perm[s * BATCH:(s + 1) * BATCH])
            x, t = batch(tr, idx)
            out = model(x, stack=t["stack"])
            loss, parts = losses(out, t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 500 == 0:
                print(arm, seed, ep, step, total, {k: round(v, 4) for k, v in parts.items()}, round(time.time() - t0), flush=True)
        v = evaluate(model, va)
        log.append(dict(epoch=ep + 1, val=v, seconds=time.time() - t0))
        print(arm, seed, "VAL", ep + 1, v, flush=True)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    tag = tag or f"{arm}-s{seed}"
    torch.save(model.state_dict(), f"{outdir}/{tag}.pt")
    meta = dict(arm=arm, seed=seed, width=width, params=count(model), epochs=epochs, batch=BATCH, lr=LR, log=log)
    Path(f"{outdir}/{tag}.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    import sys
    train(sys.argv[1], int(sys.argv[2]))
