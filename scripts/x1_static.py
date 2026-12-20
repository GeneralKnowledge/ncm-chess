"""X1a static screen on the test split (screening only, no promotion)."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread: games run 4 in parallel

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1 import features as F  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.models import build  # noqa: E402
from ncm_chess.x1.train import batch, load  # noqa: E402

ARMS = ["G", "Gs", "S", "Hn", "H"]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def bal_acc(y, p, n):
    accs = [(p[y == c] == c).mean() for c in range(n) if (y == c).any()]
    return float(np.mean(accs))


def micro_f1(y, p):
    tp = (y * p).sum(); fp = ((1 - y) * p).sum(); fn = (y * (1 - p)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


@torch.no_grad()
def static(arm, seed, te):
    torch.set_num_threads(4)
    model, _ = build(arm)
    model.load_state_dict(torch.load(f"runs/x1/{arm}-s{seed}.pt"))
    model.eval()
    n = len(te["wdl"])
    top1 = 0; vl = 0.0; wacc = 0; perr, aerr = [], []
    aux_p = {h: [] for h in F.AUX_HEADS}; aux_y = {h: [] for h in F.AUX_HEADS}
    gates = []
    for s in range(0, n, 4096):
        idx = np.arange(s, min(n, s + 4096))
        x, t = batch(te, idx)
        o = model(x, stack=t["stack"])
        top1 += (o["pol"].argmax(1) == t["move"]).sum().item()
        vl += torch.nn.functional.cross_entropy(o["wdl"], t["wdl"], reduction="sum").item()
        wacc += (o["wdl"].argmax(1) == t["wdl"]).sum().item()
        p = torch.softmax(o["wdl"], -1)
        q = p[:, 2] - p[:, 0]
        perr.append(o["err"].numpy()); aerr.append(((q - (t["wdl"].float() - 1)) ** 2 / 4).numpy())
        for h in F.MULTI:
            aux_p[h].append((o["aux"][h] > 0).float().numpy()); aux_y[h].append(t[h].numpy())
        for h in F.CLASS:
            aux_p[h].append(o["aux"][h].argmax(1).numpy()); aux_y[h].append(t[h].numpy())
        if o["gate"] is not None:
            gates.append(o["gate"].numpy())
    perr, aerr = np.concatenate(perr), np.concatenate(aerr)
    aux = {}
    for h, (kind, k, owner) in F.AUX_HEADS.items():
        y, p = np.concatenate(aux_y[h]), np.concatenate(aux_p[h])
        aux[h] = micro_f1(y, p) if kind == "multi" else bal_acc(y, p, k)
    # error-head calibration: decile of predicted error vs mean actual error
    order = np.argsort(perr)
    deciles = [float(aerr[c].mean()) for c in np.array_split(order, 10)]
    r = dict(arm=arm, seed=seed, n=n, top1=top1 / n, value_loss=vl / n, wdl_acc=wacc / n,
             err_spearman=spearman(perr, aerr), err_deciles_actual=deciles, aux=aux,
             aux_by_owner={o: float(np.mean([aux[h] for h, v in F.AUX_HEADS.items() if v[2] == o])) for o in F.SPECIALISTS})
    if gates:
        g = np.concatenate(gates)
        r["gate_mean"] = g.mean(0).round(4).tolist()
        r["gate_entropy"] = float((-(g * np.log(g + 1e-9)).sum(1)).mean())
        npm = te["npm"][:n]
        r["gate_mean_endgame"] = g[npm <= 13].mean(0).round(4).tolist()
        r["gate_mean_middlegame"] = g[npm > 30].mean(0).round(4).tolist()
    # practical speed: numpy inference, batch 1 and 8, 1 thread
    torch.set_num_threads(1)
    net = Net(arm, f"runs/x1/{arm}-s{seed}.pt")
    xs = np.unpackbits(te["x"][:800], axis=1)[:, :F.PLANES].astype(np.float32)
    st = te["stack"][:800].astype(np.int64)
    for bs in (1, 8):
        t0 = time.perf_counter()
        for i in range(0, 800, bs):
            net(xs[i:i + bs], st[i:i + bs])
        r[f"us_per_pos_b{bs}"] = (time.perf_counter() - t0) / 800 * 1e6
    return r


if __name__ == "__main__":
    te = load("test")
    out = []
    for seed in (1, 2):
        for arm in ARMS:
            if Path(f"runs/x1/{arm}-s{seed}.pt").exists():
                r = static(arm, seed, te)
                print(json.dumps({k: v for k, v in r.items() if k not in ("aux", "err_deciles_actual")}), flush=True)
                out.append(r)
    Path("results/x1").mkdir(parents=True, exist_ok=True)
    Path("results/x1/static.json").write_text(json.dumps(out, indent=1))
