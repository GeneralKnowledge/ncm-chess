"""Train decision-change head D on X1e labels; report validation AUC vs single statistics."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.dchead import root_embedding, root_stats  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.search import Engine  # noqa: E402

STATS = ["top_prior", "prior_gap", "entropy", "uncertainty", "abs_value"]


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    rows = [json.loads(l) for l in open("data/x1/x1e_labels.jsonl")]
    net = Net("G", "runs/x1/G-s1.pt")
    eng = Engine(net, "G")
    X, y, g = [], [], []
    for r in rows:
        b = chess.Board(r["fen"])
        rr = eng.evaluate([b])[0]
        X.append(np.concatenate([root_embedding(net, b), root_stats(rr)]))
        y.append(r["change"]); g.append(r["game"])
    X, y, g = np.array(X, np.float32), np.array(y), np.array(g)
    val = (g % 6) == 0  # split by source game, ~1/6 validation
    mu, sd = X[~val].mean(0), X[~val].std(0) + 1e-6
    Z = (X - mu) / sd
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(Z[~val]), torch.tensor(y[~val], dtype=torch.float32)
    for ep in range(10):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            j = perm[i:i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Xt[j]).squeeze(1), yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv = torch.sigmoid(m(torch.tensor(Z[val])).squeeze(1)).numpy()
        print(ep, "val auc", round(auc(y[val], pv), 4), flush=True)
    w1, b1 = m[0].weight.detach().numpy().T, m[0].bias.detach().numpy()
    w2, b2 = m[2].weight.detach().numpy().T, m[2].bias.detach().numpy()
    Path("runs/x1e").mkdir(parents=True, exist_ok=True)
    np.savez("runs/x1e/D.npz", w1=w1, b1=b1, w2=w2, b2=b2, mu=mu, sd=sd)
    res = dict(n=len(y), n_val=int(val.sum()), change_rate=float(y.mean()), D_val_auc=auc(y[val], pv))
    for k, name in enumerate(STATS):
        s = X[val, 256 + k]
        a = auc(y[val], s)
        res[f"{name}_auc"] = max(a, 1 - a)
        res[f"{name}_direction"] = "+" if a >= 0.5 else "-"
    Path("results/x1e").mkdir(parents=True, exist_ok=True)
    Path("results/x1e/head.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
