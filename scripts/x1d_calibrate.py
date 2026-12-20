"""Calibrate X1d policies to a mean of 400 nodes per move on G's own X1c positions."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glob
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.effort import fs_slow  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.search import Engine  # noqa: E402

TARGET, N, SEED = 400, 1000, 1020001
NET = "runs/x1/G-s1.pt"
_E = None


def eng():
    global _E
    if _E is None:
        _E = Engine(Net("G", NET), "G")
    return _E


def k_nodes(args):
    fen, cap = args
    _, r = eng().search(chess.Board(fen), nodes=cap, smart_prune=True)
    return r["nodes"]


def main():
    fens = []
    for f in sorted(glob.glob("data/x1/records/X1c/*/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("engine") == "G":
                fens.append(r["fen"])
    fens = random.Random(SEED).sample(sorted(set(fens)), N)
    us = np.array([eng().evaluate([chess.Board(f)])[0][3] for f in fens])
    lo, hi = 1.0, 1e6
    for _ in range(60):
        s = (lo * hi) ** 0.5
        m = np.clip(np.round(s * us), 100, 1600).mean()
        lo, hi = (s, hi) if m < TARGET else (lo, s)
    s_u = (lo * hi) ** 0.5
    m_u = float(np.clip(np.round(s_u * us), 100, 1600).mean())
    fs_share = float(np.mean([fs_slow(chess.Board(f)) for f in fens]))
    lo, hi = TARGET, 3000
    trace = []
    with Pool(4) as pool:
        while hi - lo > 8:
            c = (lo + hi) // 2
            m = float(np.mean(pool.map(k_nodes, [(f, c) for f in fens])))
            trace.append((c, m))
            print("K cap", c, "mean", m, flush=True)
            lo, hi = (c, hi) if m < TARGET else (lo, c)
        cap = lo if abs(dict(trace).get(lo, 0) - TARGET) <= abs(dict(trace).get(hi, 1e9) - TARGET) else hi
        m_k = float(np.mean(pool.map(k_nodes, [(f, cap) for f in fens])))
    out = dict(
        positions=N, seed=SEED, target=TARGET,
        U=dict(kind="U", label="U", scale=s_u, min=100, max=1600, calib_mean=m_u,
               u_quantiles=np.quantile(us, [0.1, 0.5, 0.9]).round(4).tolist(),
               share_at_min=float((np.round(s_u * us) <= 100).mean()), share_at_max=float((np.round(s_u * us) >= 1600).mean())),
        K=dict(kind="K", label="K", cap=int(cap), calib_mean=m_k, trace=trace),
        FS=dict(kind="FS", label="FS", slow=1000, fast=200, calib_slow_share=fs_share, calib_mean=fs_share * 1000 + (1 - fs_share) * 200),
        F=dict(kind="F", label="F", nodes=TARGET),
    )
    Path("results/x1d").mkdir(parents=True, exist_ok=True)
    Path("results/x1d/calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
