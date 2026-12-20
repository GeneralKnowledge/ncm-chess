"""Calibrate KD and KP so mean nodes per move = 400 (with smart pruning) on G's X1d positions."""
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
from ncm_chess.x1.effort import search_kwargs  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.search import Engine  # noqa: E402

TARGET, N, SEED = 400, 1000, 1020002
_E = None


def run(args):
    global _E
    if _E is None:
        _E = Engine(Net("G", "runs/x1/G-s1.pt"), "G")
    fen, pol = args
    _, r = _E.search(chess.Board(fen), **search_kwargs(dict(pol, _net=_E.net)))
    return r["nodes"]


def main():
    fens = set()
    for f in sorted(glob.glob("data/x1/records/X1d/*/*.jsonl")):
        for line in open(f):
            fens.add(json.loads(line)["fen"])
    fens = random.Random(SEED).sample(sorted(fens), N)
    out = {"positions": N, "seed": SEED, "target": TARGET}
    with Pool(4) as pool:
        for kind, lo, hi in (("KD", 100.0, 20000.0), ("KP", 50.0, 5000.0)):
            base = dict(kind=kind, label=kind, min=100, max=1600, head="runs/x1e/D.npz")
            trace = []
            for _ in range(14):
                s = (lo * hi) ** 0.5
                m = float(np.mean(pool.map(run, [(f, dict(base, scale=s)) for f in fens])))
                trace.append((s, m))
                print(kind, round(s, 2), m, flush=True)
                if abs(m - TARGET) <= TARGET * 0.01:
                    break
                lo, hi = (s, hi) if m < TARGET else (lo, s)
            s, m = min(trace, key=lambda t: abs(t[1] - TARGET))
            out[kind] = dict(base, scale=s, calib_mean=m, trace=trace)
    Path("results/x1e/calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k in ("KD", "KP")}, indent=1)[:800])


if __name__ == "__main__":
    main()
