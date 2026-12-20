"""Run X1b (equal nodes) or X1c (equal time) pairings from prereg/x1.json.

Usage: python3 scripts/x1_games.py X1b|X1c [P1 P2 ...]
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread: games run 4 in parallel

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

PAIRINGS = {"P1": ("S", "Gs"), "P2": ("H", "Gs"), "P3": ("H", "Hn"), "P4": ("Gs", "G"), "P5": ("Hn", "S")}
STAGE = {"X1b": (dict(nodes=200), 1010001), "X1c": (dict(movetime=0.15), 1010002)}
PAIRS = 200

if __name__ == "__main__":
    stage = sys.argv[1]
    which = sys.argv[2:] or list(PAIRINGS)
    budget, seed = STAGE[stage]
    openings = pick_openings(seed, PAIRS)
    for p in which:
        a, b = PAIRINGS[p]
        import time
        while not all(Path(f"runs/x1/{x}-s1.pt").exists() for x in (a, b)):
            time.sleep(30)
        spec = lambda arm: ("net", arm, f"runs/x1/{arm}-s1.pt")  # noqa: E731
        out = f"results/x1/{stage}/{p}-{a}-vs-{b}.jsonl"
        print(stage, p, a, "vs", b, flush=True)
        match(spec(a), spec(b), openings, budget, out, recdir=f"data/x1/records/{stage}/{p}")
