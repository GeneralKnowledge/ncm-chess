"""X2 games from prereg/x2.json: speed-shaped arms vs G on the C engine.

Usage: python3 scripts/x2_games.py [primary|nodes|short ...]
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

STAGES = {"primary": (dict(movetime=0.15), 1070001, 200), "nodes": (dict(nodes=400), 1070002, 100),
          "short": (dict(movetime=0.05), 1070003, 100)}
ARMS = ("F1", "F2", "F3")

if __name__ == "__main__":
    ref = ("fast", "G", "runs/fast/G-s1.bin")
    for st in sys.argv[1:] or list(STAGES):
        budget, seed, pairs = STAGES[st]
        openings = pick_openings(seed, pairs)
        for a in ARMS:
            print(st, a, flush=True)
            match(("fast", a, f"runs/fast/{a}-s1.bin"), ref, openings, budget, f"results/x2/{st}/{a}-vs-G.jsonl",
                  recdir=f"data/x2/records/{st}/{a}")
