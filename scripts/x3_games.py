"""X3 games from prereg/x3.json: int8 G vs float G on the C engine."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

STAGES = {"primary": (dict(movetime=0.15), 1080001, 200), "nodes": (dict(nodes=400), 1080002, 100),
          "short": (dict(movetime=0.05), 1080003, 100)}

if __name__ == "__main__":
    a, ref = ("fast", "G-q8", "runs/fast/G-s1.bin"), ("fast", "G", "runs/fast/G-s1.bin")
    for st in sys.argv[1:] or list(STAGES):
        budget, seed, pairs = STAGES[st]
        print(st, flush=True)
        match(a, ref, pick_openings(seed, pairs), budget, f"results/x3/{st}/G-q8-vs-G.jsonl", recdir=f"data/x3/records/{st}")
