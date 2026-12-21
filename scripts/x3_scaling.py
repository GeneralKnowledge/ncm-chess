"""X3 exploratory (not pre-registered as a gate): how much is extra search worth for float G?
G at 800 and 1600 nodes vs G at 400 nodes, 100 pairs each, openings seed 1080004."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

if __name__ == "__main__":
    ops = pick_openings(1080004, 100)
    base = ("fast", "G", "runs/fast/G-s1.bin", {"label": "G-400", "nodes": 400})
    for n in (800, 1600):
        print(n, flush=True)
        match(("fast", "G", "runs/fast/G-s1.bin", {"label": f"G-{n}", "nodes": n}), base, ops, {}, f"results/x3/scaling/G-{n}-vs-G-400.jsonl",
              recdir=f"data/x3/records/scaling/{n}")
