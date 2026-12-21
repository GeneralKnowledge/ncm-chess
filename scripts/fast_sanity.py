"""F1 sanity pairings from prereg/fast.json: compiled C engine vs Python engine (G seed 1)."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

STAGES = {"F1n": dict(nodes=200), "F1t": dict(movetime=0.15)}

if __name__ == "__main__":
    openings = pick_openings(1060001, 60)
    for st in sys.argv[1:] or list(STAGES):
        print(st, flush=True)
        match(("fast", "G", "runs/fast/G-s1.bin"), ("net", "G", "runs/x1/G-s1.pt"), openings, STAGES[st],
              f"results/fast/{st}.jsonl", recdir=f"data/fast/records/{st}")
