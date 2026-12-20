"""X1d games: effort policies on net G (prereg/x1d.json)."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

PAIRINGS = {"Q1": ("U", "F"), "Q2": ("U", "K"), "Q3": ("U", "FS"), "Q4": ("K", "F"), "Q5": ("FS", "F")}

if __name__ == "__main__":
    cal = json.loads(Path("results/x1d/calibration.json").read_text())
    pol = {k: {kk: vv for kk, vv in v.items() if kk in ("kind", "label", "nodes", "cap", "slow", "fast", "scale", "min", "max")}
           for k, v in cal.items() if isinstance(v, dict)}
    openings = pick_openings(1010003, 200)
    for q in sys.argv[1:] or list(PAIRINGS):
        a, b = PAIRINGS[q]
        spec = lambda p: ("net", "G", "runs/x1/G-s1.pt", pol[p])  # noqa: E731
        print(q, a, "vs", b, flush=True)
        match(spec(a), spec(b), openings, {}, f"results/x1d/{q}-{a}-vs-{b}.jsonl", recdir=f"data/x1/records/X1d/{q}")
