"""X1e games (prereg/x1e.json)."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

PAIRINGS = {"R1": ("KD", "K"), "R2": ("KD", "KP"), "R3": ("KP", "K")}

if __name__ == "__main__":
    cal = json.loads(Path("results/x1e/calibration.json").read_text())
    keep = ("kind", "label", "scale", "min", "max", "head")
    pol = {k: {kk: vv for kk, vv in cal[k].items() if kk in keep} for k in ("KD", "KP")}
    pol["K"] = dict(kind="K", label="K", cap=json.loads(Path("results/x1d/calibration.json").read_text())["K"]["cap"])
    openings = pick_openings(1010004, 200)
    for q in sys.argv[1:] or list(PAIRINGS):
        a, b = PAIRINGS[q]
        spec = lambda p: ("net", "G", "runs/x1/G-s1.pt", pol[p])  # noqa: E731
        print(q, a, "vs", b, flush=True)
        match(spec(a), spec(b), openings, {}, f"results/x1e/{q}-{a}-vs-{b}.jsonl", recdir=f"data/x1/records/X1e/{q}")
