"""X4 (prereg/x4.json): G-q8 and float G vs Ethereal 14.00.

Usage: python3 scripts/x4_games.py calib-time | calib-nodes | main ANCHOR_JSON
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

ETH = "/tmp/Ethereal/src/Ethereal"
OPT = {"MoveOverhead": 10}
BIN = "runs/fast/G-s1.bin"


def ours(q8, budget):
    name = "G-q8" if q8 else "G"
    return ("fast", name, BIN, dict(label=name, **budget))


def eth(**lim):
    lab = "Eth-" + (f"n{lim['nodes']}" if "nodes" in lim else f"t{lim['movetime']}")
    return ("uci", ETH, dict(label=lab, options=OPT, **lim))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "calib-time":
        ops = pick_openings(1090000, 20)
        for t in (0.02, 0.05, 0.15):
            print("calib-time", t, flush=True)
            match(ours(True, dict(movetime=t)), eth(movetime=t), ops, {}, f"results/x4/calib/time-{t}.jsonl", recdir=f"data/x4/records/calib/time-{t}")
    elif stage == "calib-nodes":
        ops = pick_openings(1090000, 20)
        for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
            print("calib-nodes", n, flush=True)
            match(ours(False, dict(movetime=0.15)), eth(nodes=n), ops, {}, f"results/x4/calib/nodes-{n}.jsonl", recdir=f"data/x4/records/calib/nodes-{n}")
    elif stage == "main":
        anchor = json.loads(sys.argv[2])  # frozen opponent limit from calibration, e.g. {"nodes": 2048}
        stages = {"T15": (dict(movetime=0.15), 1090001, 200), "T05": (dict(movetime=0.05), 1090002, 200), "N400": (dict(nodes=400), 1090003, 100)}
        for st in sys.argv[3:] or list(stages):
            budget, seed, pairs = stages[st]
            ops = pick_openings(seed, pairs)
            opp = eth(**anchor) if "nodes" in anchor else eth(movetime=budget.get("movetime", anchor["movetime"]))
            for q8 in (True, False):
                nm = "G-q8" if q8 else "G"
                print(st, nm, flush=True)
                match(ours(q8, budget), opp, ops, {}, f"results/x4/{st}/{nm}-vs-Eth.jsonl", recdir=f"data/x4/records/{st}/{nm}")
