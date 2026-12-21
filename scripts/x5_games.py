"""X5 (prereg/x5.json): every (net, node budget) player vs every node-limited Ethereal anchor, 30 openings x 2 colours."""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.games import match, pick_openings  # noqa: E402

ETH = "/tmp/Ethereal/src/Ethereal"
NETS = {"G1": ("G", "runs/fast/G1-s1.bin"), "F2": ("F2", "runs/fast/F2-s1.bin"), "F3": ("F3", "runs/fast/F3-s1.bin"),
        "F1": ("F1", "runs/fast/F1-s1.bin"), "G": ("G", "runs/fast/G-s1.bin")}
BUDGETS = (100, 200, 400, 800, 1600, 3200)
ANCHORS = (32, 128, 512, 2048)

if __name__ == "__main__":
    ops = pick_openings(1100001, 30)
    for net, (arm, binf) in NETS.items():
        for n in BUDGETS:
            for a in ANCHORS:
                me = ("fast", arm, binf, {"label": f"{net}-{n}", "nodes": n})
                opp = ("uci", ETH, {"label": f"Eth-{a}", "nodes": a, "options": {"MoveOverhead": 10}})
                out = f"results/x5/games/{net}-{n}-vs-Eth-{a}.jsonl"
                if Path(out).exists() and sum(1 for _ in open(out)) >= 60:
                    continue
                print(net, n, a, flush=True)
                match(me, opp, ops, {}, out, recdir=f"data/x5/records/{net}-{n}-{a}")
