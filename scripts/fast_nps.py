"""Nodes/s of the C engine for exported nets: 2,000-node searches from 30 book openings, one core."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.fast import FastEngine  # noqa: E402
from ncm_chess.x1.games import pick_openings  # noqa: E402

out = {}
ops = pick_openings(1060009, 30)
for name in sys.argv[1:]:
    q8 = name.endswith("-q8")  # same weights, int8 dense layers (X3)
    e = FastEngine(f"runs/fast/{name.removesuffix('-q8')}.bin", name, int8=q8)
    e.search(chess.Board(ops[0]), nodes=2000)  # warm
    nodes, t0 = 0, time.perf_counter()
    for op in ops:
        _, r = e.search(chess.Board(op), nodes=2000)
        nodes += r["nodes"]
    dt = time.perf_counter() - t0
    out[name] = dict(nodes_per_s=round(nodes / dt), us_per_node=round(1e6 * dt / nodes, 2))
    print(name, out[name], flush=True)
dest = Path(sys.argv[0]).parent.parent / ("results/x3/nps.json" if any(n.endswith("-q8") for n in out) else "results/x2/nps.json")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1))
