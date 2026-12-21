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
    e = FastEngine(f"runs/fast/{name}.bin", name)
    e.search(chess.Board(ops[0]), nodes=2000)  # warm
    nodes, t0 = 0, time.perf_counter()
    for op in ops:
        _, r = e.search(chess.Board(op), nodes=2000)
        nodes += r["nodes"]
    dt = time.perf_counter() - t0
    out[name] = dict(nodes_per_s=round(nodes / dt), us_per_node=round(1e6 * dt / nodes, 2))
    print(name, out[name], flush=True)
Path("results/x2").mkdir(parents=True, exist_ok=True)
Path("results/x2/nps.json").write_text(json.dumps(out, indent=1))
