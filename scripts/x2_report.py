"""Write results/x2/REPORT.md from games, records, training logs and nps (prereg/x2.json)."""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.models import SHAPES  # noqa: E402
from ncm_chess.x1.stats import summary  # noqa: E402

ARMS = ("F1", "F2", "F3")
STAGE = {"primary": "0.15 s/move (primary)", "short": "0.05 s/move", "nodes": "400 nodes/move"}


def pval(s):  # one-sided, arm better than G
    return 0.5 * math.erfc(((s["score"] - 0.5) / s["se_score"]) / math.sqrt(2))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def nodes(st, arm):
    out = {}
    for f in glob.glob(f"data/x2/records/{st}/{arm}/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            out.setdefault(r["engine"], []).append(r["nodes"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    nps = json.loads(Path("results/x2/nps.json").read_text())
    meta = {a: json.loads(Path(p).read_text()) for a, p in
            [("G", "runs/x1/G-s1.json")] + [(a, f"runs/x2/{a}-s1.json") for a in ARMS]}
    L = ["# X2 results: speed-shaped nets at equal time", "",
         "Pre-registered in `prereg/x2.json` (685eb9c). Reference G seed 1; arms trained with the identical X1 recipe (seed 1). "
         "All games on the compiled C engine (`engine/`), 4 game workers on 4 vCPU.", "",
         "## Nets", "", "| Net | Shape | Params | Val policy top-1 | Val policy loss | Val value loss | Nodes/s (C, 1 core) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for a in ("G",) + ARMS:
        v = meta[a]["log"][-1]["val"]
        shp = "774-480-480-256, hid 64" if a == "G" else "774-{width}-{w2}-{emb}, hid {hid}".format(**SHAPES[a])
        L.append(f"| {a} | {shp} | {meta[a]['params']:,} | {v['top1']:.3f} | {v['pol']:.3f} | {v['val']:.3f} | {nps[a + '-s1']['nodes_per_s']:,} |")
    sums = {}
    for st in ("primary", "short", "nodes"):
        L += ["", f"## {STAGE[st]}", "", "| Arm vs G | Elo [95% CI] | Pairs | W-D-L | Pentanomial | Mean nodes/move arm vs G |",
              "| --- | --- | --- | --- | --- | --- |"]
        for a in ARMS:
            f = f"results/x2/{st}/{a}-vs-G.jsonl"
            if not Path(f).exists():
                continue
            s = summary(f, f"fast-{a}")
            sums[(st, a)] = s
            n = nodes(st, a)
            nn = f"{n.get('fast-' + a, 0):,.0f} vs {n.get('fast-G', 0):,.0f}" if n else ""
            L.append(f"| {a} | {s['elo']:+.0f} [{s['lo']:+.0f}, {s['hi']:+.0f}] | {s['pairs']} | {'-'.join(map(str, s['wdl']))} | {s['penta']} | {nn} |")
        if st == "primary" and all((st, a) in sums for a in ARMS):
            adj = holm([pval(sums[(st, a)]) for a in ARMS])
            passed = [a for a, p in zip(ARMS, adj) if p < 0.05]
            L += ["", "Holm-adjusted one-sided p (arm stronger than G): " + ", ".join(f"{a} {p:.3f}" for a, p in zip(ARMS, adj)) + ".",
                  "", f"**Gate:** {'passed by ' + ', '.join(passed) if passed else 'no arm is stronger than G at equal time (not demonstrated)'}."]
    Path("results/x2/REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
