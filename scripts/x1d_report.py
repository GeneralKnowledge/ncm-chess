"""Write results/x1d/REPORT.md."""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.stats import summary  # noqa: E402

Q = {"Q1": "U vs F (fixed)", "Q2": "U vs K (Lc0-style stopper)", "Q3": "U vs FS (fast/slow)", "Q4": "K vs F", "Q5": "FS vs F"}


def pval(s):
    return 0.5 * math.erfc(((s["score"] - 0.5) / s["se_score"]) / math.sqrt(2))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    cal = json.loads(Path("results/x1d/calibration.json").read_text())
    L = ["# X1d results: search-aware effort controller on G", "",
         "Pre-registered in `prereg/x1d.json` (932dc28). Net: X1 arm G seed 1. Average budget 400 nodes per move. "
         f"Calibration (frozen before games): stopper cap {cal['K']['cap']}, uncertainty scale {cal['U']['scale']:.0f} (nodes = clamp(scale x u, 100, 1600)), fast/slow 1000/200 on 25% of moves.", "",
         "## Games", "", "| Pairing | Question | First policy's Elo [95% CI] | Pairs | W-D-L | Pentanomial |", "| --- | --- | --- | --- | --- | --- |"]
    sums = {}
    for f in sorted(glob.glob("results/x1d/Q*.jsonl")):
        q, a = Path(f).stem.split("-")[0], Path(f).stem.split("-")[1]
        s = summary(f, a)
        sums[q] = s
        if s.get("pairs", 0) >= 2:
            L.append(f"| {q} | {Q[q]} | {s['elo']:+.0f} [{s['lo']:+.0f}, {s['hi']:+.0f}] | {s['pairs']} | {'-'.join(map(str, s['wdl']))} | {s['penta']} |")
    if all(q in sums and sums[q].get("se_score") for q in ("Q1", "Q2", "Q3")):
        adj = holm([pval(sums[q]) for q in ("Q1", "Q2", "Q3")])
        L += ["", "Holm-adjusted one-sided p (U better): " + ", ".join(f"{q} {p:.4f}" for q, p in zip(("Q1", "Q2", "Q3"), adj)) + "."]
    recs = defaultdict(list)
    for f in glob.glob("data/x1/records/X1d/*/*.jsonl"):
        for line in open(f):
            recs[json.loads(line)["engine"]].append(json.loads(line))
    if recs:
        fmean = np.mean([r["nodes"] for r in recs.get("F", [])]) if recs.get("F") else None
        L += ["", "## Budget actually spent in games (validity: within 10% of F)", "", "| Policy | Moves | Mean nodes | Mean seconds | vs F | Search overrode policy |", "| --- | --- | --- | --- | --- | --- |"]
        for p in ("F", "K", "FS", "U"):
            rs = recs.get(p, [])
            if not rs:
                continue
            mn = np.mean([r["nodes"] for r in rs])
            L.append(f"| {p} | {len(rs)} | {mn:.0f} | {np.mean([r['time'] for r in rs]):.3f} | {mn / fmean - 1:+.1%} | {np.mean([r['move'] != r['policy_choice'] for r in rs]):.1%} |")
        rs = recs.get("F", [])
        if rs:
            u = np.array([r["root_uncertainty"] for r in rs])
            ch = np.array([r["move"] != r["policy_choice"] for r in rs])
            qs = np.quantile(u, [0.2, 0.4, 0.6, 0.8])
            bins = np.digitize(u, qs)
            L += ["", "## Does uncertainty mark the moves where search matters? (F games, fixed 400 nodes)", "",
                  "Share of moves where 400-node search chose a different move from the net's first choice, by quintile of the net's predicted uncertainty:", "",
                  "| Uncertainty quintile | 1 (lowest) | 2 | 3 | 4 | 5 (highest) |", "| --- | --- | --- | --- | --- | --- |",
                  "| Search overrode policy | " + " | ".join(f"{ch[bins == i].mean():.1%}" for i in range(5)) + " |"]
    if Path("results/x1d/FINDINGS.md").exists():
        L += ["", Path("results/x1d/FINDINGS.md").read_text()]
    Path("results/x1d/REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
