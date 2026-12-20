"""Write results/x1/REPORT.md from static.json, game files and decision records."""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.stats import summary  # noqa: E402

GATES = {"P1": "specialisation (S vs Gs)", "P2": "hybrid (H vs Gs)", "P3": "communication (H vs Hn)",
         "P4": "cheap routing (Gs vs G)", "P5": "sparse vs dense (Hn vs S)"}
NAMES = {"G": "G general", "Gs": "Gs general + routed stacks", "S": "S specialists, dense gate", "Hn": "Hn specialists, top-2 gate", "H": "H top-2 + messages"}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0] * len(ps)
    run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def pval(s):
    if not s.get("se_score"):
        return 1.0
    z = (s["score"] - 0.5) / s["se_score"]
    return 0.5 * math.erfc(z / math.sqrt(2))  # one-sided: first-named arm better


def main():
    L = ["# X1 results: general vs specialists vs hybrid", "",
         "NCM Chess v2, experiment X1 (pre-registered in `prereg/x1.json`, commit aeb9d88). Cloud CPU only. "
         "All arms ~1.1M parameters, same data (2.27M positions from 345K Lichess games, both players 2000+), same targets and schedule, same search.", ""]
    st = json.loads(Path("results/x1/static.json").read_text()) if Path("results/x1/static.json").exists() else []
    if st:
        L += ["## X1a static screen (test split, 47,948 positions; screening only)", "",
              "| Arm | Seed | Move top-1 | Value loss | Uncertainty rank corr. | Tactics aux | King aux | Pawns aux | Endgame aux | Positional aux | us/pos (batch 8) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in st:
            a = r["aux_by_owner"]
            L.append(f"| {NAMES[r['arm']]} | {r['seed']} | {r['top1']:.4f} | {r['value_loss']:.4f} | {r['err_spearman']:.3f} | {a['tactics']:.3f} | {a['king']:.3f} | {a['pawns']:.3f} | {a['endgame']:.3f} | {a['positional']:.3f} | {r['us_per_pos_b8']:.0f} |")
        L += ["", "Gate use (seed 1, share of weight per specialist: tactics, king, pawns, endgame, positional):", ""]
        for r in st:
            if r["seed"] == 1 and "gate_mean" in r:
                L.append(f"- {NAMES[r['arm']]}: all {r['gate_mean']}, endgames {r['gate_mean_endgame']}, middlegames {r['gate_mean_middlegame']}")
        L.append("")
    for stage, title in (("X1b", "equal nodes (200 per move)"), ("X1c", "equal time (0.15 s per move)")):
        files = sorted(glob.glob(f"results/x1/{stage}/P*.jsonl"))
        if not files:
            continue
        L += [f"## {stage}: games at {title}", "",
              "| Pairing | Question | First arm's Elo [95% CI] | Pairs | W-D-L (first arm) | Pentanomial 0..2 | Adjudicated |", "| --- | --- | --- | --- | --- | --- | --- |"]
        sums = {}
        for f in files:
            p, a = Path(f).stem.split("-")[0], Path(f).stem.split("-")[1]
            s = summary(f, a)
            sums[p] = s
            if s.get("pairs", 0) < 2:
                continue
            L.append(f"| {p} | {GATES[p]} | {s['elo']:+.0f} [{s['lo']:+.0f}, {s['hi']:+.0f}] | {s['pairs']} | {'-'.join(map(str, s['wdl']))} | {s['penta']} | {s['reasons'].get('ADJUDICATED', 0)} |")
        if "P1" in sums and "P2" in sums and sums["P1"].get("se_score") and sums["P2"].get("se_score"):
            adj = holm([pval(sums["P1"]), pval(sums["P2"])])
            L += ["", f"Holm-adjusted one-sided p (first arm better): P1 {adj[0]:.4f}, P2 {adj[1]:.4f}."]
        L.append("")
    # decision-record summary
    recs = defaultdict(lambda: defaultdict(list))
    for f in glob.glob("data/x1/records/*/*/*.jsonl"):
        stage = f.split("/")[3]
        for line in open(f):
            r = json.loads(line)
            if r.get("engine") in NAMES:
                d = recs[(stage, r["engine"])]
                d["nodes"].append(r["nodes"]); d["time"].append(r["time"]); d["unc"].append(r["root_uncertainty"])
                d["changed"].append(r["move"] != r["policy_choice"])
    if recs:
        L += ["## Decision records (all engine moves)", "", "| Stage | Arm | Moves | Mean nodes | Mean seconds | Search overrode policy | Mean root uncertainty |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for (stage, arm), d in sorted(recs.items()):
            n = len(d["nodes"])
            L.append(f"| {stage} | {arm} | {n} | {sum(d['nodes'])/n:.0f} | {sum(d['time'])/n:.3f} | {sum(d['changed'])/n:.1%} | {sum(d['unc'])/n:.3f} |")
        L.append("")
    Path("results/x1/REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
