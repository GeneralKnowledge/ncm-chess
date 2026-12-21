"""X5 rating fit and report (prereg/x5.json)."""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.x5_games import ANCHORS, BUDGETS, NETS  # noqa: E402

REF = "Eth-512"


def load():
    """rows: (opening, player, anchor, score_for_player) per game."""
    rows = []
    for f in glob.glob("results/x5/games/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            me = r["white"] if not r["white"].startswith("Eth") else r["black"]
            opp = r["black"] if me == r["white"] else r["white"]
            s = 0.5 if r["result"] == "1/2-1/2" else float((r["result"] == "1-0") == (r["white"] == me))
            rows.append((r["gid"].split("-")[0], me, opp, s))
    return rows


def fit(rows, names, iters=200):
    """Bradley-Terry on the Elo scale (draws = half points), REF fixed at 0. Damped diagonal Newton steps;
    a weak Gaussian prior (sd 1000 Elo) keeps all-win/all-loss players finite."""
    idx = {n: i for i, n in enumerate(names)}
    a = np.array([idx[r[1]] for r in rows]); b = np.array([idx[r[2]] for r in rows]); s = np.array([r[3] for r in rows])
    k = math.log(10) / 400
    th = np.zeros(len(names))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-k * (th[a] - th[b])))
        g = np.zeros_like(th); h = np.zeros_like(th)
        np.add.at(g, a, k * (s - p)); np.add.at(g, b, -k * (s - p))
        w = k * k * p * (1 - p)
        np.add.at(h, a, w); np.add.at(h, b, w)
        g -= th / 1000 ** 2; h += 1 / 1000 ** 2
        step = np.clip(g / h, -200, 200)
        th += step
        th -= th[idx[REF]]
        if np.abs(step).max() < 0.01:
            break
    return dict(zip(names, th))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def slopes(r):
    x = np.log2(BUDGETS)
    return {net: float(np.polyfit(x, [r[f"{net}-{n}"] for n in BUDGETS], 1)[0]) for net in NETS}


def main():
    rows = load()
    names = sorted({r[1] for r in rows} | {r[2] for r in rows})
    base = fit(rows, names)
    top1 = {net: json.loads(Path(p).read_text())["log"][-1]["val"]["top1"] for net, p in
            {"G1": "runs/x5/G1-s1.json", "F2": "runs/x2/F2-s1.json", "F3": "runs/x2/F3-s1.json", "F1": "runs/x2/F1-s1.json", "G": "runs/x1/G-s1.json"}.items()}
    weakest = min(top1, key=top1.get)
    by_op = defaultdict(list)
    for r in rows:
        by_op[r[0]].append(r)
    ops = sorted(by_op)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2000):
        samp = [x for o in rng.choice(ops, len(ops)) for x in by_op[o]]
        boots.append(fit(samp, names))
    bs = [slopes(b) for b in boots]
    sl = slopes(base)
    ci = lambda v: np.percentile(v, [2.5, 97.5])  # noqa: E731
    con = [b["G"] - b[weakest] for b in bs]
    lo, hi = ci(con)
    verdict = "AMPLIFIES" if lo > 0 else "COMPENSATES" if hi < 0 else "not distinguished"
    order = list(NETS)
    rho = spearman([top1[n] for n in order], [sl[n] for n in order])
    rhos = [spearman([top1[n] for n in order], [b[n] for n in order]) for b in bs]
    L = ["# X5 results: does search amplify net quality or compensate for weak evaluation?", "",
         f"Pre-registered in `prereg/x5.json` (3705acc). {len(rows):,} games. Ratings: Bradley-Terry on the Elo scale, "
         f"Ethereal-512 fixed at 0, 95% intervals from {len(boots)} bootstrap resamples over the 30 openings.", "",
         "## Ratings (anchor-relative Elo)", "", "| Net | Val top-1 | " + " | ".join(f"{n} nodes" for n in BUDGETS) + " | Elo per doubling [95% CI] |",
         "| --- | --- | " + " | ".join("---" for _ in BUDGETS) + " | --- |"]
    for net in sorted(NETS, key=lambda n: top1[n]):
        l2, h2 = ci([b[net] for b in bs])
        L.append(f"| {net} | {top1[net]:.3f} | " + " | ".join(f"{base[f'{net}-{n}']:+.0f}" for n in BUDGETS) + f" | {sl[net]:+.0f} [{l2:+.0f}, {h2:+.0f}] |")
    L += ["", "Anchors: " + ", ".join(f"Ethereal-{a} {base[f'Eth-{a}']:+.0f}" for a in ANCHORS) + ".", "",
          "## Primary contrast", "",
          f"Slope(G) minus slope({weakest}, weakest by validation top-1): {sl['G'] - sl[weakest]:+.0f} Elo per doubling [{lo:+.0f}, {hi:+.0f}].", "",
          f"**Verdict: {verdict}.**", "",
          f"Supporting (descriptive, 5 nets): Spearman(top-1, slope) = {rho:+.2f} [{ci(rhos)[0]:+.2f}, {ci(rhos)[1]:+.2f}].", "",
          "## Secondary", "", "| Net | Nodes to match G at 400 | Gain 100->400 | Gain 800->3200 |", "| --- | --- | --- | --- |"]
    target = base["G-400"]
    for net in sorted(NETS, key=lambda n: top1[n]):
        ys = [base[f"{net}-{n}"] for n in BUDGETS]
        eq = "n/a (is G)" if net == "G" else "not reached"
        if net != "G":
            for i in range(len(BUDGETS) - 1):
                if ys[i] <= target <= ys[i + 1] or ys[i] >= target:
                    if ys[i] >= target:
                        eq = f"<= {BUDGETS[i]}"
                    else:
                        t = (target - ys[i]) / (ys[i + 1] - ys[i])
                        eq = f"{2 ** (math.log2(BUDGETS[i]) + t):,.0f}"
                    break
        L.append(f"| {net} | {eq} | {ys[2] - ys[0]:+.0f} | {ys[5] - ys[3]:+.0f} |")
    Path("results/x5").mkdir(parents=True, exist_ok=True)
    Path("results/x5/ratings.json").write_text(json.dumps(dict(base=base, slopes=sl, top1=top1, contrast=[lo, hi], verdict=verdict), indent=1))
    Path("results/x5/REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
