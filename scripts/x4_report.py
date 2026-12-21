"""Write results/x4/REPORT.md (prereg/x4.json)."""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.stats import score_for, summary  # noqa: E402

STAGES = {"T15": "0.15 s/move (primary)", "T05": "0.05 s/move", "N400": "400 nodes/move (equal-node control)"}


def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / s - 1)


def pair_scores(path, name):
    p = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        p[r["gid"].split("-")[0]].append(score_for(r, name))
    return {k: sum(v) / 2 for k, v in p.items() if len(v) == 2}


def nodes(st, nm):
    v = defaultdict(list)
    for f in glob.glob(f"data/x4/records/{st}/{nm}/*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r.get("nodes") is not None:
                v[r["engine"]].append(r["nodes"])
    return {k: float(np.median(x)) for k, x in v.items()}


def main():
    L = ["# X4 results: does G-q8's equal-time gain transfer to an independent opponent?", "",
         "Pre-registered in `prereg/x4.json` (frozen c01cdbc). Opponent Ethereal 14.00 (commit 96cde8d, sha256 8027a04a..., "
         "bench 4,774,088; Threads 1, Hash 16, MoveOverhead 10 ms), run as a separate UCI process. G-q8 frozen (X3).", "",
         "## Calibration (seed 1090000, 20 pairs per setting, not used in results)", "",
         "| Setting | Our engine | Our score | W-D-L |", "| --- | --- | --- | --- |"]
    for f in sorted(glob.glob("results/x4/calib/time-*.jsonl")):
        s = summary(f, "G-q8")
        L.append(f"| equal time {Path(f).stem.split('-')[1]} s | G-q8 | {s['score']:.1%} | {'-'.join(map(str, s['wdl']))} |")
    for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        f = f"results/x4/calib/nodes-{n}.jsonl"
        if Path(f).exists():
            s = summary(f, "G")
            L.append(f"| Ethereal {n} nodes vs our 0.15 s | G | {s['score']:.1%} | {'-'.join(map(str, s['wdl']))} |")
    L += ["", "No equal-time setting was usable (Ethereal scored above the 90% limit at all three: G-q8 took 0.5 of 120 points), so Ethereal became a "
          "fixed-strength anchor at **512 nodes per move** (float G closest to 35%). Every result below is against that anchor, "
          "not an equal-time head-to-head with Ethereal."]
    rng = np.random.default_rng(0)
    gate = None
    for st, lab in STAGES.items():
        fa, fb = f"results/x4/{st}/G-q8-vs-Eth.jsonl", f"results/x4/{st}/G-vs-Eth.jsonl"
        if not (Path(fa).exists() and Path(fb).exists()):
            continue
        L += ["", f"## {lab}", "", "| Engine | Score vs Ethereal-512 | Elo vs anchor [95% CI] | Pairs | W-D-L | Pentanomial | Median nodes/move ours |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for f, nm in ((fa, "G-q8"), (fb, "G")):
            s = summary(f, nm)
            nd = nodes(st, nm).get(nm)
            L.append(f"| {nm} | {s['score']:.1%} | {s['elo']:+.0f} [{s['lo']:+.0f}, {s['hi']:+.0f}] | {s['pairs']} | {'-'.join(map(str, s['wdl']))} | {s['penta']} | {nd:,.0f} |")
        a, b = pair_scores(fa, "G-q8"), pair_scores(fb, "G")
        keys = sorted(set(a) & set(b))
        A, B = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
        idx = rng.integers(0, len(keys), size=(10000, len(keys)))
        ds = A[idx].mean(1) - B[idx].mean(1)
        de = np.array([elo(x) - elo(y) for x, y in zip(A[idx].mean(1), B[idx].mean(1))])
        d, dE = A.mean() - B.mean(), elo(A.mean()) - elo(B.mean())
        lo, hi = np.percentile(ds, [2.5, 97.5])
        elo_lo, elo_hi = np.percentile(de, [2.5, 97.5])
        L += ["", f"Paired difference G-q8 minus G over {len(keys)} shared openings: score {d:+.3f} [{lo:+.3f}, {hi:+.3f}], "
              f"Elo {dE:+.0f} [{elo_lo:+.0f}, {elo_hi:+.0f}] (bootstrap over openings, 10,000 resamples)."]
        if st == "T15":
            gate = lo > 0
    if gate is not None:
        L += ["", f"**Gate (T15): {'passed' if gate else 'not passed'}.** "
              + ("The equal-time gain transfers to an independent opponent." if gate else "Transfer not demonstrated.")]
    L += ["", "## Findings", "",
          "1. **The equal-time gain transfers, but it is much smaller than in self-play.** Against the same independent anchor, "
          "G-q8 is about +94 Elo [+41, +146] stronger than float G at 0.15 s and +92 [+28, +159] at 0.05 s, against +470 and "
          "+503 in X3's G-q8 vs G games. Self-play between near-identical nets overstated the gain about fivefold.",
          "2. **The gain comes from speed, not from quantisation changing play.** At equal nodes the difference is +36 [-98, +180], "
          "indistinguishable from zero (100 pairs, wide interval).",
          "3. **These are anchor results, not a head-to-head with Ethereal.** At equal time Ethereal (about 26x the nodes/s, "
          "classical evaluation) wins almost every game; both of our engines are well below it. The anchor is Ethereal limited "
          "to 512 nodes per move. The Elo numbers measure distance to that anchor and are not ratings.",
          "4. **Time scaling against the anchor:** tripling time (0.05 to 0.15 s) is worth about +100 Elo for each engine, "
          "and G-q8 at 0.05 s (-233) is about as strong as float G at 0.15 s (-225): a 3x speed-up buys about what 3x time buys."]
    Path("results/x4/REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
