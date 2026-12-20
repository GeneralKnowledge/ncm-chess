"""Pentanomial pair statistics -> Elo with 95% CI."""
from __future__ import annotations

import json
import math
from collections import defaultdict


def score_for(r, name):
    if r["result"] == "1/2-1/2":
        return 0.5
    win_white = r["result"] == "1-0"
    return 1.0 if (r["white"] == name) == win_white else 0.0


def elo(s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / s - 1)


def summary(path, name):
    rows = [json.loads(l) for l in open(path)]
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["gid"].split("-")[0]].append(score_for(r, name))
    ps = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    n = len(ps)
    if n < 2:
        return dict(pairs=n)
    m = sum(ps) / n
    var = sum((x - m) ** 2 for x in ps) / (n - 1)
    se = math.sqrt(var / n)
    penta = [sum(1 for x in ps if abs(x - k / 4) < 1e-9) for k in range(5)]
    wdl = [sum(1 for r in rows if score_for(r, name) == v) for v in (1.0, 0.5, 0.0)]
    reasons = defaultdict(int)
    for r in rows:
        reasons[r["reason"]] += 1
    return dict(pairs=n, games=len(rows), score=m, elo=elo(m), lo=elo(m - 1.96 * se), hi=elo(m + 1.96 * se),
                se_score=se, penta=penta, wdl=wdl, reasons=dict(reasons))
