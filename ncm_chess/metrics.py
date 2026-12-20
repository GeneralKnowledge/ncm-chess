"""Metrics. Family primary score = mean over heads of
micro-F1 (multilabel heads) or balanced accuracy (class heads)."""
from __future__ import annotations

import math

import numpy as np


def micro_f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = float(((y == 1) & (p == 1)).sum())
    fp = float(((y == 0) & (p == 1)).sum())
    fn = float(((y == 1) & (p == 0)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def balanced_accuracy(y: np.ndarray, p: np.ndarray, k: int) -> float:
    accs = [float((p[y == c] == c).mean()) for c in range(k) if (y == c).any()]
    return float(np.mean(accs))


def head_scores(kind: str, k: int, y: np.ndarray, p: np.ndarray) -> dict:
    if kind == "multilabel":
        return {"micro_f1": micro_f1(y, p), "exact_match": float((y == p).all(1).mean()), "primary": micro_f1(y, p)}
    ba = balanced_accuracy(y, p, k)
    return {"accuracy": float((y == p).mean()), "balanced_accuracy": ba, "primary": ba}


def family_scores(heads, ys: dict, ps: dict) -> dict:
    per = {h: head_scores(kind, k, ys[h], ps[h]) for h, (kind, k) in heads.items()}
    return {"heads": per, "primary": float(np.mean([v["primary"] for v in per.values()]))}


# Two-sided 95% t quantiles for n - 1 degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def spread(values: list[float]) -> dict:
    n = len(values)
    m = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else float("nan")
    half = T95.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": m, "sd": sd, "ci95_half_width": half, "min": float(min(values)), "max": float(max(values))}
