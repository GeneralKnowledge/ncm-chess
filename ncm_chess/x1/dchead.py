"""X1e decision-change head D: predicts whether search will change the net's first choice."""
from __future__ import annotations

import numpy as np

from . import features as F


def root_stats(rr) -> np.ndarray:
    """rr = Engine.evaluate result: (moves, priors, value, err, gate, wdl)."""
    p = np.sort(rr[1])[::-1]
    top = p[0]
    gap = p[0] - (p[1] if len(p) > 1 else 0.0)
    ent = float(-(p * np.log(p + 1e-12)).sum())
    return np.array([top, gap, ent, rr[3], abs(rr[2])], np.float32)


class Head:
    def __init__(self, path: str):
        d = np.load(path)
        self.w1, self.b1, self.w2, self.b2 = d["w1"], d["b1"], d["w2"], d["b2"]
        self.mu, self.sd = d["mu"], d["sd"]

    def __call__(self, emb: np.ndarray, stats: np.ndarray) -> float:
        z = (np.concatenate([emb, stats]) - self.mu) / self.sd
        h = np.maximum(z @ self.w1 + self.b1, 0)
        return float(1 / (1 + np.exp(-(h @ self.w2 + self.b2)[0])))


def root_embedding(net, board) -> np.ndarray:
    x = F.planes(F.norm(board)).astype(np.float32)[None]
    e, _ = net.embed(x)
    return e[0]
