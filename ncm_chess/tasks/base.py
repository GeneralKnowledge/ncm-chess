"""Common interface for task families.

A family defines heads (what is predicted), an exact labeller, an independent
checker that recomputes the labels another way, and a position sampler.
Head kinds: ("multilabel", n) = n independent bits; ("class", n) = one of n classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import chess

import random

from ..positions import position_key, random_position, sample_positions

Labels = dict[str, object]  # head -> list[int] (multilabel) or int (class)


@dataclass
class Family:
    name: str
    title: str
    heads: dict[str, tuple[str, int]]
    label: Callable[[chess.Board], Labels]
    check: Callable[[chess.Board], Labels]
    sample: Callable[[int, int, set[str] | None], list[chess.Board]] = field(default=sample_positions)
    version: str = "1"


def bits(squares) -> list[int]:
    v = [0] * 64
    for s in squares:
        v[s] = 1
    return v


def balanced_sampler(label: Callable[[chess.Board], Labels], head: str, shares: dict[int, float]):
    """Sampler that fills fixed class quotas for one head by rejection.

    Keeps the natural rate of each class in `stats` so reports can give it.
    """
    stats = {"draws": 0, "counts": {}}

    def sample(seed: int, n: int, exclude: set[str] | None = None) -> list[chess.Board]:
        stats["draws"], stats["counts"] = 0, {}
        rng = random.Random(seed)
        seen = set(exclude or ())
        quota = {c: int(round(n * s)) for c, s in shares.items()}
        quota[max(quota)] += n - sum(quota.values())
        got: dict[int, list[chess.Board]] = {c: [] for c in quota}
        while any(len(got[c]) < quota[c] for c in quota):
            b = random_position(rng)
            k = position_key(b)
            if k in seen:
                continue
            c = int(label(b)[head])
            stats["draws"] += 1
            stats["counts"][c] = stats["counts"].get(c, 0) + 1
            if len(got[c]) < quota[c]:
                got[c].append(b)
                seen.add(k)
        out = [b for c in got for b in got[c]]
        rng.shuffle(out)
        return out

    sample.stats = stats
    return sample
