"""C0 baselines.

B0: the best constant predictor from training-label frequencies (per square for
multilabel heads, majority class for class heads). It answers "does this task
need learning at all?" against the label prior.
B1: one plain network on the planes input, sized to a fixed parameter budget.
This is the engineered equal-size baseline every NCM system is compared with.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

B1_TARGET_PARAMS = 250_000


def out_dim(heads: dict[str, tuple[str, int]]) -> int:
    return sum(n for _, n in heads.values())


def b1_width(in_dim: int, out: int, target: int = B1_TARGET_PARAMS) -> int:
    """Hidden width h of in -> h -> h -> out with about `target` parameters."""
    # h^2 + h * (in + out + 3) + out - target = 0
    a, b, c = 1.0, in_dim + out + 3, out - target
    return max(8, int((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)))


class B1(nn.Module):
    def __init__(self, in_dim: int, out: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, out),
        )

    def forward(self, x):
        return self.net(x)


def make_b1(in_dim: int, heads: dict[str, tuple[str, int]]) -> B1:
    o = out_dim(heads)
    return B1(in_dim, o, b1_width(in_dim, o))


def b0_predict(train: dict[str, np.ndarray], heads: dict[str, tuple[str, int]], n: int) -> dict[str, np.ndarray]:
    pred = {}
    for head, (kind, k) in heads.items():
        y = train[head]
        if kind == "multilabel":
            pred[head] = np.tile((y.mean(0) >= 0.5).astype(np.uint8), (n, 1))
        else:
            pred[head] = np.full(n, np.bincount(y, minlength=k).argmax())
    return pred


def split_logits(logits: torch.Tensor, heads: dict[str, tuple[str, int]]) -> dict[str, torch.Tensor]:
    out, i = {}, 0
    for head, (_, k) in heads.items():
        out[head] = logits[:, i:i + k]
        i += k
    return out
