"""Equal-budget accounting.

- Parameters and inference FLOPs per position for any torch model.
- Channel: every exchange between modules goes through it, and it counts the
  end-to-end communication budget (payload, frequency, rounds, metadata).
  It also applies message ablations (zero, noise, swap, edit) for the
  "information used" measurements.
- LearningLedger: which module received which learning signal, where the
  signal came from, and whose parameters actually changed.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn


# ---------------------------------------------------------------- size, FLOPs
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def flops_per_position(model: nn.Module, example: torch.Tensor) -> int:
    """Multiply-adds x 2 of Linear and Conv layers for one position (batch of 1)."""
    total = 0

    def lin(mod, inp, out):
        nonlocal total
        total += 2 * mod.in_features * mod.out_features * (out.numel() // mod.out_features)

    def conv(mod, inp, out):
        nonlocal total
        k = mod.kernel_size[0] * mod.kernel_size[1] * (mod.in_channels // mod.groups)
        total += 2 * k * out[0].numel()

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv))
    with torch.no_grad():
        model.eval()
        model(example[:1])
    for h in hooks:
        h.remove()
    return int(total)


# ---------------------------------------------------------------- communication
class BudgetExceeded(RuntimeError):
    pass


@dataclass
class ChannelReport:
    positions: int
    messages_per_position: float
    rounds_per_position: float
    payload_bits_per_position: float
    metadata_bits_per_position: float

    @property
    def bits_per_position(self) -> float:
        return self.payload_bits_per_position + self.metadata_bits_per_position


@dataclass
class Channel:
    """End-to-end message accounting for one NCM system.

    n_modules: number of modules (sender identity costs log2(n_modules) bits
    when receivers can see who sent a message).
    n_types: distinct message types (costs log2(n_types) bits when > 1).
    addressed: messages name a receiver (costs log2(n_modules) bits); a
    broadcast does not.
    budget_bits: limit per position, enforced on every send.
    """

    n_modules: int
    n_types: int = 1
    sender_visible: bool = True
    addressed: bool = False
    budget_bits: float | None = None
    ablation: str = "none"  # none | zero | noise | swap | edit
    edit_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None = None
    _payload: float = 0.0
    _meta: float = 0.0
    _messages: int = 0
    _rounds: set = field(default_factory=set)
    _positions: int = 0
    _pos_bits: float = 0.0
    _round_total: int = 0

    def meta_bits(self) -> float:
        b = 0.0
        if self.sender_visible and self.n_modules > 1:
            b += math.log2(self.n_modules)
        if self.addressed and self.n_modules > 1:
            b += math.log2(self.n_modules)
        if self.n_types > 1:
            b += math.log2(self.n_types)
        return b

    def begin(self, batch: int) -> None:
        """Start a batch of positions."""
        self._close()
        self._positions += batch
        self._batch = batch
        self._pos_bits = 0.0
        self._rounds = set()

    def _close(self) -> None:
        self._round_total += len(self._rounds) * getattr(self, "_batch", 0)

    def send(self, sender: int, payload: torch.Tensor, bits_per_element: float,
             receiver: int | None = None, msg_type: int = 0, round_: int = 0) -> torch.Tensor:
        """Count one message per position in the batch and return what the receiver gets.

        payload: (batch, ...) tensor. bits_per_element: 32 for float32, log2(vocab)
        for one discrete token, 1 for a bit, and so on.
        """
        batch = payload.shape[0]
        per_pos_payload = payload[0].numel() * bits_per_element
        meta = self.meta_bits()
        self._payload += per_pos_payload * batch
        self._meta += meta * batch
        self._messages += batch
        self._rounds.add(round_)
        self._pos_bits += per_pos_payload + meta
        if self.budget_bits is not None and self._pos_bits > self.budget_bits + 1e-9:
            raise BudgetExceeded(f"{self._pos_bits:.1f} bits per position > budget {self.budget_bits}")
        return self._ablate(payload, sender, msg_type)

    def _ablate(self, x: torch.Tensor, sender: int, msg_type: int) -> torch.Tensor:
        if self.ablation == "none":
            return x
        if self.ablation == "zero":
            return torch.zeros_like(x)
        if self.ablation == "noise":
            return torch.randn_like(x) * x.detach().std() + x.detach().mean()
        if self.ablation == "swap":  # a message about a different position
            return torch.roll(x, shifts=1, dims=0)
        if self.ablation == "edit":
            return self.edit_fn(x, sender, msg_type)
        raise ValueError(self.ablation)

    def report(self) -> ChannelReport:
        self._close()
        self._batch = 0
        n = max(1, self._positions)
        return ChannelReport(
            positions=self._positions,
            messages_per_position=self._messages / n,
            rounds_per_position=self._round_total / n,
            payload_bits_per_position=self._payload / n,
            metadata_bits_per_position=self._meta / n,
        )


# ---------------------------------------------------------------- learning ledger
SOURCES = ("local", "peer", "external")


def _digest(module: nn.Module) -> str:
    h = hashlib.sha1()
    for p in module.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@dataclass
class LedgerEntry:
    step: int
    receiver: str
    source: str
    signal: str
    changed: list[str]

    @property
    def cross_update(self) -> bool:
        return any(m != self.receiver for m in self.changed)


class LearningLedger:
    """Record of every update: who learned, from what, and whose parameters moved.

    Usage: ledger.update(step, "tactics", "local", "prediction_error", lambda: opt.step())
    The ledger hashes every registered module's parameters before and after,
    so an update that silently changes another module shows up as a cross update.
    """

    def __init__(self, modules: dict[str, nn.Module], declared_links: set[tuple[str, str]] | None = None):
        self.modules = modules
        self.declared = declared_links or set()
        self.entries: list[LedgerEntry] = []

    def update(self, step: int, receiver: str, source: str, signal: str, fn: Callable[[], object]) -> LedgerEntry:
        assert receiver in self.modules, receiver
        assert source in SOURCES, source
        before = {k: _digest(m) for k, m in self.modules.items()}
        fn()
        changed = [k for k, m in self.modules.items() if _digest(m) != before[k]]
        e = LedgerEntry(step, receiver, source, signal, changed)
        self.entries.append(e)
        return e

    def summary(self) -> dict:
        by = defaultdict(lambda: defaultdict(int))
        cross = []
        for e in self.entries:
            by[e.receiver][e.source] += 1
            for m in e.changed:
                if m != e.receiver and (e.receiver, m) not in self.declared:
                    cross.append((e.step, e.receiver, m))
        return {
            "updates": {k: dict(v) for k, v in by.items()},
            "undeclared_cross_updates": len(cross),
            "first_cross_updates": cross[:10],
        }

    def independent(self) -> bool:
        """True if no update changed a module other than its receiver, except declared links."""
        return self.summary()["undeclared_cross_updates"] == 0


def trajectory_effect(with_peer: list[float], without_peer: list[float]) -> float:
    """Mean absolute difference between two learning curves of equal length
    (e.g. validation loss per epoch with and without peer feedback)."""
    n = min(len(with_peer), len(without_peer))
    return sum(abs(a - b) for a, b in zip(with_peer[:n], without_peer[:n])) / max(1, n)
