import math

import pytest
import torch
from torch import nn

from ncm_chess.baselines import B1_TARGET_PARAMS, make_b1
from ncm_chess.budget import BudgetExceeded, Channel, LearningLedger, count_params, flops_per_position


def test_b1_params_near_target():
    m = make_b1(773, {"a": ("multilabel", 64)})
    assert abs(count_params(m) - B1_TARGET_PARAMS) / B1_TARGET_PARAMS < 0.02


def test_flops_linear():
    m = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    assert flops_per_position(m, torch.zeros(3, 10)) == 2 * (10 * 20 + 20 * 5)


def test_channel_counts_payload_and_metadata():
    ch = Channel(n_modules=4, n_types=2, addressed=True)
    ch.begin(batch=8)
    ch.send(0, torch.zeros(8, 3), bits_per_element=32, receiver=1, round_=0)
    ch.send(1, torch.zeros(8, 1), bits_per_element=math.log2(16), round_=1)
    r = ch.report()
    assert r.positions == 8
    assert r.messages_per_position == 2
    assert r.rounds_per_position == 2
    assert r.payload_bits_per_position == 3 * 32 + 4
    # sender id 2 bits + receiver address 2 bits + type 1 bit, per message
    assert r.metadata_bits_per_position == 2 * 5


def test_channel_budget_enforced_end_to_end():
    ch = Channel(n_modules=2, budget_bits=8)
    ch.begin(batch=1)
    ch.send(0, torch.zeros(1, 7), bits_per_element=1)  # 7 payload + 1 sender bit = 8
    with pytest.raises(BudgetExceeded):
        ch.send(1, torch.zeros(1, 1), bits_per_element=1)


def test_channel_ablations():
    x = torch.arange(6.0).reshape(3, 2)
    assert torch.equal(Channel(2, ablation="zero").send(0, x, 32), torch.zeros_like(x))
    assert torch.equal(Channel(2, ablation="swap").send(0, x, 32), torch.roll(x, 1, 0))


def test_ledger_detects_cross_update():
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    led = LearningLedger({"a": a, "b": b})
    opt_a = torch.optim.SGD(a.parameters(), lr=0.1)

    def local_step():
        opt_a.zero_grad()
        a(torch.ones(1, 2)).sum().backward()
        opt_a.step()

    e = led.update(0, "a", "local", "prediction_error", local_step)
    assert e.changed == ["a"] and not e.cross_update
    assert led.independent()

    def leaky_step():
        with torch.no_grad():
            b.weight.add_(1.0)

    e = led.update(1, "a", "peer", "feedback", leaky_step)
    assert e.cross_update
    assert not led.independent()
    assert LearningLedger({"a": a, "b": b}, declared_links={("a", "b")}).independent()
