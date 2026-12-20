"""Train and evaluate B1 on one family. Fixed recipe, pre-registered in prereg/c0.json."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch import nn

from .baselines import make_b1, split_logits
from .budget import count_params, flops_per_position
from .encode import planes_batch
from .metrics import family_scores

RECIPE = {"epochs": 30, "batch": 256, "lr": 1e-3, "weight_decay": 0.0, "select": "best val primary"}


def _xy(data: dict, split: str, heads) -> tuple[torch.Tensor, dict]:
    x = torch.from_numpy(planes_batch(data[f"{split}/fen"]))
    ys = {h: data[f"{split}/{h}"] for h in heads}
    return x, ys


def _predict(model, x, heads) -> dict[str, np.ndarray]:
    model.eval()
    with torch.no_grad():
        out = split_logits(model(x), heads)
    pred = {}
    for h, (kind, _) in heads.items():
        if kind == "multilabel":
            pred[h] = (out[h] > 0).numpy().astype(np.uint8)
        else:
            pred[h] = out[h].argmax(1).numpy()
    return pred


def train_b1(data: dict, heads, seed: int, recipe=RECIPE, threads: int = 4) -> dict:
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    xtr, ytr = _xy(data, "train", heads)
    xva, yva = _xy(data, "val", heads)
    xte, yte = _xy(data, "test", heads)
    model = make_b1(xtr.shape[1], heads)
    opt = torch.optim.Adam(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    tgt = {}
    for h, (kind, _) in heads.items():
        tgt[h] = torch.from_numpy(ytr[h].astype(np.float32 if kind == "multilabel" else np.int64))
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    n = xtr.shape[0]
    best, best_state, curve = -1.0, None, []
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    for epoch in range(recipe["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, recipe["batch"]):
            idx = perm[i:i + recipe["batch"]]
            out = split_logits(model(xtr[idx]), heads)
            loss = 0.0
            for h, (kind, _) in heads.items():
                loss = loss + (bce(out[h], tgt[h][idx]) if kind == "multilabel" else ce(out[h], tgt[h][idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = family_scores(heads, yva, _predict(model, xva, heads))["primary"]
        curve.append(round(val, 5))
        if val > best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = family_scores(heads, yte, _predict(model, xte, heads))
    return {
        "seed": seed,
        "params": count_params(model),
        "flops_per_position": flops_per_position(model, xte),
        "best_val_primary": best,
        "val_curve": curve,
        "test": test,
        "seconds": round(time.time() - t0, 1),
    }
