"""C1 runner: train one model (one or more encodings + readout) on one family.

Recipe is C0's (30 epochs, batch 256, Adam 1e-3, best-validation epoch), so the
planes arm reproduces B1. Every run records:
  - test and shifted-test primary scores (representation, generalisation),
  - the validation curve per epoch (sample efficiency, stability),
  - the final train-subset score (train-test gap),
  - parameters and inference FLOPs per position (budget accounting).
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .baselines import out_dim, split_logits
from .datasets import load
from .encoders import Model, featurise
from .metrics import family_scores
from .tasks import FAMILIES

RECIPE = {"epochs": 30, "batch": 256, "lr": 1e-3, "weight_decay": 0.0, "select": "best val primary"}
TRAIN_EVAL = 5000  # train positions scored at the end for the train-test gap


def features(family: str, data_dir: Path) -> dict:
    cache = data_dir / f"feat-{family}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)  # our own cache file
    d = load(family, data_dir)
    splits = {"train": d, "val": d, "test": d}
    sh = data_dir / f"{family}-shifted.npz"
    if sh.exists():
        z = np.load(sh)
        splits["shifted"] = {k: z[k] for k in z.files}
    heads = FAMILIES[family].heads
    out = {}
    for s, src in splits.items():
        out[s] = {"x": featurise(src[f"{s}/fen"]), "y": {h: src[f"{s}/{h}"] for h in heads}}
    torch.save(out, cache)
    return out


def _sub(x: dict, idx) -> dict:
    return {k: v[idx] for k, v in x.items()}


def _logits(model, x, heads, bs=1024) -> dict[str, torch.Tensor]:
    model.eval()
    n = next(iter(x.values())).shape[0]
    outs = []
    with torch.no_grad():
        for i in range(0, n, bs):
            outs.append(model(_sub(x, slice(i, i + bs))))
    return split_logits(torch.cat(outs), heads)


def probs(model, x, heads) -> dict[str, np.ndarray]:
    out = {}
    for h, lg in _logits(model, x, heads).items():
        out[h] = (torch.sigmoid(lg) if heads[h][0] == "multilabel" else lg.softmax(1)).numpy()
    return out


def predict_from_probs(p: dict[str, np.ndarray], heads) -> dict[str, np.ndarray]:
    return {h: ((p[h] > 0.5).astype(np.uint8) if heads[h][0] == "multilabel" else p[h].argmax(1)) for h in heads}


def flops(model: nn.Module, x1: dict) -> int:
    total = 0

    def lin(mod, inp, out):
        nonlocal total
        total += 2 * mod.in_features * mod.out_features * (out.numel() // mod.out_features)

    hooks = [m.register_forward_hook(lin) for m in model.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        model.eval()
        model(x1)
    for h in hooks:
        h.remove()
    # message passing and attention matmuls are not nn.Linear: add them analytically
    for e in getattr(model, "encs", []):
        if e.__class__.__name__ == "GraphEnc":
            total += len(e.self_lin) * 2 * 6 * 64 * 64 * e.d
        if e.__class__.__name__ == "TokenEnc":
            t = 33
            total += len(e.layers) * 2 * 2 * t * t * e.d
    return int(total)


def train(feats: dict, family: str, encs: list[str], seed: int, target: int = 250_000, small: bool = False,
          epochs: int | None = None, keep_probs: bool = False, threads: int = 4) -> dict:
    heads = FAMILIES[family].heads
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    epochs = epochs or RECIPE["epochs"]
    tr, va, te = feats["train"], feats["val"], feats["test"]
    model = Model(encs, out_dim(heads), target, small)
    opt = torch.optim.Adam(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    tgt = {h: torch.from_numpy(tr["y"][h].astype(np.float32 if k == "multilabel" else np.int64))
           for h, (k, _) in heads.items()}
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    n = len(tgt[next(iter(heads))])
    g = torch.Generator().manual_seed(seed)
    best, best_state, curve = -1.0, None, []
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, RECIPE["batch"]):
            idx = perm[i:i + RECIPE["batch"]]
            out = split_logits(model(_sub(tr["x"], idx)), heads)
            loss = sum(bce(out[h], tgt[h][idx]) if k == "multilabel" else ce(out[h], tgt[h][idx])
                       for h, (k, _) in heads.items())
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = family_scores(heads, va["y"], predict_from_probs(probs(model, va["x"], heads), heads))["primary"]
        curve.append(round(v, 5))
        if v > best:
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = {"family": family, "encodings": encs, "small": small, "seed": seed, "epochs": epochs,
           "params": sum(p.numel() for p in model.parameters()),
           "flops_per_position": flops(model, _sub(te["x"], slice(0, 1))),
           "val_curve": curve, "best_epoch": int(np.argmax(curve)) + 1, "best_val": best}
    kept = {}
    for split in ("test", "shifted"):
        if split not in feats:
            continue
        p = probs(model, feats[split]["x"], heads)
        res[split] = family_scores(heads, feats[split]["y"], predict_from_probs(p, heads))
        if keep_probs:
            kept[split] = p
    ti = slice(0, TRAIN_EVAL)
    ptr = probs(model, _sub(tr["x"], ti), heads)
    res["train_subset_primary"] = family_scores(
        heads, {h: tr["y"][h][ti] for h in heads}, predict_from_probs(ptr, heads))["primary"]
    res["seconds"] = round(time.time() - t0, 1)
    return (res, kept) if keep_probs else res
