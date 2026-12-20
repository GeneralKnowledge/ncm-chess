"""X1d effort policies: how many nodes a move gets. See prereg/x1d.json."""
from __future__ import annotations

import hashlib


def fs_slow(board) -> bool:
    return int(hashlib.md5(board.fen().encode()).hexdigest()[:8], 16) % 4 == 0


def search_kwargs(policy: dict) -> dict:
    kind = policy["kind"]
    if kind == "F":
        return dict(nodes=policy["nodes"])
    if kind == "K":
        return dict(nodes=policy["cap"], smart_prune=True)
    if kind == "FS":
        slow, fast = policy["slow"], policy["fast"]
        return dict(budget_fn=lambda b, rr: slow if fs_slow(b) else fast)
    if kind == "U":
        s, lo, hi = policy["scale"], policy["min"], policy["max"]
        return dict(budget_fn=lambda b, rr: min(hi, max(lo, round(s * rr[3]))))
    if kind in ("KD", "KP"):
        from .dchead import Head, root_embedding, root_stats
        sc, lo, hi = policy["scale"], policy["min"], policy["max"]
        if kind == "KP":
            fn = lambda b, rr: min(hi, max(lo, round(sc * root_stats(rr)[2])))  # noqa: E731
        else:
            head = _head(policy["head"])
            net = policy["_net"]
            fn = lambda b, rr: min(hi, max(lo, round(sc * head(root_embedding(net, b), root_stats(rr)))))  # noqa: E731
        return dict(budget_fn=fn, smart_prune=True)
    raise ValueError(kind)


_HEADS = {}


def _head(path):
    from .dchead import Head
    if path not in _HEADS:
        _HEADS[path] = Head(path)
    return _HEADS[path]
