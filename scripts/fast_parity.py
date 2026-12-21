"""Evaluation parity: C engine vs numpy inference on positions from the X1 opening book plus random playouts.

Usage: python3 scripts/fast_parity.py ARM PT BIN [N]
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import random
import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.fast import FastEngine  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.search import Engine  # noqa: E402

arm, pt, binf = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
py, c = Engine(Net(arm, pt), arm), FastEngine(binf, arm)
rng = random.Random(7)
book = [l.strip() for l in open("data/x1/book.txt") if l.strip()]
dv = dp = de = 0.0
for i in range(N):
    b = chess.Board(rng.choice(book) + " 0 5")
    for _ in range(rng.randrange(0, 40)):
        ms = list(b.legal_moves)
        if not ms:
            break
        b.push(rng.choice(ms))
    if b.is_game_over() or (b.ep_square is not None and not b.has_legal_en_passant()):
        continue  # FEN drops a pseudo-legal ep square, while the planes keep it: not comparable from a FEN
    moves, p, v, e, _, _ = py.evaluate([b])[0]
    pri, cv, ce, _ = c.evaluate(b.fen())
    cp = np.array([pri[m.uci()] for m in moves])
    dv, dp, de = max(dv, abs(v - cv)), max(dp, float(np.abs(p - cp).max())), max(de, abs(e - ce))
print(f"{arm}: max |dvalue| {dv:.2e} |dprior| {dp:.2e} |derr| {de:.2e}")
