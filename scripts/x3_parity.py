"""X3 parity: int8 G vs float G on the C engine (prereg/x3.json). Writes results/x3/parity.json."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1.fast import FastEngine  # noqa: E402

BIN = "runs/fast/G-s1.bin"
f32, q8 = FastEngine(BIN, "G"), FastEngine(BIN, "G-q8", int8=True)
rng = random.Random(7)
book = [l.strip() for l in open("data/x1/book.txt") if l.strip()]
boards = []
while len(boards) < 2000:
    b = chess.Board(rng.choice(book) + " 0 5")
    for _ in range(rng.randrange(0, 41)):
        ms = list(b.legal_moves)
        if not ms:
            break
        b.push(rng.choice(ms))
    if not b.is_game_over():
        boards.append(b)
dv, tv, top = [], [], []
for b in boards:
    p1, v1, _, _ = f32.evaluate(b.fen())
    p2, v2, _, _ = q8.evaluate(b.fen())
    ks = list(p1)
    a, c = np.array([p1[k] for k in ks]), np.array([p2[k] for k in ks])
    dv.append(abs(v1 - v2))
    tv.append(0.5 * float(np.abs(a - c).sum()))
    top.append(int(a.argmax() == c.argmax()))
same = []
for b in boards[:300]:
    m1, _ = f32.search(b, nodes=400)
    m2, _ = q8.search(b, nodes=400)
    same.append(int(m1 == m2))
out = dict(positions=len(boards), max_dvalue=float(np.max(dv)), mean_dvalue=float(np.mean(dv)),
           mean_prior_tv=float(np.mean(tv)), top_prior_agreement=float(np.mean(top)),
           search400_same_move=float(np.mean(same)), search_positions=len(same))
out["abort"] = out["top_prior_agreement"] < 0.95
Path("results/x3").mkdir(parents=True, exist_ok=True)
Path("results/x3/parity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
