"""X1e labels: G at fixed 400 nodes on train-split positions; did search change the net's first choice?"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1 import features as F  # noqa: E402
from ncm_chess.x1.infer import Net  # noqa: E402
from ncm_chess.x1.search import Engine  # noqa: E402

N, SEED, NODES = 60000, 1030001, 400
OUT = Path("data/x1/x1e_labels.jsonl")
_E = None


def board_from_planes(x) -> chess.Board:
    b = chess.Board(None)
    for i in range(768):
        if x[i]:
            pt, sq = i // 64, i % 64
            b.set_piece_at(sq, chess.Piece(pt % 6 + 1, chess.WHITE if pt < 6 else chess.BLACK))
    b.turn = chess.WHITE
    rights = 0
    for flag, sq in ((769, chess.H1), (770, chess.A1), (771, chess.H8), (772, chess.A8)):
        if x[flag]:
            rights |= chess.BB_SQUARES[sq]
    b.castling_rights = rights
    b.castling_rights = b.clean_castling_rights()
    b.halfmove_clock = 50 if x[773] else 0
    return b


def work(item):
    global _E
    if _E is None:
        _E = Engine(Net("G", "runs/x1/G-s1.pt"), "G")
    i, game, fen = item
    b = chess.Board(fen)
    if b.is_game_over() or not b.is_valid():
        return None
    mv, r = _E.search(b, nodes=NODES)
    return dict(i=int(i), game=int(game), fen=fen, move=r["move"], policy_choice=r["policy_choice"],
                change=int(r["move"] != r["policy_choice"]), nodes=r["nodes"])


def main():
    d = np.load("data/x1/train.npz")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(d["wdl"]), N, replace=False))
    xs = np.unpackbits(d["x"][idx], axis=1)[:, :F.PLANES]
    games = d["game"][idx]
    items = [(i, g, board_from_planes(x).fen()) for i, g, x in zip(idx, games, xs)]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["i"] for l in open(OUT)}
    items = [t for t in items if t[0] not in done]
    with Pool(4) as pool, open(OUT, "a") as f:
        for k, r in enumerate(pool.imap_unordered(work, items, chunksize=16)):
            if r:
                f.write(json.dumps(r) + "\n")
            if k % 5000 == 0:
                print(k, flush=True)


if __name__ == "__main__":
    main()
