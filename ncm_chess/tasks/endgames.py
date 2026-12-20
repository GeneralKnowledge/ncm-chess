"""T5 Endgames: KQK, KRK and KPK, win / draw / loss for the side to move.

Labels come from our own retrograde solver over every legal position (python-chess
move generation, numpy fixpoint). Syzygy tablebases are used only by `check`,
as an independent measuring instrument, never to make labels.

Index of a position with the strong side as White:
    idx = ((stm * 64 + wk) * 64 + bk) * 64 + piece_square, stm 0 = White to move.
Tables Q, R, P sit one after another in one array, followed by a DRAW sentinel
(captures of the last piece, and under-promotion to bishop or knight).
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from ..positions import position_key
from .base import Family

PIECES = {"Q": chess.QUEEN, "R": chess.ROOK, "P": chess.PAWN}
ORDER = ["Q", "R", "P"]
TABLE = 2 * 64 * 64 * 64
DRAW = 3 * TABLE  # sentinel index
CACHE = Path(os.environ.get("NCM_CACHE", Path.home() / ".cache" / "ncm-chess")) / "kxk-v1.npz"
WIN, DRAW_V, LOSS, ILLEGAL = 1, 0, -1, -2


def idx(table: str, stm: int, wk: int, bk: int, ps: int) -> int:
    return ORDER.index(table) * TABLE + ((stm * 64 + wk) * 64 + bk) * 64 + ps


def _board(table: str, stm: int, wk: int, bk: int, ps: int) -> chess.Board | None:
    if len({wk, bk, ps}) < 3:
        return None
    if table == "P" and not (8 <= ps < 56):
        return None
    b = chess.Board(None)
    b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    b.set_piece_at(ps, chess.Piece(PIECES[table], chess.WHITE))
    b.turn = chess.WHITE if stm == 0 else chess.BLACK
    if not b.is_valid():
        return None
    return b


def _successors(args):
    table, stm, wk = args
    rows = []  # (index, [succ...], terminal_value or None)
    for bk in range(64):
        for ps in range(64):
            b = _board(table, stm, wk, bk, ps)
            if b is None:
                continue
            me = idx(table, stm, wk, bk, ps)
            succ = []
            for m in b.legal_moves:
                if stm == 0:
                    if m.from_square == wk:
                        succ.append(idx(table, 1, m.to_square, bk, ps))
                    elif m.promotion in (chess.QUEEN, chess.ROOK):
                        succ.append(idx("Q" if m.promotion == chess.QUEEN else "R", 1, wk, bk, m.to_square))
                    elif m.promotion:
                        succ.append(DRAW)
                    else:
                        succ.append(idx(table, 1, wk, bk, m.to_square))
                else:
                    if m.to_square == ps:
                        succ.append(DRAW)
                    else:
                        succ.append(idx(table, 0, wk, m.to_square, ps))
            term = None
            if not succ:
                term = LOSS if b.is_check() else DRAW_V
            rows.append((me, succ, term))
    return rows


def solve(workers: int = 4) -> np.ndarray:
    jobs = [(t, s, wk) for t in ORDER for s in (0, 1) for wk in range(64)]
    with Pool(workers) as pool:
        parts = pool.map(_successors, jobs, chunksize=4)
    n = DRAW + 1
    res = np.full(n, ILLEGAL, dtype=np.int8)
    res[DRAW] = DRAW_V
    row_ids, succ_ids = [], []
    unknown = np.zeros(n, dtype=bool)
    for rows in parts:
        for me, succ, term in rows:
            if term is not None:
                res[me] = term
            else:
                res[me] = 0
                unknown[me] = True
                row_ids.extend([me] * len(succ))
                succ_ids.extend(succ)
    row = np.asarray(row_ids, dtype=np.int64)
    succ = np.asarray(succ_ids, dtype=np.int64)
    deg = np.bincount(row, minlength=n)
    while True:
        loss = res == LOSS
        any_loss = np.bincount(row, weights=loss[succ], minlength=n) > 0
        new_win = unknown & any_loss
        res[new_win] = WIN
        unknown &= ~new_win
        win = res == WIN
        n_win = np.bincount(row, weights=win[succ], minlength=n)
        new_loss = unknown & (deg > 0) & (n_win == deg)
        res[new_loss] = LOSS
        unknown &= ~new_loss
        if not new_win.any() and not new_loss.any():
            break
    # Whatever is still unknown can never be forced: a draw.
    return res


@lru_cache(maxsize=1)
def table() -> np.ndarray:
    if CACHE.exists():
        return np.load(CACHE)["res"]
    res = solve()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, res=res)
    return res


def _canonical(board: chess.Board):
    """(table, stm, wk, bk, ps) with the strong side as White."""
    pieces = board.piece_map()
    strong = next(p.color for p in pieces.values() if p.piece_type != chess.KING)
    b = board if strong == chess.WHITE else board.mirror()
    pm = b.piece_map()
    ps, pt = next((s, p.piece_type) for s, p in pm.items() if p.piece_type != chess.KING)
    t = {chess.QUEEN: "Q", chess.ROOK: "R", chess.PAWN: "P"}[pt]
    return t, 0 if b.turn == chess.WHITE else 1, b.king(chess.WHITE), b.king(chess.BLACK), ps


def label(board: chess.Board):
    v = int(table()[idx(*_canonical(board))])
    assert v != ILLEGAL, board.fen()
    return {"wdl": v + 1}  # 0 loss, 1 draw, 2 win for the side to move


SYZYGY = os.environ.get("NCM_SYZYGY", "/tmp/syzygy")


@lru_cache(maxsize=1)
def _tb():
    import chess.syzygy

    if not Path(SYZYGY).exists():
        return None
    return chess.syzygy.open_tablebase(SYZYGY)


def check(board: chess.Board):
    tb = _tb()
    if tb is None:
        return None  # instrument unavailable: reported as not checked
    w = tb.probe_wdl(board)
    return {"wdl": 1 + (w > 0) - (w < 0)}


def sample(seed: int, n: int, exclude: set[str] | None = None) -> list[chess.Board]:
    res = table()
    rng = random.Random(seed)
    legal = {t: np.flatnonzero(res[i * TABLE:(i + 1) * TABLE] != ILLEGAL) for i, t in enumerate(ORDER)}
    seen = set(exclude or ())
    out: list[chess.Board] = []
    while len(out) < n:
        t = rng.choice(ORDER)
        k = int(legal[t][rng.randrange(len(legal[t]))])
        ps, k = k % 64, k // 64
        bk, k = k % 64, k // 64
        wk, stm = k % 64, k // 64
        b = _board(t, stm, wk, bk, ps)
        if rng.random() < 0.5:
            b = b.mirror()
        key = position_key(b)
        if key in seen:
            continue
        seen.add(key)
        out.append(b)
    return out


FAMILY = Family(
    name="T5",
    title="Endgames",
    heads={"wdl": ("class", 3)},
    label=label,
    check=check,
    sample=sample,
)
