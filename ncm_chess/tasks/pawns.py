"""T3 Pawn structure: passed, isolated and doubled pawns of both colours.

passed: no enemy pawn ahead on the same or an adjacent file.
isolated: no friendly pawn on an adjacent file.
doubled: another friendly pawn on the same file (every pawn on that file is marked).
"""
from __future__ import annotations

import chess

from .base import Family, bits


def _adjacent_files_mask(f: int) -> int:
    m = 0
    if f > 0:
        m |= chess.BB_FILES[f - 1]
    if f < 7:
        m |= chess.BB_FILES[f + 1]
    return m


def _ahead_mask(color: bool, rank: int) -> int:
    m = 0
    ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
    for r in ranks:
        m |= chess.BB_RANKS[r]
    return m


def label(board: chess.Board):
    passed, isolated, doubled = [], [], []
    for color in (chess.WHITE, chess.BLACK):
        own = board.pieces_mask(chess.PAWN, color)
        enemy = board.pieces_mask(chess.PAWN, not color)
        for sq in chess.SquareSet(own):
            f, r = chess.square_file(sq), chess.square_rank(sq)
            span = (chess.BB_FILES[f] | _adjacent_files_mask(f)) & _ahead_mask(color, r)
            if not enemy & span:
                passed.append(sq)
            if not own & _adjacent_files_mask(f):
                isolated.append(sq)
            if chess.popcount(own & chess.BB_FILES[f]) > 1:
                doubled.append(sq)
    return {"passed": bits(passed), "isolated": bits(isolated), "doubled": bits(doubled)}


def check(board: chess.Board):
    pawns = {}
    for sq in range(64):
        p = board.piece_at(sq)
        if p is not None and p.piece_type == chess.PAWN:
            pawns[sq] = p.color
    passed, isolated, doubled = [], [], []
    for sq, color in pawns.items():
        f, r = sq % 8, sq // 8
        blockers = [
            s for s, c in pawns.items()
            if c != color and abs(s % 8 - f) <= 1 and ((s // 8 > r) if color == chess.WHITE else (s // 8 < r))
        ]
        if not blockers:
            passed.append(sq)
        if not [s for s, c in pawns.items() if c == color and abs(s % 8 - f) == 1]:
            isolated.append(sq)
        if [s for s, c in pawns.items() if c == color and s != sq and s % 8 == f]:
            doubled.append(sq)
    return {"passed": bits(passed), "isolated": bits(isolated), "doubled": bits(doubled)}


FAMILY = Family(
    name="T3",
    title="Pawn structure",
    heads={"passed": ("multilabel", 64), "isolated": ("multilabel", 64), "doubled": ("multilabel", 64)},
    label=label,
    check=check,
)
