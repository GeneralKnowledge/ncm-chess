"""Independent, deliberately naive chess geometry for label validation.

Uses only `board.piece_at` (what is on a square). Attack sets are traced ray by
ray here, so they share no code with python-chess's bitboard attack tables that
the generators use.
"""
from __future__ import annotations

import chess

KNIGHT_STEPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KING_STEPS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
ROOK_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
BISHOP_DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def _sq(f: int, r: int) -> int | None:
    if 0 <= f < 8 and 0 <= r < 8:
        return r * 8 + f
    return None


def piece_attacks(board: chess.Board, sq: int) -> set[int]:
    """Squares attacked by the piece on `sq` (empty set if no piece)."""
    p = board.piece_at(sq)
    if p is None:
        return set()
    f, r = sq % 8, sq // 8
    out: set[int] = set()
    if p.piece_type == chess.PAWN:
        dr = 1 if p.color == chess.WHITE else -1
        for df in (-1, 1):
            t = _sq(f + df, r + dr)
            if t is not None:
                out.add(t)
    elif p.piece_type == chess.KNIGHT:
        for df, dr in KNIGHT_STEPS:
            t = _sq(f + df, r + dr)
            if t is not None:
                out.add(t)
    elif p.piece_type == chess.KING:
        for df, dr in KING_STEPS:
            t = _sq(f + df, r + dr)
            if t is not None:
                out.add(t)
    else:
        dirs = []
        if p.piece_type in (chess.ROOK, chess.QUEEN):
            dirs += ROOK_DIRS
        if p.piece_type in (chess.BISHOP, chess.QUEEN):
            dirs += BISHOP_DIRS
        for df, dr in dirs:
            cf, cr = f + df, r + dr
            while 0 <= cf < 8 and 0 <= cr < 8:
                t = cr * 8 + cf
                out.add(t)
                if board.piece_at(t) is not None:
                    break
                cf += df
                cr += dr
    return out


def attacked_by(board: chess.Board, color: bool) -> set[int]:
    out: set[int] = set()
    for sq in range(64):
        p = board.piece_at(sq)
        if p is not None and p.color == color:
            out |= piece_attacks(board, sq)
    return out


def attackers_of(board: chess.Board, color: bool, target: int) -> list[int]:
    return [
        sq
        for sq in range(64)
        if (p := board.piece_at(sq)) is not None and p.color == color and target in piece_attacks(board, sq)
    ]
