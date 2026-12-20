"""T4 King safety, for the side to move's king.

zone_attackers: distinct enemy pieces attacking the king or a square next to
it, bucketed 0, 1, 2, 3, 4+ (5 classes).
escapes: legal non-castling king moves, 0 to 8 (9 classes).
open_files: files among the king's file and its neighbours with no own pawn,
0 to 3 (4 classes).
"""
from __future__ import annotations

import chess

from .. import naive
from .base import Family


def label(board: chess.Board):
    us, them = board.turn, not board.turn
    k = board.king(us)
    zone = chess.BB_KING_ATTACKS[k] | chess.BB_SQUARES[k]
    attackers = 0
    for sq in chess.SquareSet(board.occupied_co[them]):
        if board.attacks_mask(sq) & zone:
            attackers += 1
    escapes = sum(1 for m in board.legal_moves if m.from_square == k and not board.is_castling(m))
    f = chess.square_file(k)
    own_pawns = board.pieces_mask(chess.PAWN, us)
    open_files = sum(1 for ff in (f - 1, f, f + 1) if 0 <= ff < 8 and not own_pawns & chess.BB_FILES[ff])
    return {"zone_attackers": min(attackers, 4), "escapes": escapes, "open_files": open_files}


def check(board: chess.Board):
    us, them = board.turn, not board.turn
    k = next(s for s in range(64) if (p := board.piece_at(s)) and p.piece_type == chess.KING and p.color == us)
    kf, kr = k % 8, k // 8
    zone = {k} | {s for df, dr in naive.KING_STEPS if (s := naive._sq(kf + df, kr + dr)) is not None}
    attackers = sum(
        1 for s in range(64)
        if (p := board.piece_at(s)) and p.color == them and naive.piece_attacks(board, s) & zone
    )
    escapes = 0
    for df, dr in naive.KING_STEPS:
        t = naive._sq(kf + df, kr + dr)
        if t is None:
            continue
        occ = board.piece_at(t)
        if occ is not None and occ.color == us:
            continue
        b = board.copy(stack=False)
        b.remove_piece_at(k)
        b.set_piece_at(t, chess.Piece(chess.KING, us))
        if t not in naive.attacked_by(b, them):
            escapes += 1
    open_files = sum(
        1 for ff in (kf - 1, kf, kf + 1)
        if 0 <= ff < 8 and not any(
            (p := board.piece_at(r * 8 + ff)) and p.piece_type == chess.PAWN and p.color == us for r in range(8)
        )
    )
    return {"zone_attackers": min(attackers, 4), "escapes": escapes, "open_files": open_files}


FAMILY = Family(
    name="T4",
    title="King safety",
    heads={"zone_attackers": ("class", 5), "escapes": ("class", 9), "open_files": ("class", 4)},
    label=label,
    check=check,
)
