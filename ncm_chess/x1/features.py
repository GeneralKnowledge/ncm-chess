"""X1 position features and auxiliary labels, always from the side to move's view.

The board is mirrored when black is to move, so the side to move is white.
Everything here (planes, move index, labels) is computed on that mirrored board.
"""
from __future__ import annotations

import chess
import numpy as np

from ..tasks import king, pawns, tactics, geometry

PLANES = 12 * 64 + 1 + 4 + 1  # pieces, ep-file flag, castling (4), fifty-move/100
AUX_HEADS = {  # name: (kind, size, owner specialist)
    "attacked": ("multi", 64, "tactics"),
    "hanging": ("multi", 64, "tactics"),
    "zone_attackers": ("class", 5, "king"),
    "escapes": ("class", 9, "king"),
    "open_files": ("class", 4, "king"),
    "passed": ("multi", 64, "pawns"),
    "isolated": ("multi", 64, "pawns"),
    "doubled": ("multi", 64, "pawns"),
    "moves_left": ("class", 8, "endgame"),
    "mob_us": ("class", 8, "positional"),
    "mob_them": ("class", 8, "positional"),
}
SPECIALISTS = ["tactics", "king", "pawns", "endgame", "positional"]
MULTI = [h for h, v in AUX_HEADS.items() if v[0] == "multi"]
CLASS = [h for h, v in AUX_HEADS.items() if v[0] == "class"]
MOVES_LEFT_EDGES = [10, 20, 30, 40, 60, 80, 120]
MOB_EDGES = [5, 10, 15, 20, 25, 30, 40]


def norm(board: chess.Board) -> chess.Board:
    return board.mirror() if board.turn == chess.BLACK else board.copy(stack=False)


def norm_move(board: chess.Board, move: chess.Move) -> chess.Move:
    if board.turn == chess.WHITE:
        return move
    return chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion)


def planes(b: chess.Board) -> np.ndarray:
    """b must already be normalised (white to move)."""
    x = np.zeros(PLANES, dtype=np.uint8)
    for sq, p in b.piece_map().items():
        x[(p.piece_type - 1 + (0 if p.color else 6)) * 64 + sq] = 1
    x[768] = b.ep_square is not None
    x[769] = b.has_kingside_castling_rights(chess.WHITE)
    x[770] = b.has_queenside_castling_rights(chess.WHITE)
    x[771] = b.has_kingside_castling_rights(chess.BLACK)
    x[772] = b.has_queenside_castling_rights(chess.BLACK)
    x[773] = b.halfmove_clock >= 50
    return x


def bucket(v: int, edges) -> int:
    for i, e in enumerate(edges):
        if v < e:
            return i
    return len(edges)


def nonpawn_material(b: chess.Board) -> int:
    val = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(val.get(p.piece_type, 0) for p in b.piece_map().values())


def stack_bucket(b: chess.Board) -> int:
    """Gs routing: material class (4) x pawns on both wings (2)."""
    m = nonpawn_material(b)
    mc = 0 if m <= 13 else 1 if m <= 30 else 2 if m <= 50 else 3
    p = b.pawns
    wings = bool(p & (chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_C)) and bool(p & (chess.BB_FILE_F | chess.BB_FILE_G | chess.BB_FILE_H))
    return mc * 2 + int(wings)


def aux_labels(b: chess.Board, plies_left: int) -> dict:
    out = {}
    out["attacked"] = geometry.label(b)["attacked"]
    out["hanging"] = tactics.label(b)["hanging"]  # mate_in_1 not used
    out.update(king.label(b))
    out.update(pawns.label(b))
    out["moves_left"] = bucket(plies_left, MOVES_LEFT_EDGES)
    out["mob_us"] = bucket(b.legal_moves.count(), MOB_EDGES)
    if b.is_check():
        them = 0
    else:
        b.push(chess.Move.null())
        them = b.legal_moves.count()
        b.pop()
    out["mob_them"] = bucket(them, MOB_EDGES)
    return out


def move_index(m: chess.Move) -> int:
    """from*64+to; promotions other than queen share the index (flagged separately in search)."""
    return m.from_square * 64 + m.to_square
