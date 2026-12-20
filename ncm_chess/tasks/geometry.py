"""T1 Geometry: which squares the side to move attacks."""
from __future__ import annotations

import chess

from .. import naive
from .base import Family, bits


def label(board: chess.Board):
    mask = 0
    for sq in chess.SquareSet(board.occupied_co[board.turn]):
        mask |= board.attacks_mask(sq)
    return {"attacked": bits(chess.SquareSet(mask))}


def check(board: chess.Board):
    return {"attacked": bits(naive.attacked_by(board, board.turn))}


FAMILY = Family(
    name="T1",
    title="Geometry",
    heads={"attacked": ("multilabel", 64)},
    label=label,
    check=check,
)
