"""T2 Tactics: hanging enemy pieces and mate in one.

hanging: enemy non-king pieces attacked by the side to move and defended by no
enemy piece (plain attacks; pins are ignored, as in the usual definition).
mate_in_1: the side to move has a legal move that checkmates.

Mates are rare in random positions, so the sampler fills a quota: mates are
MATE_SHARE of the set (natural rate is recorded in the dataset manifest).
"""
from __future__ import annotations

import chess

from .. import naive
from .base import Family, balanced_sampler, bits

MATE_SHARE = 0.25


def _mate_in_1_fast(board: chess.Board) -> int:
    for m in board.legal_moves:
        if board.gives_check(m):
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return 1
    return 0


def label(board: chess.Board):
    them = not board.turn
    hanging = []
    for sq in chess.SquareSet(board.occupied_co[them] & ~board.kings):
        if board.attackers_mask(board.turn, sq) and not board.attackers_mask(them, sq):
            hanging.append(sq)
    return {"hanging": bits(hanging), "mate_in_1": _mate_in_1_fast(board)}


def check(board: chess.Board):
    them = not board.turn
    hanging = []
    for sq in range(64):
        p = board.piece_at(sq)
        if p is None or p.color != them or p.piece_type == chess.KING:
            continue
        if naive.attackers_of(board, board.turn, sq) and not naive.attackers_of(board, them, sq):
            hanging.append(sq)
    # Brute force: try every legal move, no check filter.
    mate = 0
    for m in list(board.legal_moves):
        b = board.copy(stack=False)
        b.push(m)
        if b.is_check() and not any(True for _ in b.legal_moves):
            mate = 1
            break
    return {"hanging": bits(hanging), "mate_in_1": mate}


FAMILY = Family(
    name="T2",
    title="Tactics",
    heads={"hanging": ("multilabel", 64), "mate_in_1": ("class", 2)},
    label=label,
    check=check,
    sample=balanced_sampler(lambda b: {"m": _mate_in_1_fast(b)}, "m", {1: MATE_SHARE, 0: 1 - MATE_SHARE}),
)
