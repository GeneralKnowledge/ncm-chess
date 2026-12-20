"""Seeded position samplers.

Positions come from random playouts from the starting position. Half the
playouts use uniform random moves, half prefer captures and checks, which
produces more tactical positions (hanging pieces, mates) than uniform play.
Nothing here uses an engine: the rules authority is python-chess.
"""
from __future__ import annotations

import random

import chess

MIN_PLIES = 8
MAX_PLIES = 100
AGGRESSIVE_SHARE = 0.5
AGGRESSIVE_WEIGHT = 6.0  # relative weight of a capture or check in aggressive playouts


def position_key(board: chess.Board) -> str:
    """Identity of a position for de-duplication (no move counters)."""
    return " ".join(board.fen().split(" ")[:4])


def random_position(rng: random.Random) -> chess.Board:
    """One random, non-terminal position with at least one legal move."""
    while True:
        board = chess.Board()
        plies = rng.randint(MIN_PLIES, MAX_PLIES)
        aggressive = rng.random() < AGGRESSIVE_SHARE
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            if aggressive:
                weights = [
                    AGGRESSIVE_WEIGHT if (board.is_capture(m) or board.gives_check(m)) else 1.0
                    for m in moves
                ]
                move = rng.choices(moves, weights=weights, k=1)[0]
            else:
                move = rng.choice(moves)
            board.push(move)
        if board.is_game_over(claim_draw=False):
            continue
        # Drop the move stack so later code cannot see the playout history.
        return chess.Board(board.fen())


def sample_positions(seed: int, n: int, exclude: set[str] | None = None) -> list[chess.Board]:
    """n distinct positions from a seeded stream, skipping keys in `exclude`."""
    rng = random.Random(seed)
    seen = set(exclude or ())
    out: list[chess.Board] = []
    while len(out) < n:
        b = random_position(rng)
        k = position_key(b)
        if k in seen:
            continue
        seen.add(k)
        out.append(b)
    return out
