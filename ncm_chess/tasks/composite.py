"""T6 Composite: can the side to move win material, hold it, or must it lose some?

The answer needs several families at once: what is attacked (T1), what is
hanging (T2), pins and checks (through legal moves), and mates.

Exact definition (material values P1 N3 B3 R5 Q9, promotion adds piece - 1):
    v(pos)   = max over our legal moves m of  [ g(m) - reply(pos after m) ]
    reply(p) = max over their legal moves r of [ g(r) - recap(p after r) ]
    recap(p) = max(0, best g over our legal captures in p)
Checkmate scores MATE for the mating side; stalemate scores 0 for that line.
Classes: 0 = v < 0 (material is lost whatever we do), 1 = v == 0, 2 = v > 0.
Random positions are mostly class 2, so the sampler fills equal class quotas.

`label` searches with move ordering and cut-offs; `check` evaluates the same
definition by brute force with neither, so the two share only the rules.
T6 is never used for training in emergence tests; it measures synergy.
"""
from __future__ import annotations

import chess

from .base import Family, balanced_sampler

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
MATE = 100


def gain(board: chess.Board, m: chess.Move) -> int:
    g = 0
    if board.is_en_passant(m):
        g = 1
    elif board.is_capture(m):
        g = VALUE[board.piece_type_at(m.to_square)]
    if m.promotion:
        g += VALUE[m.promotion] - 1
    return g


def _recap(board: chess.Board) -> int:
    best = 0
    for c in board.generate_legal_captures():
        best = max(best, gain(board, c))
    return best


def _ordered(board: chess.Board):
    return sorted(board.legal_moves, key=lambda m: -gain(board, m))


def _reply_fast(board: chess.Board, bound: int) -> int:
    """Their best reply score; stops once it reaches `bound` (cannot matter beyond)."""
    moves = _ordered(board)
    if not moves:
        return -MATE if board.is_check() else 0
    best = -10**9
    for r in moves:
        g = gain(board, r)
        board.push(r)
        if board.is_checkmate():
            s = MATE
        elif board.is_stalemate():
            s = g
        else:
            s = g - _recap(board)
        board.pop()
        if s > best:
            best = s
            if best >= bound:
                break
    return best


def value_fast(board: chess.Board) -> int:
    best = -10**9
    for m in _ordered(board):
        g = gain(board, m)
        if g - (-MATE) <= best:  # even the best case for this move cannot improve
            continue
        board.push(m)
        if board.is_checkmate():
            s = MATE
        elif board.is_stalemate():
            s = 0
        else:
            s = g - _reply_fast(board, g - best)
        board.pop()
        best = max(best, s)
        if best >= MATE:
            break
    return best


def value_brute(board: chess.Board) -> int:
    scores = []
    for m in list(board.legal_moves):
        g = gain(board, m)
        b1 = board.copy(stack=False)
        b1.push(m)
        replies = list(b1.legal_moves)
        if not replies:
            scores.append(MATE if b1.is_check() else 0)
            continue
        rs = []
        for r in replies:
            gr = gain(b1, r)
            b2 = b1.copy(stack=False)
            b2.push(r)
            ours = list(b2.legal_moves)
            if not ours:
                rs.append(MATE if b2.is_check() else gr)
            else:
                caps = [gain(b2, c) for c in ours if b2.is_capture(c)]
                rs.append(gr - max([0] + caps))
        scores.append(g - max(rs))
    return max(scores)


def _cls(v: int) -> int:
    return 0 if v < 0 else (1 if v == 0 else 2)


def label(board: chess.Board):
    return {"material": _cls(value_fast(board))}


def check(board: chess.Board):
    return {"material": _cls(value_brute(board))}


FAMILY = Family(
    name="T6",
    title="Composite",
    heads={"material": ("class", 3)},
    label=label,
    check=check,
    sample=balanced_sampler(label, "material", {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}),
)
