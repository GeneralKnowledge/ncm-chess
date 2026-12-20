"""Board encodings. C0 uses only planes (the input of B1); C1 adds the others."""
from __future__ import annotations

import chess
import numpy as np

PLANES_DIM = 12 * 64 + 1 + 4  # piece planes, side to move, castling rights


def planes(fen: str) -> np.ndarray:
    b = chess.Board(fen)
    x = np.zeros(PLANES_DIM, dtype=np.float32)
    for sq, p in b.piece_map().items():
        x[(p.piece_type - 1 + (0 if p.color == chess.WHITE else 6)) * 64 + sq] = 1.0
    x[768] = 1.0 if b.turn == chess.WHITE else 0.0
    x[769] = b.has_kingside_castling_rights(chess.WHITE)
    x[770] = b.has_queenside_castling_rights(chess.WHITE)
    x[771] = b.has_kingside_castling_rights(chess.BLACK)
    x[772] = b.has_queenside_castling_rights(chess.BLACK)
    return x


def planes_batch(fens) -> np.ndarray:
    return np.stack([planes(f) for f in fens])
