"""C1 board encodings, all ending in the same readout so that only the encoding differs.

Every model = encoder(s) -> representation vector -> readout MLP (rep -> h -> outputs).
The readout width h is solved so each model has the same parameter budget.

E1 planes          773 one-hot inputs -> Linear -> ReLU (with the readout this is exactly B1)
E2 piece tokens    one token per piece (type, colour, square) + a global token, transformer
E3 square graph    64 squares as nodes, fixed geometric edges (lines, diagonals, knight,
                   king, pawn-capture directions); no attack or occupancy-dependent edges,
                   so the input never contains an attack map (T1's answer)
E4 relation tokens piece tokens whose attention gets a learned bias per geometric relation
                   between the two pieces' squares (same rank/file/diagonal, knight, adjacent)
"""
from __future__ import annotations

import chess
import numpy as np
import torch
from torch import nn

from .encode import planes

ENCODINGS = ["E1", "E2", "E3", "E4"]
NAMES = {"E1": "planes", "E2": "piece tokens", "E3": "square graph", "E4": "relation tokens"}
MAX_PIECES = 32


# ------------------------------------------------------------------ input features
def _globals(b: chess.Board) -> list[float]:
    return [
        1.0 if b.turn == chess.WHITE else 0.0,
        float(b.has_kingside_castling_rights(chess.WHITE)),
        float(b.has_queenside_castling_rights(chess.WHITE)),
        float(b.has_kingside_castling_rights(chess.BLACK)),
        float(b.has_queenside_castling_rights(chess.BLACK)),
    ]


def featurise(fens) -> dict[str, torch.Tensor]:
    """All inputs every encoder needs, computed once per dataset split."""
    n = len(fens)
    pl = np.zeros((n, 773), np.float32)
    tok = np.zeros((n, MAX_PIECES), np.int64)  # 0 = padding, 1..12 = piece kind
    sq = np.zeros((n, MAX_PIECES), np.int64)
    glob = np.zeros((n, 5), np.float32)
    board = np.zeros((n, 64), np.int64)  # 0 empty, 1..12 piece kind, per square
    for i, fen in enumerate(fens):
        b = chess.Board(fen)
        pl[i] = planes(fen)
        glob[i] = _globals(b)
        for j, (s, p) in enumerate(sorted(b.piece_map().items())):
            k = p.piece_type + (0 if p.color == chess.WHITE else 6)
            tok[i, j], sq[i, j] = k, s
            board[i, s] = k
    sq_t = torch.from_numpy(sq)
    rel = torch.full((n, MAX_PIECES + 1, MAX_PIECES + 1), N_REL, dtype=torch.uint8)
    rel[:, 1:, 1:] = REL[sq_t.unsqueeze(2), sq_t.unsqueeze(1)].to(torch.uint8)
    return {"planes": torch.from_numpy(pl), "tok": torch.from_numpy(tok), "sq": sq_t,
            "glob": torch.from_numpy(glob), "board": torch.from_numpy(board), "rel": rel}


def _relation_table() -> torch.Tensor:
    """64x64 geometric relation id: 0 none, 1 same rank, 2 same file, 3 diagonal,
    4 anti-diagonal, 5 knight, 6 adjacent (overrides lines), 7 same square."""
    r = torch.zeros(64, 64, dtype=torch.long)
    for a in range(64):
        fa, ra = a % 8, a // 8
        for b in range(64):
            fb, rb = b % 8, b // 8
            df, dr = fb - fa, rb - ra
            if a == b:
                r[a, b] = 7
            elif max(abs(df), abs(dr)) == 1:
                r[a, b] = 6
            elif dr == 0:
                r[a, b] = 1
            elif df == 0:
                r[a, b] = 2
            elif df == dr:
                r[a, b] = 3
            elif df == -dr:
                r[a, b] = 4
            elif {abs(df), abs(dr)} == {1, 2}:
                r[a, b] = 5
    return r


REL = _relation_table()
N_REL = 8


def _adjacency() -> torch.Tensor:
    """Square-graph edge types (6, 64, 64), row-normalised: line, diagonal, knight,
    king step, white-pawn capture direction, black-pawn capture direction."""
    A = torch.zeros(6, 64, 64)
    for a in range(64):
        fa, ra = a % 8, a // 8
        for b in range(64):
            if a == b:
                continue
            fb, rb = b % 8, b // 8
            df, dr = fb - fa, rb - ra
            if df == 0 or dr == 0:
                A[0, a, b] = 1
            if abs(df) == abs(dr):
                A[1, a, b] = 1
            if {abs(df), abs(dr)} == {1, 2}:
                A[2, a, b] = 1
            if max(abs(df), abs(dr)) == 1:
                A[3, a, b] = 1
            if abs(df) == 1 and dr == 1:
                A[4, a, b] = 1
            if abs(df) == 1 and dr == -1:
                A[5, a, b] = 1
    deg = A.sum(-1, keepdim=True).clamp(min=1)
    return A / deg


ADJ = _adjacency()


# ------------------------------------------------------------------ encoders
class PlanesEnc(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.lin = nn.Linear(773, width)
        self.out_dim = width

    def forward(self, x):
        return torch.relu(self.lin(x["planes"]))


class TokenEnc(nn.Module):
    """E2 (relations=False) and E4 (relations=True)."""

    def __init__(self, d: int = 32, layers: int = 2, heads: int = 4, relations: bool = False):
        super().__init__()
        self.d, self.h, self.relations = d, heads, relations
        self.kind = nn.Embedding(13, d)
        self.square = nn.Embedding(64, d)
        self.glob = nn.Linear(5, d)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({
                "qkv": nn.Linear(d, 3 * d), "o": nn.Linear(d, d), "n1": nn.LayerNorm(d),
                "f1": nn.Linear(d, 2 * d), "f2": nn.Linear(2 * d, d), "n2": nn.LayerNorm(d),
            }))
        if relations:
            self.rel_bias = nn.Embedding(N_REL + 1, heads * layers)  # +1: global token relation
        self.out_dim = 2 * d

    def forward(self, x):
        tok, sq, glob = x["tok"], x["sq"], x["glob"]
        B, T = tok.shape
        h = self.kind(tok) + self.square(sq)
        h = torch.cat([self.glob(glob).unsqueeze(1), h], 1)  # (B, 1+T, d)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), tok == 0], 1)
        mask = torch.zeros(B, 1, 1, T + 1).masked_fill(pad[:, None, None, :], float("-inf"))
        if self.relations:
            bias_all = self.rel_bias(x["rel"].long()).permute(0, 3, 1, 2)  # (B, H*L, T+1, T+1)
        dh = self.d // self.h
        for li, L in enumerate(self.layers):
            q, k, v = L["qkv"](h).view(B, T + 1, 3, self.h, dh).permute(2, 0, 3, 1, 4)
            att = q @ k.transpose(-1, -2) / dh ** 0.5 + mask
            if self.relations:
                att = att + bias_all[:, li * self.h:(li + 1) * self.h]
            a = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T + 1, self.d)
            h = L["n1"](h + L["o"](a))
            h = L["n2"](h + L["f2"](torch.relu(L["f1"](h))))
        keep = (~pad).float().unsqueeze(-1)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return torch.cat([h[:, 0], pooled], 1)


class GraphEnc(nn.Module):
    def __init__(self, d: int = 16, layers: int = 3):
        super().__init__()
        self.kind = nn.Embedding(13, d)
        self.square = nn.Embedding(64, d)
        self.glob = nn.Linear(5, d)
        self.self_lin = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.edge_lin = nn.ModuleList(nn.Linear(d, 6 * d, bias=False) for _ in range(layers))
        self.d = d
        self.register_buffer("adj", ADJ.clone(), persistent=False)
        self.out_dim = 64 * d

    def forward(self, x):
        h = self.kind(x["board"]) + self.square.weight.unsqueeze(0) + self.glob(x["glob"]).unsqueeze(1)
        B = h.shape[0]
        for s, e in zip(self.self_lin, self.edge_lin):
            m = e(h).view(B, 64, 6, self.d).permute(2, 0, 1, 3)  # (6, B, 64, d)
            agg = torch.einsum("tij,tbjd->bid", self.adj, m)
            h = torch.relu(s(h) + agg) + h
        return h.reshape(B, -1)


def make_encoder(name: str, small: bool = False) -> nn.Module:
    if name == "E1":
        return PlanesEnc(64 if small else 256)
    if name == "E2":
        return TokenEnc(d=24 if small else 32, relations=False)
    if name == "E3":
        return GraphEnc(d=8 if small else 16, layers=3)
    if name == "E4":
        return TokenEnc(d=24 if small else 32, relations=True)
    raise ValueError(name)


# ------------------------------------------------------------------ full model
class Model(nn.Module):
    def __init__(self, encoders: list[str], out: int, target_params: int, small: bool = False):
        super().__init__()
        self.names = encoders
        self.encs = nn.ModuleList(make_encoder(e, small or len(encoders) > 1) for e in encoders)
        rep = sum(e.out_dim for e in self.encs)
        core = sum(p.numel() for p in self.encs.parameters())
        # readout rep -> h -> h -> out for single planes (exactly B1's shape); rep -> h -> out otherwise
        self.two_hidden = encoders == ["E1"] and not small
        if self.two_hidden:
            # B1: 773 -> w -> w -> out, solve w so total ~ target (encoder width = w)
            from .baselines import b1_width

            w = b1_width(773, out, target_params)
            self.encs = nn.ModuleList([PlanesEnc(w)])
            self.readout = nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, out))
        else:
            h = max(8, (target_params - core - out) // (rep + 1 + out))
            self.readout = nn.Sequential(nn.Linear(rep, h), nn.ReLU(), nn.Linear(h, out))

    def forward(self, x):
        return self.readout(torch.cat([e(x) for e in self.encs], 1))
