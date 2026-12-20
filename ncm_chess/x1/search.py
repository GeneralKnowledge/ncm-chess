"""Shared batched PUCT search for all X1 arms, with a decision record per move."""
from __future__ import annotations

import math
import time

import chess
import numpy as np

from . import features as F

CPUCT = 1.5
BATCH = 8
FPU_REDUCTION = 0.3
VLOSS = 1


class Node:
    __slots__ = ("moves", "P", "N", "W", "kids", "value", "err", "terminal")

    def __init__(self):
        self.moves = None
        self.kids = None
        self.terminal = None


def terminal_value(b: chess.Board):
    """Value for side to move if the game is over (or drawn by repetition in the tree), else None."""
    if b.is_checkmate():
        return -1.0
    if b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2):
        return 0.0
    return None


class Engine:
    def __init__(self, net, name: str):
        self.net, self.name = net, name

    def features(self, b: chess.Board):
        nb = F.norm(b)
        return F.planes(nb), F.stack_bucket(nb), list(b.legal_moves), b.turn

    def evaluate(self, boards):
        return self.evaluate_feats([self.features(b) for b in boards])

    def evaluate_feats(self, feats):
        x = np.stack([f[0] for f in feats]).astype(np.float32)
        stack = np.array([f[1] for f in feats])
        q, k, wdl, err, gate = self.net(x, stack)
        res = []
        for i, (_, _, moves, turn) in enumerate(feats):
            logits = np.empty(len(moves), np.float32)
            for j, m in enumerate(moves):
                fm, tm = (m.from_square, m.to_square) if turn == chess.WHITE else (chess.square_mirror(m.from_square), chess.square_mirror(m.to_square))
                logits[j] = q[i, fm] @ k[i, tm] - (3.0 if (m.promotion and m.promotion != chess.QUEEN) else 0.0)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            res.append((moves, p, float(wdl[i, 2] - wdl[i, 0]), float(err[i]), None if gate is None else gate[i], wdl[i]))
        return res

    def expand(self, node, r):
        moves, p, v, e, _, _ = r
        node.moves, node.P = moves, p
        node.N = np.zeros(len(moves), np.float64)
        node.W = np.zeros(len(moves), np.float64)
        node.kids = [None] * len(moves)
        node.value, node.err = v, e

    def select(self, node):
        sqrtN = math.sqrt(node.N.sum() + 1)
        fpu = node.value - FPU_REDUCTION
        Q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), fpu)
        U = CPUCT * node.P * sqrtN / (1 + node.N)
        return int(np.argmax(Q + U))

    def search(self, board: chess.Board, nodes: int | None = None, movetime: float | None = None, budget_fn=None, smart_prune: bool = False):
        t0 = time.perf_counter()
        root = Node()
        rr = self.evaluate([board])[0]
        self.expand(root, rr)
        root_gate, root_wdl = rr[4], rr[5]
        if budget_fn is not None:
            nodes = int(budget_fn(board, rr))
        budget = nodes
        used = 1
        best_hist = []
        while True:
            if nodes is not None and used >= nodes:
                break
            if movetime is not None and time.perf_counter() - t0 >= movetime:
                break
            paths, leaves, feats = [], [], []
            b = board  # push/pop in place; restored after each descent
            for _ in range(BATCH):
                node, path = root, []
                while True:
                    i = self.select(node)
                    path.append((node, i))
                    node.N[i] += VLOSS
                    node.W[i] -= VLOSS
                    b.push(node.moves[i])
                    kid = node.kids[i]
                    if kid is None:
                        kid = Node()
                        node.kids[i] = kid
                        kid.terminal = terminal_value(b)
                        break
                    if kid.terminal is not None or kid.moves is None:
                        break
                    node = kid
                feats.append(self.features(b) if (kid.terminal is None and kid.moves is None) else None)
                for _ in path:
                    b.pop()
                paths.append(path)
                leaves.append(kid)
            uniq, seen = [], set()
            for j, lf in enumerate(leaves):
                if feats[j] is not None and id(lf) not in seen:
                    seen.add(id(lf))
                    uniq.append(j)
            if uniq:
                for j, r in zip(uniq, self.evaluate_feats([feats[j] for j in uniq])):
                    self.expand(leaves[j], r)
                used += len(uniq)
            used += sum(1 for lf in leaves if lf.terminal is not None)  # terminal visits count as nodes (playouts)
            for path, lf in zip(paths, leaves):
                v = lf.terminal if lf.terminal is not None else lf.value  # value for side to move at leaf
                for node, i in reversed(path):
                    v = -v  # value from the perspective of the side that moved into the child
                    node.N[i] += 1 - VLOSS
                    node.W[i] += v + VLOSS
            best_hist.append(int(np.argmax(root.N)))
            if smart_prune and nodes is not None and len(root.N) > 1:
                top2 = np.sort(root.N)[-2:]
                if top2[1] - top2[0] > nodes - used:
                    break  # no other move can overtake the best within the remaining budget
            if nodes is None and movetime is None:
                break
        best = int(np.argmax(root.N))
        order = np.argsort(-root.N)[:5]
        changes = sum(1 for a, b in zip(best_hist, best_hist[1:]) if a != b)
        last_change = max([j + 1 for j, (a, b) in enumerate(zip(best_hist, best_hist[1:])) if a != b], default=0)
        rec = dict(
            engine=self.name,
            fen=board.fen(),
            move=root.moves[best].uci(),
            nodes=used,
            budget=budget,
            time=round(time.perf_counter() - t0, 4),
            root_value=round(root.value, 4),
            root_wdl=[round(float(v), 4) for v in root_wdl],
            root_uncertainty=round(root.err, 4),
            search_value=round(float(root.W[best] / max(root.N[best], 1)), 4),
            candidates=[dict(move=root.moves[j].uci(), prior=round(float(root.P[j]), 4), visits=int(root.N[j]),
                             q=round(float(root.W[j] / root.N[j]), 4) if root.N[j] else None) for j in order],
            policy_choice=root.moves[int(np.argmax(root.P))].uci(),
            best_changes=changes,
            last_change_batch=last_change,
            batches=len(best_hist),
            gate=None if root_gate is None else [round(float(g), 3) for g in root_gate],
        )
        return root.moves[best], rec
