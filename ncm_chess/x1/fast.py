"""ctypes wrapper for the C engine (engine/libncm.so): same search rules as search.Engine, compiled."""
from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path

import numpy as np
import torch

from .models import QK, build

LIB = Path(__file__).resolve().parents[2] / "engine" / "libncm.so"


def export_weights(arm: str, pt: str, out: str):
    """Binary layout read by engine/nn.c net_load (G and Gs only)."""
    assert arm in ("G", "Gs") or arm.startswith("F")
    model, width = build(arm)
    model.load_state_dict(torch.load(pt, map_location="cpu"))
    sd = {k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()}
    stacks = sd["main.v2"].shape[0]
    with open(out, "wb") as f:
        hid = sd["main.v2"].shape[1]
        f.write(struct.pack("6i", width, sd["trunk.4.weight"].shape[0], QK, stacks, hid, sd["trunk.2.weight"].shape[0]))
        for a in (sd["trunk.0.weight"].T, sd["trunk.0.bias"], sd["trunk.2.weight"], sd["trunk.2.bias"],
                  sd["trunk.4.weight"], sd["trunk.4.bias"], sd["main.q.weight"], sd["main.q.bias"],
                  sd["main.k.weight"], sd["main.k.bias"], sd["main.v1.weight"], sd["main.v1.bias"],
                  sd["main.v2"], sd["main.v2b"]):
            f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())


class FastEngine:
    def __init__(self, weights_bin: str, name: str, incremental: bool = True, int8: bool = False):
        self.lib = ctypes.CDLL(str(LIB))
        self.lib.eng_new.restype = ctypes.c_void_p
        self.lib.eng_new.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.eng_search.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_double,
                                        ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.eng_eval.argtypes = [ctypes.c_void_p, ctypes.c_char_p] + [ctypes.POINTER(ctypes.c_float)] * 4 + [ctypes.c_char_p, ctypes.c_int]
        self.h = self.lib.eng_new(weights_bin.encode(), int(incremental) | (4 if int8 else 0))
        if not self.h:
            raise RuntimeError("could not load " + weights_bin)
        self.name = name
        self.buf = ctypes.create_string_buffer(1 << 16)

    def search(self, board, nodes: int | None = None, movetime: float | None = None, smart_prune: bool = False):
        root = board.root()
        moves = " ".join(m.uci() for m in board.move_stack)
        rc = self.lib.eng_search(self.h, root.fen().encode(), moves.encode(), int(nodes or 0), float(movetime or 0.0),
                                 int(smart_prune), self.buf, len(self.buf))
        if rc != 0:
            raise RuntimeError(f"eng_search failed {rc}")
        rec = json.loads(self.buf.value.decode())
        rec["engine"] = self.name
        rec["fen"] = board.fen()
        import chess
        return chess.Move.from_uci(rec["move"]), rec

    def evaluate(self, fen: str):
        v, e = ctypes.c_float(), ctypes.c_float()
        wdl = (ctypes.c_float * 3)()
        pri = (ctypes.c_float * 256)()
        n = self.lib.eng_eval(self.h, fen.encode(), ctypes.byref(v), ctypes.byref(e), wdl, pri, self.buf, len(self.buf))
        moves = self.buf.value.decode().split()
        return dict(zip(moves, list(pri)[:n])), v.value, e.value, list(wdl)
