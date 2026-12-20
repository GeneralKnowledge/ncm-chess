"""C0 gate 1: every stored label must equal an independent recomputation.

For each family, the first 10,000 test positions are relabelled with the
family's `check` (independent code; Syzygy for T5) and compared head by head.
T5 is also checked exhaustively: every legal KQK, KRK and KPK position in both
colours against Syzygy WDL.
Writes results/c0/validation.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncm_chess.datasets import load  # noqa: E402
from ncm_chess.tasks import FAMILIES, endgames  # noqa: E402

N = 10_000


def _check_chunk(args):
    fam, fens, stored = args
    f = FAMILIES[fam]
    bad, skipped = [], 0
    for i, fen in enumerate(fens):
        b = chess.Board(fen)
        c = f.check(b)
        if c is None:
            skipped += 1
            continue
        for h, v in c.items():
            s = stored[h][i]
            s = s.tolist() if hasattr(s, "tolist") else s
            if s != v:
                bad.append((fen, h))
    return bad, skipped


def _t5_exhaustive_chunk(args):
    t, stm, wk = args
    res = endgames.table()
    bad, n = 0, 0
    for bk in range(64):
        for ps in range(64):
            i = endgames.idx(t, stm, wk, bk, ps)
            if res[i] == endgames.ILLEGAL:
                continue
            b = endgames._board(t, stm, wk, bk, ps)
            for board in (b, b.mirror()):
                n += 1
                if endgames.label(board) != endgames.check(board):
                    bad += 1
    return bad, n


def main():
    path = ROOT / "results" / "c0" / "validation.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    fams = [a for a in sys.argv[1:] if a != "T5_exhaustive"] or ["T1", "T2", "T3", "T4", "T5", "T6"]
    with Pool(4) as pool:
        for fam in fams:
            t0 = time.time()
            d = load(fam, ROOT / "data")
            fens = d["test/fen"][:N]
            heads = FAMILIES[fam].heads
            stored = {h: d[f"test/{h}"][:N] for h in heads}
            step = 250
            jobs = [(fam, fens[i:i + step], {h: stored[h][i:i + step] for h in heads}) for i in range(0, len(fens), step)]
            bad, skipped = [], 0
            for b, s in pool.map(_check_chunk, jobs):
                bad += b
                skipped += s
            out[fam] = {
                "checked": int(len(fens) - skipped),
                "skipped": skipped,
                "mismatches": len(bad),
                "examples": bad[:5],
                "checker": "Syzygy WDL (measurement only)" if fam == "T5" else "independent recomputation",
                "seconds": round(time.time() - t0, 1),
            }
            print(fam, out[fam], flush=True)
        t0 = time.time()
        if len(sys.argv) > 1 and "T5_exhaustive" not in sys.argv[1:]:
            jobs = []
        else:
            jobs = [(t, s, wk) for t in endgames.ORDER for s in (0, 1) for wk in range(64)]
        if jobs:
            bad = n = 0
            for b, k in pool.map(_t5_exhaustive_chunk, jobs):
                bad += b
                n += k
            out["T5_exhaustive"] = {"checked": n, "mismatches": bad, "seconds": round(time.time() - t0, 1)}
            print("T5 exhaustive", out["T5_exhaustive"], flush=True)
    out.pop("gate_pass", None)
    need = ["T1", "T2", "T3", "T4", "T5", "T6", "T5_exhaustive"]
    out["gate_pass"] = all(k in out and out[k]["mismatches"] == 0 and out[k]["checked"] > 0 for k in need)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
