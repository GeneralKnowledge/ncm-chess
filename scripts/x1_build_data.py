"""Build X1 data from Lichess shards: positions, moves, results, aux labels.

Usage: python3 scripts/x1_build_data.py /tmp/lichess/s*.parquet
Writes data/x1/{train,val,test}.npz and data/x1/book.txt, results/x1/data_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.x1 import features as F  # noqa: E402

OUT = Path("data/x1")
COMMENT = re.compile(r"\{[^}]*\}")
MOVENUM = re.compile(r"\d+\.(\.\.)?")
PER_GAME = 8
MIN_PLY = 10


def split_of(site: str) -> str:
    h = int(hashlib.md5(site.encode()).hexdigest(), 16) % 100
    return "test" if h < 2 else "val" if h < 4 else "book" if h < 5 else "train"


def parse(movetext: str):
    t = MOVENUM.sub(" ", COMMENT.sub(" ", movetext)).split()
    return [x for x in t if x not in ("1-0", "0-1", "1/2-1/2", "*")]


def game_rows(args):
    site, result, movetext = args
    split = split_of(site)
    sans = parse(movetext)
    b = chess.Board()
    moves = []
    try:
        for s in sans:
            m = b.parse_san(s)
            moves.append(m)
            b.push(m)
    except Exception:
        return split, [], None
    n = len(moves)
    if split == "book":
        if n < 20:
            return split, [], None
        bb = chess.Board()
        for m in moves[:8]:
            bb.push(m)
        return split, [], bb.fen()
    white_score = {"1-0": 2, "0-1": 0, "1/2-1/2": 1}[result]
    cand = list(range(MIN_PLY, n))
    rng = random.Random(int(hashlib.md5(site.encode()).hexdigest()[:8], 16))
    picks = sorted(rng.sample(cand, min(PER_GAME, len(cand)))) if cand else []
    rows = []
    b = chess.Board()
    pi = 0
    for ply, m in enumerate(moves):
        if pi < len(picks) and ply == picks[pi]:
            pi += 1
            nb = F.norm(b)
            nm = F.norm_move(b, m)
            wdl = white_score if b.turn == chess.WHITE else 2 - white_score
            aux = F.aux_labels(nb, n - ply)
            aux = {h: (np.packbits(np.array(v, np.uint8)) if h in F.MULTI else v) for h, v in aux.items()}
            rows.append((np.packbits(F.planes(nb)), F.move_index(nm), int(nm.promotion is not None and nm.promotion != chess.QUEEN),
                         wdl, ply, F.stack_bucket(nb), F.nonpawn_material(nb), aux, site))
        b.push(m)
    return split, rows, None


def games(paths):
    for p in paths:
        t = pq.read_table(p, columns=["Site", "WhiteElo", "BlackElo", "Result", "Termination", "TimeControl", "movetext"])
        m = pc.and_(pc.greater_equal(t["WhiteElo"], 2000), pc.greater_equal(t["BlackElo"], 2000))
        m = pc.and_(m, pc.equal(t["Termination"], "Normal"))
        t = t.filter(m)
        for site, res, tc, mt in zip(t["Site"].to_pylist(), t["Result"].to_pylist(), t["TimeControl"].to_pylist(), t["movetext"].to_pylist()):
            if tc == "-" or res not in ("1-0", "0-1", "1/2-1/2"):
                continue
            if int(tc.split("+")[0]) < 180:
                continue
            yield site, res, mt


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    buf = {"train": [], "val": [], "test": []}
    book = set()
    ngames = {"train": 0, "val": 0, "test": 0, "book": 0}
    with Pool(4) as pool:
        for i, (split, rows, bf) in enumerate(pool.imap_unordered(game_rows, games(paths), chunksize=64)):
            if bf:
                book.add(" ".join(bf.split()[:4]))
            if split in buf and rows:
                buf[split].extend(rows)
            ngames[split] += 1
            if i % 50000 == 0:
                print(i, {k: len(v) for k, v in buf.items()}, flush=True)
    manifest = {"shards": [str(p) for p in paths], "games": ngames, "positions": {}}
    for split, rows in buf.items():
        d = {
            "x": np.stack([r[0] for r in rows]),
            "move": np.array([r[1] for r in rows], np.int16),
            "underpromo": np.array([r[2] for r in rows], np.uint8),
            "wdl": np.array([r[3] for r in rows], np.uint8),
            "ply": np.array([r[4] for r in rows], np.int16),
            "stack": np.array([r[5] for r in rows], np.uint8),
            "npm": np.array([r[6] for r in rows], np.uint8),
            "game": np.array([int(hashlib.md5(r[8].encode()).hexdigest()[:8], 16) for r in rows], np.uint32),
        }
        for h in F.MULTI:
            d[h] = np.stack([r[7][h] for r in rows])
        for h in F.CLASS:
            d[h] = np.array([r[7][h] for r in rows], np.uint8)
        np.savez(OUT / f"{split}.npz", **d)
        manifest["positions"][split] = len(rows)
        manifest[f"wdl_{split}"] = np.bincount(d["wdl"], minlength=3).tolist()
    bl = sorted(book)
    (OUT / "book.txt").write_text("\n".join(bl) + "\n")
    manifest["book_unique"] = len(bl)
    Path("results/x1").mkdir(parents=True, exist_ok=True)
    Path("results/x1/data_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
