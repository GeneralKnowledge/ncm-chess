"""Paired games between two X1 engines (or an engine and a UCI anchor), with decision records."""
from __future__ import annotations

import json
import random
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine

from .infer import Net
from .search import Engine

MAX_PLIES = 300
ADJ_V, ADJ_PLIES = 0.9, 6

_ENG = {}


def get_engine(spec):
    """spec: ('net', arm, path), ('fast', arm, weights_bin) or ('uci', path, nodes)."""
    key = json.dumps(spec)
    if key not in _ENG:
        if spec[0] == "fast":  # compiled C engine (engine/), same search rules
            from .fast import FastEngine
            # arm suffix "-q8" = same weights with int8 dense layers (X3)
            _ENG[key] = FastEngine(spec[2], "fast-" + spec[1], int8=spec[1].endswith("-q8"))
        elif spec[0] == "net":
            _ENG[key] = Engine(Net(spec[1], spec[2]), spec[1])
        else:
            _ENG[key] = chess.engine.SimpleEngine.popen_uci(spec[1])
            _ENG[key].configure({"Threads": 1, "Hash": 16})
            if isinstance(spec[2], dict) and spec[2].get("options"):  # X4: e.g. {"MoveOverhead": 10}
                _ENG[key].configure(spec[2]["options"])
    return _ENG[key]


def think(spec, board, budget):
    e = get_engine(spec[:3])
    if spec[0] == "net":
        if len(spec) > 3:  # X1d: effort policy overrides the stage budget
            from .effort import search_kwargs
            pol = dict(spec[3], _net=e.net)
            mv, rec = e.search(board, **search_kwargs(pol))
            rec["engine"] = spec[3]["label"]
            return mv, rec
        return e.search(board, **budget)
    if spec[0] == "fast":
        if len(spec) > 3:  # own budget overriding the stage budget, e.g. {"label": "G-1600", "nodes": 1600}
            mv, rec = e.search(board, **{k: v for k, v in spec[3].items() if k != "label"})
            rec["engine"] = spec[3]["label"]
            return mv, rec
        return e.search(board, **budget)
    if isinstance(spec[2], dict):  # X4 form: ("uci", path, {"label", "nodes" | "movetime", "options"})
        limit = chess.engine.Limit(nodes=spec[2]["nodes"]) if "nodes" in spec[2] else chess.engine.Limit(time=spec[2]["movetime"])
    else:
        limit = chess.engine.Limit(nodes=spec[2])
    r = e.play(board, limit, info=chess.engine.INFO_SCORE)
    sc = r.info.get("score")
    v = None
    if sc is not None:
        v = sc.relative.wdl(model="sf").expectation() * 2 - 1
    label = spec[2]["label"] if isinstance(spec[2], dict) else "anchor"
    return r.move, dict(engine=label, move=r.move.uci(), search_value=v, nodes=r.info.get("nodes"), time=r.info.get("time"))


def play(args):
    gid, opening, white, black, budget, recdir = args
    board = chess.Board(opening)
    specs = {chess.WHITE: white, chess.BLACK: black}
    recs = []
    streak_side, streak = None, 0
    result, reason = None, None
    while True:
        if board.is_game_over(claim_draw=True):
            o = board.outcome(claim_draw=True)
            result = "1-0" if o.winner is True else "0-1" if o.winner is False else "1/2-1/2"
            reason = o.termination.name
            break
        if board.ply() >= MAX_PLIES:
            result, reason = "1/2-1/2", "MAX_PLIES"
            break
        mv, rec = think(specs[board.turn], board, budget)
        rec["ply"] = board.ply()
        recs.append(rec)
        v = rec.get("search_value")
        if v is not None:
            winner = board.turn if v > ADJ_V else (not board.turn) if v < -ADJ_V else None
            if winner is not None and winner == streak_side:
                streak += 1
            else:
                streak_side, streak = winner, (1 if winner is not None else 0)
            if streak >= ADJ_PLIES:
                result = "1-0" if winner == chess.WHITE else "0-1"
                reason = "ADJUDICATED"
                break
        board.push(mv)
    if recdir:
        with open(Path(recdir) / f"{gid}.jsonl", "w") as f:
            for r in recs:
                r["game_result"] = result
                f.write(json.dumps(r) + "\n")
    nm = lambda sp: (sp[3]["label"] if len(sp) > 3 else sp[1]) if sp[0] == "net" else (sp[3]["label"] if len(sp) > 3 else "fast-" + sp[1]) if sp[0] == "fast" else (sp[2]["label"] if isinstance(sp[2], dict) else "anchor")  # noqa: E731
    return dict(gid=gid, opening=opening, white=nm(white), black=nm(black), result=result, reason=reason, plies=board.ply())


def match(a, b, openings, budget, out_jsonl, recdir=None, workers=4):
    """Each opening played twice, colours reversed. a, b are engine specs."""
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    if recdir:
        Path(recdir).mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(out_jsonl).exists():
        done = {json.loads(l)["gid"] for l in open(out_jsonl)}
    jobs = []
    for i, op in enumerate(openings):
        for c in (0, 1):
            gid = f"{i:04d}-{c}"
            if gid in done:
                continue
            w, bl = (a, b) if c == 0 else (b, a)
            jobs.append((gid, op, w, bl, budget, recdir))
    with Pool(workers) as pool, open(out_jsonl, "a") as f:
        for r in pool.imap_unordered(play, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()


def pick_openings(seed: int, n: int, book="data/x1/book.txt"):
    lines = [l.strip() for l in open(book) if l.strip()]
    rng = random.Random(seed)
    return [l + " 0 5" for l in rng.sample(lines, n)]
