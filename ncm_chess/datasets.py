"""Build split-disjoint datasets for a task family.

Splits come from separate seed streams (test, val, train) and are de-duplicated
across splits by position identity, so no position appears in two splits.
Output: data/<family>.npz (FENs and labels per split) + data/<family>.json manifest.
"""
from __future__ import annotations

import json
import hashlib
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .positions import position_key
from .tasks import FAMILIES

SPLIT_SEED = {"test": 3_000_000, "val": 2_000_000, "train": 1_000_000}
CHUNK = 500


def _chunk(args):
    family, seed, n = args
    f = FAMILIES[family]
    boards = f.sample(seed, n, None)
    stats = getattr(f.sample, "stats", None)
    return [b.fen() for b in boards], [f.label(b) for b in boards], dict(stats) if stats else None


def source_hash() -> str:
    """sha256 of the generator code (positions + tasks), so a manifest names the exact labellers."""
    root = Path(__file__).resolve().parent
    files = [root / "positions.py", root / "naive.py"] + sorted((root / "tasks").glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def build(family: str, sizes: dict[str, int], out_dir: Path, workers: int = 4) -> dict:
    f = FAMILIES[family]
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    arrays: dict[str, np.ndarray] = {}
    draws, counts = 0, {}
    t0 = time.time()
    for split in ("test", "val", "train"):
        need, chunk_id = sizes[split], 0
        fens: list[str] = []
        labels: list[dict] = []
        with Pool(workers) as pool:
            while len(fens) < need:
                k = max(1, -(-(need - len(fens)) // CHUNK))
                jobs = [(family, SPLIT_SEED[split] + chunk_id + i, CHUNK) for i in range(k)]
                chunk_id += k
                for cf, cl, st in pool.map(_chunk, jobs):
                    if st:
                        draws += st["draws"]
                        for c, v in st["counts"].items():
                            counts[c] = counts.get(c, 0) + v
                    for fen, lab in zip(cf, cl):
                        key = " ".join(fen.split(" ")[:4])
                        if key in seen or len(fens) >= need:
                            continue
                        seen.add(key)
                        fens.append(fen)
                        labels.append(lab)
        arrays[f"{split}/fen"] = np.array(fens)
        for head, (kind, n) in f.heads.items():
            if kind == "multilabel":
                arrays[f"{split}/{head}"] = np.array([lab[head] for lab in labels], dtype=np.uint8)
            else:
                arrays[f"{split}/{head}"] = np.array([lab[head] for lab in labels], dtype=np.int64)
    np.savez_compressed(out_dir / f"{family}.npz", **arrays)
    manifest = {
        "family": family,
        "title": f.title,
        "version": f.version,
        "heads": {h: list(v) for h, v in f.heads.items()},
        "sizes": {s: int(len(arrays[f"{s}/fen"])) for s in ("train", "val", "test")},
        "split_seeds": SPLIT_SEED,
        "chunk": CHUNK,
        "generator_sha256_16": source_hash(),
        "seconds": round(time.time() - t0, 1),
        "label_rates": {},
    }
    for head, (kind, n) in f.heads.items():
        y = arrays[f"train/{head}"]
        if kind == "multilabel":
            manifest["label_rates"][head] = {"positives_per_position": float(y.sum(1).mean())}
        else:
            manifest["label_rates"][head] = {str(c): float((y == c).mean()) for c in range(n)}
    if draws:
        manifest["balanced_sampling"] = {
            "positions_drawn": draws,
            "natural_class_rates": {str(c): v / draws for c, v in sorted(counts.items())},
        }
    (out_dir / f"{family}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(family: str, data_dir: Path):
    z = np.load(data_dir / f"{family}.npz")
    return {k: z[k] for k in z.files}


SHIFT = {"min_plies": 101, "max_plies": 160, "aggressive_share": 0.0, "seed": 4_000_000}


def _shift_chunk(args):
    from . import positions

    positions.MIN_PLIES, positions.MAX_PLIES = SHIFT["min_plies"], SHIFT["max_plies"]
    positions.AGGRESSIVE_SHARE = SHIFT["aggressive_share"]
    return _chunk(args)


def build_shifted(family: str, n: int, data_dir: Path, workers: int = 4) -> dict:
    """A test set from a different position distribution: long uniform-random
    playouts (101-160 plies, no capture/check preference), so later-game
    material and structure than training. Disjoint from the family's splits."""
    f = FAMILIES[family]
    d = load(family, data_dir)
    seen = {" ".join(x.split(" ")[:4]) for s in ("train", "val", "test") for x in d[f"{s}/fen"]}
    fens, labels, chunk_id = [], [], 0
    t0 = time.time()
    with Pool(workers) as pool:
        while len(fens) < n:
            k = max(1, -(-(n - len(fens)) // CHUNK))
            jobs = [(family, SHIFT["seed"] + chunk_id + i, CHUNK) for i in range(k)]
            chunk_id += k
            for cf, cl, _ in pool.map(_shift_chunk, jobs):
                for fen, lab in zip(cf, cl):
                    key = " ".join(fen.split(" ")[:4])
                    if key in seen or len(fens) >= n:
                        continue
                    seen.add(key)
                    fens.append(fen)
                    labels.append(lab)
    arrays = {"shifted/fen": np.array(fens)}
    for head, (kind, _) in f.heads.items():
        arrays[f"shifted/{head}"] = np.array([lab[head] for lab in labels],
                                             dtype=np.uint8 if kind == "multilabel" else np.int64)
    np.savez_compressed(data_dir / f"{family}-shifted.npz", **arrays)
    return {"family": family, "n": len(fens), "profile": SHIFT, "seconds": round(time.time() - t0, 1),
            "generator_sha256_16": source_hash()}
