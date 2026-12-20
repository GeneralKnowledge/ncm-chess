"""Build C0 datasets for every family (or those named): python scripts/build_datasets.py [T1 T2 ...]"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncm_chess.datasets import build  # noqa: E402

SIZES = {"train": 40_000, "val": 5_000, "test": 10_000}
ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    fams = sys.argv[1:] or ["T1", "T2", "T3", "T4", "T5", "T6"]
    for fam in fams:
        m = build(fam, SIZES, ROOT / "data")
        (ROOT / "results" / "c0" / "datasets").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "data" / f"{fam}.json", ROOT / "results" / "c0" / "datasets" / f"{fam}.json")
        print(fam, json.dumps(m["sizes"]), m["seconds"], "s", flush=True)
