"""C1 shifted test sets (5,000 positions per family, T5 excluded: its positions are
already uniform over all legal 3-piece positions)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncm_chess.datasets import build_shifted  # noqa: E402

if __name__ == "__main__":
    out = {}
    for fam in sys.argv[1:] or ["T1", "T3", "T4", "T2", "T6"]:
        out[fam] = build_shifted(fam, 5000, ROOT / "data")
        print(out[fam], flush=True)
    (ROOT / "results" / "c1").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "c1" / "shifted_sets.json").write_text(json.dumps(out, indent=2) + "\n")
