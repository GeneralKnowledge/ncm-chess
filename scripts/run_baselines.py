"""C0 gate 2: B0 and B1 on every family; B1 over the pre-registered seeds -> noise floor.

Writes results/c0/baselines.json. Reads the plan from prereg/c0.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncm_chess.baselines import b0_predict  # noqa: E402
from ncm_chess.datasets import load  # noqa: E402
from ncm_chess.metrics import family_scores, spread  # noqa: E402
from ncm_chess.tasks import FAMILIES  # noqa: E402
from ncm_chess.train import RECIPE, train_b1  # noqa: E402


def main():
    plan = json.loads((ROOT / "prereg" / "c0.json").read_text())
    assert plan["b1"]["recipe"] == RECIPE, "recipe drifted from the pre-registration"
    fams = sys.argv[1:] or plan["families"]
    path = ROOT / "results" / "c0" / "baselines.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for fam in fams:
        heads = FAMILIES[fam].heads
        d = load(fam, ROOT / "data")
        ytr = {h: d[f"train/{h}"] for h in heads}
        yte = {h: d[f"test/{h}"] for h in heads}
        b0 = family_scores(heads, yte, b0_predict(ytr, heads, len(d["test/fen"])))
        runs = []
        for seed in plan["b1"]["seeds"]:
            r = train_b1(d, heads, seed)
            runs.append(r)
            print(fam, "seed", seed, "test primary %.4f" % r["test"]["primary"], r["seconds"], "s", flush=True)
        prim = [r["test"]["primary"] for r in runs]
        per_head = {h: spread([r["test"]["heads"][h]["primary"] for r in runs]) for h in heads}
        out[fam] = {
            "title": FAMILIES[fam].title,
            "b0": b0,
            "b1_params": runs[0]["params"],
            "b1_flops_per_position": runs[0]["flops_per_position"],
            "b1_runs": runs,
            "b1_noise_floor": spread(prim),
            "b1_noise_floor_per_head": per_head,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
