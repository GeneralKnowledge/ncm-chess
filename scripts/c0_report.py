"""Write results/c0/REPORT.md from the C0 result files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "c0"


def main():
    val = json.loads((R / "validation.json").read_text())
    base = json.loads((R / "baselines.json").read_text())
    man = {f: json.loads((R / "datasets" / f"{f}.json").read_text()) for f in base}
    L = ["# C0 results", "",
         "NCM Chess (Neural Cognitive Models), stage C0. Pre-registration: `prereg/c0.json`. Cloud CPU only.", ""]
    L += ["## Gate 1: labels", "",
          f"**{'PASS' if val['gate_pass'] else 'FAIL'}.** Stored labels against an independent recomputation, first 10,000 test positions per family.", "",
          "| Family | Checked | Mismatches | Checker |", "| --- | --- | --- | --- |"]
    for f in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        v = val[f]
        L.append(f"| {f} | {v['checked']:,} | {v['mismatches']} | {v['checker']} |")
    e = val["T5_exhaustive"]
    L += ["", f"T5 exhaustive: every legal KQK, KRK and KPK position in both colours, {e['checked']:,} positions, "
          f"{e['mismatches']} mismatches against Syzygy WDL.", ""]
    L += ["## Datasets", "", "40,000 train / 5,000 val / 10,000 test per family, disjoint by position.", ""]
    for f, m in man.items():
        if "balanced_sampling" in m:
            nat = ", ".join(f"class {c}: {r:.1%}" for c, r in m["balanced_sampling"]["natural_class_rates"].items())
            L.append(f"- {f} is balanced by rejection sampling; natural rates over "
                     f"{m['balanced_sampling']['positions_drawn']:,} random positions: {nat}.")
    L += ["", "## Gate 2: baselines and noise floor", "",
          "Primary metric = mean over heads of micro-F1 (multilabel) or balanced accuracy (class), test split. "
          "B1 = MLP on planes, 5 seeds.", "",
          "| Family | B0 | B1 mean | B1 sd | 95% CI half-width | B1 params | B1 FLOPs/position |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for f, v in base.items():
        nf = v["b1_noise_floor"]
        L.append(f"| {f} {v['title']} | {v['b0']['primary']:.4f} | {nf['mean']:.4f} | {nf['sd']:.4f} | "
                 f"{nf['ci95_half_width']:.4f} | {v['b1_params']:,} | {v['b1_flops_per_position']:,} |")
    L += ["", "### Per head", "", "| Family | Head | B0 | B1 mean | B1 sd |", "| --- | --- | --- | --- | --- |"]
    for f, v in base.items():
        for h, s in v["b1_noise_floor_per_head"].items():
            L.append(f"| {f} | {h} | {v['b0']['heads'][h]['primary']:.4f} | {s['mean']:.4f} | {s['sd']:.4f} |")
    best = {f: [r["val_curve"].index(max(r["val_curve"])) + 1 for r in v["b1_runs"]] for f, v in base.items()}
    L += ["", "## Notes", "",
          "- Best validation epoch per seed (of 30): " + "; ".join(f"{f} {b}" for f, b in best.items()) + ". "
          "B1 is still improving at epoch 30 on T1 to T3 and overfits early on T5 and T6. The recipe is the "
          "pre-registered one and is not tuned after the fact; later stages compare arms at equal training steps, "
          "so this noise floor applies to this recipe only.",
          "- T6 sits well below B1's ceiling (about 0.51 against chance 0.33), which leaves room for the synergy tests "
          "it exists for. T2's hanging-piece head is the noisiest (sd about 0.04), so T2 comparisons need larger "
          "differences or more seeds.",
          "- B0 scores 0 on multilabel heads where every square's majority label is 0 (micro-F1 with no positive predictions)."]
    (R / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
