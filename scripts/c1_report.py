"""Write results/c1/REPORT.md and results/c1/summary.json from results/c1/runs.jsonl."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncm_chess.c1 import predict_from_probs  # noqa: E402
from ncm_chess.datasets import load  # noqa: E402
from ncm_chess.encoders import NAMES  # noqa: E402
from ncm_chess.metrics import T95, family_scores  # noqa: E402
from ncm_chess.tasks import FAMILIES  # noqa: E402

R = ROOT / "results" / "c1"
ENC = ["E1", "E2", "E3", "E4"]
FAMS = ["T1", "T2", "T3", "T4", "T5", "T6"]


def ci(vals):
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return m, float("nan"), float("nan")
    sd = float(np.std(vals, ddof=1))
    return m, sd, T95[n - 1] * sd / math.sqrt(n)


def paired(a: dict, b: dict):
    seeds = sorted(set(a) & set(b))
    return ci([a[s] - b[s] for s in seeds]) + (len(seeds),)


def fmt_diff(d):
    m, _, h, n = d
    if n < 2:
        return f"{m:+.4f} (n={n})"
    sig = " *" if abs(m) > h else ""
    return f"{m:+.4f} ± {h:.4f}{sig}"


def main():
    runs = [json.loads(l) for l in (R / "runs.jsonl").read_text().splitlines()]
    main_runs = defaultdict(dict)  # (fam, enc) -> seed -> run
    for r in runs:
        if r["kind"] == "main":
            main_runs[(r["family"], r["encodings"][0])][r["seed"]] = r
    S = {"families": {}}
    L = ["# C1 results: board representations", "",
         "NCM Chess (Neural Cognitive Models), stage C1. Pre-registration: `prereg/c1.json`. Cloud CPU only. "
         "All models ~250,000 parameters, same recipe and training steps. "
         "Differences are paired by seed against planes (E1), with 95% t intervals; * = interval excludes zero.", ""]

    # ---------------------------------------------------------------- representation
    L += ["## 1. Representation: test score at equal budget", "",
          "| Family | " + " | ".join(f"{e} {NAMES[e]}" for e in ENC) + " | Best (H1b) |",
          "| --- | " + " | ".join("---" for _ in ENC) + " | --- |"]
    diffs = ["", "Paired difference against planes (E1):", "",
             "| Family | " + " | ".join(f"{e} - E1" for e in ENC[1:]) + " |", "| --- | --- | --- | --- |"]
    for fam in FAMS:
        cells, fam_sum = [], {}
        sc = {e: {s: r["test"]["primary"] for s, r in main_runs[(fam, e)].items()} for e in ENC}
        for e in ENC:
            if not sc[e]:
                cells.append("–")
                continue
            m, sd, h = ci(list(sc[e].values()))
            cells.append(f"{m:.4f} ± {sd:.4f} (n={len(sc[e])})")
            fam_sum[e] = {"mean": m, "sd": sd, "n": len(sc[e])}
        # H1b: winner beats every other encoding beyond the paired interval
        avail = [e for e in ENC if sc[e]]
        winner = "–"
        if avail:
            top = max(avail, key=lambda e: fam_sum[e]["mean"])
            beats = [paired(sc[top], sc[o]) for o in avail if o != top]
            winner = f"{top} (clear)" if all(d[0] > d[2] for d in beats) else f"{top} (not clear)"
        L.append(f"| {fam} {FAMILIES[fam].title} | " + " | ".join(cells) + f" | {winner} |")
        diffs.append(f"| {fam} | " + " | ".join(fmt_diff(paired(sc[e], sc["E1"])) if sc[e] and sc["E1"] else "–"
                                                 for e in ENC[1:]) + " |")
        S["families"][fam] = {"test": fam_sum, "winner": winner}
    L += diffs

    # ---------------------------------------------------------------- sample efficiency
    L += ["", "## 2. Sample efficiency (from validation curves)", "",
          "Training examples seen (thousands) until validation first reaches 90% of the best final validation "
          "score of any encoding on that family; mean over seeds (– = not reached in 30 epochs). "
          "AULC = mean validation score over the 30 epochs.", "",
          "| Family | " + " | ".join(f"{e} examples | {e} AULC" for e in ENC) + " |",
          "| --- | " + " | ".join("--- | ---" for _ in ENC) + " |"]
    for fam in FAMS:
        rs = {e: list(main_runs[(fam, e)].values()) for e in ENC}
        best_final = max((r["best_val"] for e in ENC for r in rs[e]), default=0)
        thr = 0.9 * best_final
        cells = []
        for e in ENC:
            if not rs[e]:
                cells.append("– | –")
                continue
            reach = []
            for r in rs[e]:
                idx = next((i for i, v in enumerate(r["val_curve"]) if v >= thr), None)
                reach.append(None if idx is None else (idx + 1) * 40)
            got = [x for x in reach if x is not None]
            ex = f"{np.mean(got):.0f}" + ("" if len(got) == len(reach) else f" ({len(got)}/{len(reach)})") if got else "–"
            aulc = np.mean([np.mean(r["val_curve"]) for r in rs[e]])
            cells.append(f"{ex} | {aulc:.4f}")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- stability
    L += ["", "## 3. Training stability", "",
          "Seed sd of the test score, and mean absolute epoch-to-epoch change of the validation score after epoch 5. "
          "Best epoch = mean best-validation epoch of 30.", "",
          "| Family | " + " | ".join(f"{e} sd | {e} wobble | {e} best epoch" for e in ENC) + " |",
          "| --- | " + " | ".join("--- | --- | ---" for _ in ENC) + " |"]
    for fam in FAMS:
        cells = []
        for e in ENC:
            rs = list(main_runs[(fam, e)].values())
            if not rs:
                cells.append("– | – | –")
                continue
            sd = np.std([r["test"]["primary"] for r in rs], ddof=1) if len(rs) > 1 else float("nan")
            wob = np.mean([np.mean(np.abs(np.diff(r["val_curve"][5:]))) for r in rs])
            be = np.mean([r["best_epoch"] for r in rs])
            cells.append(f"{sd:.4f} | {wob:.4f} | {be:.1f}")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- generalisation
    L += ["", "## 4. Generalisation", "",
          "Gap = train-subset score minus test score (memorisation). Shift = test minus shifted-test score "
          "(shifted set: 101-160-ply uniform-random playouts; T5 has none). Shifted score in brackets.", "",
          "| Family | " + " | ".join(f"{e} gap | {e} shift" for e in ENC) + " |",
          "| --- | " + " | ".join("--- | ---" for _ in ENC) + " |"]
    for fam in FAMS:
        cells = []
        for e in ENC:
            rs = list(main_runs[(fam, e)].values())
            if not rs:
                cells.append("– | –")
                continue
            gap = np.mean([r["train_subset_primary"] - r["test"]["primary"] for r in rs])
            if "shifted" in rs[0]:
                sh = np.mean([r["shifted"]["primary"] for r in rs])
                drop = np.mean([r["test"]["primary"] - r["shifted"]["primary"] for r in rs])
                cells.append(f"{gap:+.4f} | {drop:+.4f} ({sh:.4f})")
            else:
                cells.append(f"{gap:+.4f} | –")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- T6 combinations
    L += ["", "## 5. T6 combinations: does an encoding help more in combination than alone?", ""]
    heads = FAMILIES["T6"].heads
    comb = defaultdict(dict)
    for r in runs:
        if r["family"] == "T6" and r["kind"].startswith("b2"):
            comb[r["kind"]][r["seed"]] = r
    d6 = load("T6", ROOT / "data")
    y_test = {h: d6[f"test/{h}"] for h in heads}
    zs = np.load(ROOT / "data" / "T6-shifted.npz")
    y_shift = {h: zs[f"shifted/{h}"] for h in heads}

    def fused(kind, encs, seeds, small, split):
        out = {}
        for s in seeds:
            ps = []
            for e in encs:
                f = R / "probs" / f"{kind}_T6_{e}_{s}_{int(small)}_30.npz"
                if not f.exists():
                    break
                ps.append(np.load(f)[f"{split}/material"])
            if len(ps) == len(encs):
                p = {"material": np.mean(ps, 0)}
                y = y_test if split == "test" else y_shift
                out[s] = family_scores(heads, y, predict_from_probs(p, heads))["primary"]
        return out

    rows = [("B2: all four in one network (250K)", {s: r["test"]["primary"] for s, r in comb["b2_all"].items()},
             {s: r["shifted"]["primary"] for s, r in comb["b2_all"].items()})]
    for e in ENC:
        k = f"b2_minus_{e}"
        rows.append((f"B2 without {e} {NAMES[e]} (250K)", {s: r["test"]["primary"] for s, r in comb[k].items()},
                     {s: r["shifted"]["primary"] for s, r in comb[k].items()}))
    rows.append(("B3: late fusion of 4 small models (4 x 62.5K)", fused("b3_member", ENC, [1, 2, 3], True, "test"),
                 fused("b3_member", ENC, [1, 2, 3], True, "shifted")))
    rows.append(("Reference: late fusion of 4 full-size models (1M, not equal budget)",
                 fused("main", ENC, [1, 2, 3, 4, 5], False, "test"), fused("main", ENC, [1, 2, 3, 4, 5], False, "shifted")))
    for e in ENC:
        rs = main_runs[("T6", e)]
        rows.append((f"Single {e} {NAMES[e]} (250K)", {s: r["test"]["primary"] for s, r in rs.items()},
                     {s: r["shifted"]["primary"] for s, r in rs.items()}))
    L += ["| Arm | Test | Shifted | n |", "| --- | --- | --- | --- |"]
    S["t6"] = {}
    for name, t, sh in rows:
        if not t:
            continue
        m, sd, _ = ci(list(t.values()))
        ms = np.mean(list(sh.values())) if sh else float("nan")
        L.append(f"| {name} | {m:.4f} ± {sd:.4f} | {ms:.4f} | {len(t)} |")
        S["t6"][name] = {"test": m, "sd": sd, "shifted": float(ms), "n": len(t)}
    if comb["b2_all"]:
        all_t = {s: r["test"]["primary"] for s, r in comb["b2_all"].items()}
        L += ["", "Contribution of each encoding inside the combination (B2 all minus B2 without it, paired by seed), "
              "next to its rank when used alone:", "",
              "| Encoding | Alone (rank of 4) | Contribution in combination | Combination vs best single |",
              "| --- | --- | --- | --- |"]
        alone = {e: np.mean([r["test"]["primary"] for r in main_runs[("T6", e)].values()]) for e in ENC
                 if main_runs[("T6", e)]}
        order = sorted(alone, key=lambda e: -alone[e])
        best_single = order[0] if order else None
        vs_best = fmt_diff(paired(all_t, {s: r["test"]["primary"] for s, r in main_runs[("T6", best_single)].items()})) if best_single else "–"
        b3 = fused("b3_member", ENC, [1, 2, 3], True, "test")
        best_t = {s: r["test"]["primary"] for s, r in main_runs[("T6", best_single)].items()}
        L_extra = ["", "Paired comparisons (seeds 1-3):", "",
                   f"- B3 late fusion (equal parameters) minus B2 all-in-one: {fmt_diff(paired(b3, all_t))}",
                   f"- B3 late fusion minus best single encoding ({best_single}): {fmt_diff(paired(b3, best_t))}",
                   f"- B2 all-in-one minus best single encoding ({best_single}): {fmt_diff(paired(all_t, best_t))}",
                   "- Budget note: B3's four members have equal total parameters, but each is trained for the full "
                   "schedule, so B3 uses four times the gradient steps of B2 (each step on a quarter-size model)."]
        for e in ENC:
            minus = {s: r["test"]["primary"] for s, r in comb[f"b2_minus_{e}"].items()}
            c = fmt_diff(paired(all_t, minus)) if minus else "–"
            L.append(f"| {e} {NAMES[e]} | {alone.get(e, float('nan')):.4f} ({order.index(e) + 1 if e in order else '–'}) | {c} | "
                     f"{vs_best if e == ENC[0] else ''} |")
        L += L_extra

    # ---------------------------------------------------------------- learning curves
    longs = [r for r in runs if r["kind"] == "long"]
    if longs:
        L += ["", "## 6. Separate learning-curve analysis (exploratory, seed 1, 60 epochs)", "",
              "Validation score at epochs 10, 20, 30, 45 and 60. Not part of the primary comparison.", "",
              "| Family | Encoding | ep10 | ep20 | ep30 | ep45 | ep60 | best epoch |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in longs:
            c = r["val_curve"]
            L.append(f"| {r['family']} | {r['encodings'][0]} | " + " | ".join(f"{c[i - 1]:.4f}" for i in (10, 20, 30, 45, 60))
                     + f" | {r['best_epoch']} |")

    # ---------------------------------------------------------------- budget
    L += ["", "## 7. Budget accounting", "", "| Encoding | Parameters (T6) | Inference FLOPs per position (T6) |", "| --- | --- | --- |"]
    for e in ENC:
        rs = list(main_runs[("T6", e)].values())
        if rs:
            L.append(f"| {e} {NAMES[e]} | {rs[0]['params']:,} | {rs[0]['flops_per_position']:,} |")
    if comb["b2_all"]:
        r = next(iter(comb["b2_all"].values()))
        L.append(f"| B2 all four | {r['params']:,} | {r['flops_per_position']:,} |")
    (R / "REPORT.md").write_text("\n".join(L) + "\n")
    (R / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
