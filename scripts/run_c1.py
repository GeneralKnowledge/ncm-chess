"""Run the C1 plan (prereg/c1.json). Resumable: finished jobs in results/c1/runs.jsonl are skipped.
T6 runs also store test/shifted probabilities in results/c1/probs/ for the late-fusion analysis."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncm_chess.c1 import features, train  # noqa: E402

OUT = ROOT / "results" / "c1"
ALL = ["E1", "E2", "E3", "E4"]


def jobs():
    J = []
    # 1. T6 first: main grid, combinations, equal-budget late fusion members
    for enc in ALL:
        for s in [1, 2, 3, 4, 5]:
            J.append(("main", "T6", [enc], s, False, None))
    for s in [1, 2, 3]:
        J.append(("b2_all", "T6", ALL, s, True, None))
        for drop in ALL:
            J.append((f"b2_minus_{drop}", "T6", [e for e in ALL if e != drop], s, True, None))
        for enc in ALL:
            J.append(("b3_member", "T6", [enc], s, True, None))
    # 2. other families
    for fam in ["T1", "T2", "T3", "T4", "T5"]:
        for enc in ALL:
            for s in ([1, 2, 3, 4, 5] if enc == "E1" else [1, 2, 3]):
                J.append(("main", fam, [enc], s, False, None))
    # 3. separate learning curves
    for fam in ["T1", "T3"]:
        for enc in ALL:
            J.append(("long", fam, [enc], 1, False, 60))
    return J


def key(j):
    kind, fam, encs, s, small, ep = j
    return f"{kind}|{fam}|{'+'.join(encs)}|{s}|{int(small)}|{ep or 30}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probs").mkdir(exist_ok=True)
    path = OUT / "runs.jsonl"
    done = {json.loads(l)["key"] for l in path.read_text().splitlines()} if path.exists() else set()
    feats = {}
    for j in jobs():
        k = key(j)
        if k in done:
            continue
        kind, fam, encs, s, small, ep = j
        if fam not in feats:
            feats.clear()
            feats[fam] = features(fam, ROOT / "data")
        target = 62_500 if kind == "b3_member" else 250_000
        res, kept = train(feats[fam], fam, encs, s, target=target, small=small, epochs=ep, keep_probs=True)
        res["kind"], res["key"] = kind, k
        if fam == "T6":
            np.savez_compressed(OUT / "probs" / (k.replace("|", "_") + ".npz"),
                                **{f"{sp}/{h}": v for sp, d in kept.items() for h, v in d.items()})
        with path.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print(k, "test %.4f" % res["test"]["primary"],
              "shift %.4f" % res["shifted"]["primary"] if "shifted" in res else "", res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
