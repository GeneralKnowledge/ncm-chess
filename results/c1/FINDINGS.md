# C1 findings: what the evidence says

Numbers come from `REPORT.md` (same folder). Main grid: 5 seeds for E1 everywhere and for all encodings on T6, 3 seeds otherwise. Combinations: seeds 1-3. Nothing was tuned per representation; every arm used the pre-registered recipe (`prereg/c1.json`).

## Representation improvements (equal parameters, equal steps)

- No single winner (H1b). Planes win on T1 geometry and T2 tactics; the square graph (E3) wins clearly on T3 pawn structure (+0.127 over planes) and on T4 king safety (+0.087); E3 and E4 tie on T5 endgames (+0.05); on T6 all three newer encodings beat planes by +0.019 to +0.028, with no clear winner among them.
- Token encodings (E2, E4) are worse than planes on attack geometry (T1 -0.07) and tactics (T2 -0.06). The 60-epoch curves show this is a real limit, not slow training: E2/E4 plateau at 0.88-0.89 on T1, while planes reach 0.95.
- E3's T3 lead is partly speed and partly representation. At 30 epochs it leads planes by 0.13; at 60 epochs planes rise to 0.90 and E3 to 0.98, so a 0.08 gap remains. On T1, E3 nearly catches planes by epoch 60 (0.939 vs 0.950), so its small T1 deficit is mostly slower training.

## Training-stability improvements

- Planes overfit T6 almost at once (best validation epoch 2.4 of 30) and T5 early (epoch 9). The structured encodings keep improving for 13-22 epochs on T6. Part of their T6 lead is therefore "trains longer before overfitting" rather than "sees more".
- Seed spread is small for every encoding (sd 0.001-0.018). E3 is the least consistent on T1 (sd 0.018) and T6 (0.011); planes are the most consistent overall. No encoding is unstable enough to change a ranking.
- Sample efficiency: E3 reaches 90% of the best score fastest on T1-T4. Planes are fastest on T6 but then plateau lowest.

## Actual generalisation improvements

- Memorisation gap (train minus test): E3 has the smallest gap on T1-T5 (for example T4 0.08 vs planes 0.34). On T6, E3 has the largest gap (0.15).
- Shifted positions (101-160 plies, quiet random play):
  - T1: token encodings lose about 0.11, planes and E3 about 0.04.
  - T3: E3 holds up best (0.963 shifted).
  - T4: every encoding loses 0.15-0.18, so no encoding generalises king safety.
  - T6: E4 keeps the most (0.472 shifted, drop 0.072 vs planes 0.095).
- The structured encodings give a real generalisation improvement on T3 and T6. On T4 the improvement is in-distribution only.

## The question asked: does a modest representation help T6 in combination?

**No evidence that it does.**
- Planes are the weakest alone on T6 (rank 4). Inside the all-in-one network, removing planes changes nothing (+0.0004 ± 0.028).
- The square graph is rank 3 alone, and removing it slightly *raises* the combined score (-0.007, not significant). The best all-in-one variant is the one without E3 (0.546).
- Only E4 makes a significant contribution inside the combination (+0.0085), and E4 is already the best encoding alone.
- One equal-budget network holding all four encodings (B2, 0.539) is no better than E4 alone (0.543).
- Late fusion of four quarter-size models (B3, 0.562) beats the best single encoding by +0.017 ± 0.011 (significant). Two limits apply to that result:
  - B3 gets four times the gradient steps, so this run cannot tell diversity apart from extra training.
  - The gain does not carry over to shifted positions (0.462 vs E4 alone 0.472).
- B3 vs B2 is +0.023 ± 0.024 (not significant).

## Caveats

- Only 3 seeds for the combination arms and for E2-E4 on T1-T5, so intervals are wide. Several small effects are "not shown" rather than "absent".
- T6 scores are low for everyone (0.51-0.57; chance 0.33). The composite task may be limited by training data or by the recipe more than by representation.
- FLOPs are not equal: E3 costs about 7x planes per position (3.5M vs 0.5M).
