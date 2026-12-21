# X2 results: speed-shaped nets at equal time

Pre-registered in `prereg/x2.json` (685eb9c). Reference G seed 1; arms trained with the identical X1 recipe (seed 1). All games on the compiled C engine (`engine/`), 4 game workers on 4 vCPU.

## Nets

| Net | Shape | Params | Val policy top-1 | Val policy loss | Val value loss | Nodes/s (C, 1 core) |
| --- | --- | --- | --- | --- | --- | --- |
| G | 774-480-480-256, hid 64 | 1,099,183 | 0.294 | 2.739 | 0.791 | 22,791 |
| F1 | 774-768-128-128, hid 64 | 897,583 | 0.273 | 2.935 | 0.795 | 58,116 |
| F2 | 774-512-64-64, hid 32 | 526,159 | 0.240 | 3.271 | 0.804 | 122,774 |
| F3 | 774-1024-64-64, hid 32 | 955,727 | 0.246 | 3.297 | 0.801 | 80,471 |

## 0.15 s/move (primary)

| Arm vs G | Elo [95% CI] | Pairs | W-D-L | Pentanomial | Mean nodes/move arm vs G |
| --- | --- | --- | --- | --- | --- |
| F1 | -101 [-136, -68] | 200 | 132-23-245 | [74, 13, 85, 8, 20] | 20,312 vs 9,930 |
| F2 | -375 [-437, -326] | 200 | 38-7-355 | [157, 7, 34, 0, 2] | 23,759 vs 6,955 |
| F3 | -363 [-424, -315] | 200 | 40-8-352 | [155, 7, 35, 1, 2] | 19,559 vs 6,241 |

Holm-adjusted one-sided p (arm stronger than G): F1 1.000, F2 1.000, F3 1.000.

**Gate:** no arm is stronger than G at equal time (not demonstrated).

## 0.05 s/move

| Arm vs G | Elo [95% CI] | Pairs | W-D-L | Pentanomial | Mean nodes/move arm vs G |
| --- | --- | --- | --- | --- | --- |
| F1 | -14 [-61, +32] | 100 | 93-6-101 | [24, 3, 50, 3, 20] | 5,763 vs 1,944 |
| F2 | -266 [-340, -209] | 100 | 33-5-162 | [67, 3, 25, 2, 3] | 9,328 vs 1,598 |
| F3 | -323 [-406, -261] | 100 | 25-4-171 | [73, 4, 21, 0, 2] | 6,457 vs 1,679 |

## 400 nodes/move

| Arm vs G | Elo [95% CI] | Pairs | W-D-L | Pentanomial | Mean nodes/move arm vs G |
| --- | --- | --- | --- | --- | --- |
| F1 | -137 [-194, -87] | 100 | 60-5-135 | [47, 3, 38, 2, 10] | 403 vs 402 |
| F2 | -456 [-576, -382] | 100 | 12-3-185 | [85, 3, 12, 0, 0] | 403 vs 402 |
| F3 | -521 [-685, -434] | 100 | 9-1-190 | [90, 1, 9, 0, 0] | 403 vs 402 |

## Findings

1. **Gate not passed.** None of the cheaper nets beats G at equal time. At the primary 0.15 s/move F1 is -101 Elo, F2 -375,
   F3 -363, all with intervals well below zero.
2. **Per-node quality dominates at this scale.** At equal nodes the cheaper nets lose 137 to 521 Elo. Two to three and a half
   times more nodes in games buys back only about 35 to 160 Elo, far short of the gap. Policy top-1 tracks game strength
   (G .294, F1 .273, F3 .246, F2 .240): with PUCT, a weaker prior wastes the extra nodes.
3. **The game node ratio is lower than the benchmark ratio.** F2 searches 5.4x the nodes/s of G in the single-core benchmark
   but only 3.4x in games (four games on four cores share memory bandwidth, and fixed per-move costs weigh more).
4. **F1 is close at the faster control** (0.05 s: -14 [-61, +32], secondary, not a promotion result), while it loses 101 at
   0.15 s. A plausible reading is that G's better prior matters more as trees grow; it was not tested further.
5. **A wider incremental first layer did not help** (F3 vs F2: similar or worse in every stage, and slower because the
   1,024-wide accumulator is copied per node).

## What this implies

Speed has to come without giving up per-node quality. The direct route is to make G itself cheaper (int8/int16 dense
layers on the same weights, or a policy head that needs fewer rows), checked for exact or near-exact parity, rather than a
smaller net trained the same way. Smaller nets would need a better training signal (for example distillation from G) before
their speed can pay off.
