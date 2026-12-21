# X3 results: int8 G at equal time

Pre-registered in `prereg/x3.json` (bcbb8c7). Code 3db396f. Same G seed 1 weights; the int8 arm quantises the dense layers
after training (per-row int8 weights, per-vector uint8 activations, int32 accumulation with AVX-512 VNNI). First layer
(incremental accumulator) and final value layer stay float. No retraining, no calibration data, no tuning.

## Parity and speed (before games)

| Check | Result |
| --- | --- |
| Positions | 2,000 (book + 0-40 random plies) |
| Value difference | mean 0.0023, max 0.0178 (value scale -1..1) |
| Prior total-variation distance | mean 0.0135 |
| Top-prior move agreement | 97.2% (abort threshold 95%) |
| Same move after 400-node search | 95.0% of 300 |
| Nodes/s, one core, 2,000-node searches | float 23,622 vs int8 90,640 (3.8x) |

## Games: G-q8 vs G (C engine, 4 workers on 4 vCPU)

| Budget | Elo of G-q8 [95% CI] | Pairs | W-D-L | Pentanomial | Median nodes/move q8 vs float |
| --- | --- | --- | --- | --- | --- |
| 0.15 s/move (primary) | +470 [+420, +538] | 200 | 360-30-10 | [0, 0, 12, 26, 162] | 13,592 vs 3,874 |
| 0.05 s/move | +503 [+423, +641] | 100 | 186-7-7 | [0, 0, 8, 5, 87] | 4,560 vs 1,196 |
| 400 nodes/move | +5 [-34, +44] | 100 | 96-11-93 | [15, 3, 61, 6, 15] | 401 vs 401 |

**Gate (primary, one test): passed.** The interval lies well above 0.

At equal nodes the int8 version shows no measurable loss (+5), but the interval reaches -34, so the pre-registered
"no measurable loss within 20 Elo" wording cannot be claimed; 100 pairs are too few for that.

## Exploratory, not pre-registered: what extra search is worth for G

| Pairing (openings seed 1080004) | Elo [95% CI] | Pairs | W-D-L |
| --- | --- | --- | --- |
| G 800 nodes vs G 400 | +266 [+209, +340] | 100 | 161-7-32 |
| G 1600 nodes vs G 400 | +590 [+493, +802] | 100 | 192-3-5 |

Each doubling of nodes is worth roughly 270-300 Elo for G against itself at this scale, so a 3.5x node advantage at
equal quality is enough to explain +470.

## Findings

1. **Int8 G is the first passed strength-per-second gate in NCM Chess.** Same weights, 3.8x faster evaluation, about the
   same move choices, and a large equal-time win over float G at both time controls.
2. **The size of the margin is self-play inflated.** Both sides are the same net, so the games measure extra search
   between near-identical players, which overstates Elo against other opponents. There is still no external anchor
   (running an independent engine was blocked earlier). Read +470 as "clearly stronger", not as a rating gain.
3. **Consistent with X2, with a twist.** Extra nodes are worth a lot when per-node quality is kept (here), and little when
   it is not (X2: F1 had 2x nodes but lost 101). Weaker nets seem to gain much less from the same extra search, which X2
   measured but did not explain.
4. **Practical consequence.** G-q8 should be the engine for any future equal-time work; float G on the C engine is now the
   wrong baseline for time-limited comparisons.
