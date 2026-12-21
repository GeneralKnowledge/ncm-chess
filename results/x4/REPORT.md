# X4 results: does G-q8's equal-time gain transfer to an independent opponent?

Pre-registered in `prereg/x4.json` (frozen c01cdbc). Opponent Ethereal 14.00 (commit 96cde8d, sha256 8027a04a..., bench 4,774,088; Threads 1, Hash 16, MoveOverhead 10 ms), run as a separate UCI process. G-q8 frozen (X3).

## Calibration (seed 1090000, 20 pairs per setting, not used in results)

| Setting | Our engine | Our score | W-D-L |
| --- | --- | --- | --- |
| equal time 0.02 s | G-q8 | 0.0% | 0-0-40 |
| equal time 0.05 s | G-q8 | 0.0% | 0-0-40 |
| equal time 0.15 s | G-q8 | 1.2% | 0-1-39 |
| Ethereal 256 nodes vs our 0.15 s | G | 46.2% | 17-3-20 |
| Ethereal 512 nodes vs our 0.15 s | G | 27.5% | 10-2-28 |
| Ethereal 1024 nodes vs our 0.15 s | G | 5.0% | 2-0-38 |
| Ethereal 2048 nodes vs our 0.15 s | G | 0.0% | 0-0-40 |
| Ethereal 4096 nodes vs our 0.15 s | G | 3.8% | 1-1-38 |
| Ethereal 8192 nodes vs our 0.15 s | G | 0.0% | 0-0-40 |
| Ethereal 16384 nodes vs our 0.15 s | G | 0.0% | 0-0-40 |
| Ethereal 32768 nodes vs our 0.15 s | G | 0.0% | 0-0-40 |

No equal-time setting was usable (Ethereal scored above the 90% limit at all three: G-q8 took 0.5 of 120 points), so Ethereal became a fixed-strength anchor at **512 nodes per move** (float G closest to 35%). Every result below is against that anchor, not an equal-time head-to-head with Ethereal.

## 0.15 s/move (primary)

| Engine | Score vs Ethereal-512 | Elo vs anchor [95% CI] | Pairs | W-D-L | Pentanomial | Median nodes/move ours |
| --- | --- | --- | --- | --- | --- | --- |
| G-q8 | 32.0% | -131 [-165, -99] | 200 | 114-28-258 | [79, 15, 87, 9, 10] | 13,125 |
| G | 21.5% | -225 [-266, -189] | 200 | 74-24-302 | [114, 13, 63, 7, 3] | 3,550 |

Paired difference G-q8 minus G over 200 shared openings: score +0.105 [+0.046, +0.161], Elo +94 [+41, +146] (bootstrap over openings, 10,000 resamples).

## 0.05 s/move

| Engine | Score vs Ethereal-512 | Elo vs anchor [95% CI] | Pairs | W-D-L | Pentanomial | Median nodes/move ours |
| --- | --- | --- | --- | --- | --- | --- |
| G-q8 | 20.8% | -233 [-278, -194] | 200 | 76-14-310 | [122, 10, 56, 4, 8] | 4,443 |
| G | 13.4% | -325 [-379, -280] | 200 | 45-17-338 | [143, 15, 37, 2, 3] | 1,145 |

Paired difference G-q8 minus G over 200 shared openings: score +0.074 [+0.022, +0.126], Elo +92 [+28, +159] (bootstrap over openings, 10,000 resamples).

## 400 nodes/move (equal-node control)

| Engine | Score vs Ethereal-512 | Elo vs anchor [95% CI] | Pairs | W-D-L | Pentanomial | Median nodes/move ours |
| --- | --- | --- | --- | --- | --- | --- |
| G-q8 | 7.0% | -449 [-561, -378] | 100 | 11-6-183 | [83, 6, 11, 0, 0] | 401 |
| G | 5.8% | -486 [-621, -407] | 100 | 8-7-185 | [86, 6, 7, 1, 0] | 401 |

Paired difference G-q8 minus G over 100 shared openings: score +0.013 [-0.033, +0.057], Elo +36 [-98, +180] (bootstrap over openings, 10,000 resamples).

**Gate (T15): passed.** The equal-time gain transfers to an independent opponent.

## Findings

1. **The equal-time gain transfers, but it is much smaller than in self-play.** Against the same independent anchor, G-q8 is about +94 Elo [+41, +146] stronger than float G at 0.15 s and +92 [+28, +159] at 0.05 s, against +470 and +503 in X3's G-q8 vs G games. Self-play between near-identical nets overstated the gain about fivefold.
2. **The gain comes from speed, not from quantisation changing play.** At equal nodes the difference is +36 [-98, +180], indistinguishable from zero (100 pairs, wide interval).
3. **These are anchor results, not a head-to-head with Ethereal.** At equal time Ethereal (about 26x the nodes/s, classical evaluation) wins almost every game; both of our engines are well below it. The anchor is Ethereal limited to 512 nodes per move. The Elo numbers measure distance to that anchor and are not ratings.
4. **Time scaling against the anchor:** tripling time (0.05 to 0.15 s) is worth about +100 Elo for each engine, and G-q8 at 0.05 s (-233) is about as strong as float G at 0.15 s (-225): a 3x speed-up buys about what 3x time buys.
