# X5 results: does search amplify net quality or compensate for weak evaluation?

Pre-registered in `prereg/x5.json` (3705acc). 7,200 games. Ratings: Bradley-Terry on the Elo scale, Ethereal-512 fixed at 0, 95% intervals from 2000 bootstrap resamples over the 30 openings.

## Ratings (anchor-relative Elo)

| Net | Val top-1 | 100 nodes | 200 nodes | 400 nodes | 800 nodes | 1600 nodes | 3200 nodes | Elo per doubling [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 0.235 | -558 | -550 | -499 | -454 | -352 | -349 | +48 [+36, +65] |
| F2 | 0.240 | -562 | -541 | -478 | -451 | -442 | -378 | +36 [+19, +56] |
| F3 | 0.246 | -550 | -611 | -506 | -488 | -414 | -393 | +40 [+27, +58] |
| F1 | 0.273 | -461 | -429 | -290 | -352 | -226 | -138 | +62 [+49, +76] |
| G | 0.294 | -414 | -281 | -231 | -158 | -115 | -53 | +68 [+54, +84] |

Anchors: Ethereal-32 -616, Ethereal-128 -373, Ethereal-512 +0, Ethereal-2048 +322.

## Primary contrast

Slope(G) minus slope(G1, weakest by validation top-1): +20 Elo per doubling [-2, +39].

**Verdict: not distinguished.**

Supporting (descriptive, 5 nets): Spearman(top-1, slope) = +0.70 [+0.10, +0.90].

## Secondary

| Net | Nodes to match G at 400 | Gain 100->400 | Gain 800->3200 |
| --- | --- | --- | --- |
| G1 | not reached | +59 | +105 |
| F2 | not reached | +84 | +73 |
| F3 | not reached | +44 | +95 |
| F1 | 1,560 | +171 | +214 |
| G | n/a (is G) | +183 | +105 |

## Findings

1. **Primary contrast not passed.** G gains about 20 Elo per doubling more than G1, the weakest net by validation top-1
   (+68 vs +48), but the 95% interval just reaches below zero ([-2, +39]). By the pre-registered rule the verdict is
   "not distinguished".
2. **The direction across all five nets is amplification.** The two strongest nets (G +68, F1 +62) gain the most per
   doubling; the three weakest gain +36 to +48. Spearman between net quality and slope is +0.70 [+0.10, +0.90]. With only 5
   nets this is descriptive, not a test. There is no sign that search lets a weak net catch up: F2, F3 and G1 never reach
   G-at-400 within 3,200 nodes (8x), and F1 needs about 1,560 nodes (about 4x).
3. **The clearest gap is between small and full-size nets, not between training lengths.** G1 (G's shape, 1 epoch) scales
   better than F2/F3 despite similar top-1, which points to the value head or representation size mattering for how well
   search uses a net, beyond policy top-1. This was not pre-registered and needs its own test.
4. **Search is worth far less against independent anchors than in self-play.** About 40-70 Elo per doubling here, against
   roughly 270-300 per doubling in X3's G-vs-G games. Self-play between near-identical nets keeps overstating search gains.

## Caveats

Anchor-relative ratings (node-limited Ethereal), not real-world Elo. One training seed per net. 30 openings per cell, so
intervals are wide; a confirmation would need more openings and more nets per quality level.
