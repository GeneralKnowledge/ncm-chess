# X1d results: search-aware effort controller on G

Pre-registered in `prereg/x1d.json` (932dc28). Net: X1 arm G seed 1. Average budget 400 nodes per move. Calibration (frozen before games): stopper cap 501, uncertainty scale 2568 (nodes = clamp(scale x u, 100, 1600)), fast/slow 1000/200 on 25% of moves.

## Games

| Pairing | Question | First policy's Elo [95% CI] | Pairs | W-D-L | Pentanomial |
| --- | --- | --- | --- | --- | --- |
| Q1 | U vs F (fixed) | -17 [-48, +15] | 200 | 176-29-195 | [43, 15, 94, 14, 34] |
| Q2 | U vs K (Lc0-style stopper) | -106 [-140, -74] | 200 | 123-36-241 | [69, 24, 80, 10, 17] |
| Q3 | U vs FS (fast/slow) | +64 [+32, +98] | 200 | 222-29-149 | [26, 12, 87, 13, 62] |
| Q4 | K vs F | +63 [+36, +91] | 200 | 223-26-151 | [15, 8, 115, 14, 48] |
| Q5 | FS vs F | -93 [-129, -60] | 200 | 134-27-239 | [71, 18, 79, 9, 23] |

Holm-adjusted one-sided p (U better): Q1 1.0000, Q2 1.0000, Q3 0.0002.

## Budget actually spent in games (validity: within 10% of F)

| Policy | Moves | Mean nodes | Mean seconds | vs F | Search overrode policy |
| --- | --- | --- | --- | --- | --- |
| F | 42144 | 402 | 0.122 | +0.0% | 43.4% |
| K | 28578 | 400 | 0.120 | -0.6% | 46.5% |
| FS | 29725 | 402 | 0.123 | -0.2% | 40.1% |
| U | 44955 | 397 | 0.121 | -1.4% | 43.2% |

## Does uncertainty mark the moves where search matters? (F games, fixed 400 nodes)

Share of moves where 400-node search chose a different move from the net's first choice, by quintile of the net's predicted uncertainty:

| Uncertainty quintile | 1 (lowest) | 2 | 3 | 4 | 5 (highest) |
| --- | --- | --- | --- | --- | --- |
| Search overrode policy | 30.8% | 48.3% | 57.9% | 44.2% | 35.8% |

## Findings

**Verdict under the prereg: controller not demonstrated.** The uncertainty controller (U) ties fixed allocation (-17 [-48, +15]). It loses clearly to the Lc0-style stopper (-106 [-140, -74]) and beats only the fast/slow split (+64 [+32, +98]). The rule needed U to beat all three. All four policies spent within 1.4% of the same average budget, so the comparison is valid.

- **The best effort policy uses search statistics, not the net's self-assessment.** The stopper (K) ends a search once the leading move can no longer be overtaken and spends the saved nodes up to its cap elsewhere. It beats fixed allocation by +63 [+36, +91].
- **Random effort allocation hurts.** Fast/slow loses 93 [60, 129] Elo to fixed. Spending 200 nodes on three quarters of moves costs more than 1,000 nodes on the rest gains.
- **The uncertainty head predicts the wrong thing for this job.** It is trained to predict how wrong the value is, not whether more search would change the move. Under fixed 400 nodes, search overrode the net's first choice most often in the middle uncertainty quintile (58%), and least often in the lowest (31%) and highest (36%). The most uncertain positions are often lost or chaotic ones, where extra search rarely changes the choice. A controller has to target decision sensitivity, which the stopper measures directly.
- Next signal to test: a head trained on the decision records to predict "search will override the policy". It has about 340,000 labelled moves from X1b to X1d, and it could be combined with the stopper rather than replace it.

