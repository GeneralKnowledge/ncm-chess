# X1e results: decision-change head + stopper

Pre-registered in `prereg/x1e.json` (29502aa). Net: X1 arm G seed 1, average 400 nodes per move. KD cap = clamp(1126 x p_change, 100, 1600); KP cap = clamp(243 x policy entropy, 100, 1600); K = X1d stopper (cap 501). All use smart pruning.

## Head D (validation, split by game)

60000 labelled train-split positions, search changed the net's first choice on 41.4%. Validation AUC (n=10067): head D 0.782; entropy 0.734 (+), prior_gap 0.756 (-), top_prior 0.764 (-), uncertainty 0.554 (-), abs_value 0.554 (+).

## Games

| Pairing | Question | First policy's Elo [95% CI] | Pairs | W-D-L | Pentanomial |
| --- | --- | --- | --- | --- | --- |
| R1 | KD vs K (learned head + stopper vs stopper) | +15 [-18, +48] | 200 | 195-27-178 | [39, 12, 88, 15, 46] |
| R2 | KD vs KP (learned head vs entropy) | +18 [-13, +50] | 200 | 203-15-182 | [36, 7, 103, 8, 46] |
| R3 | KP vs K | -20 [-50, +9] | 200 | 177-23-200 | [38, 16, 108, 7, 31] |

Holm-adjusted one-sided p (KD better): R1 0.2565, R2 0.2565.

## Budget actually spent in games (validity: within 10% of K)

| Policy | Moves | Mean nodes | Mean seconds | vs K | Search overrode policy |
| --- | --- | --- | --- | --- | --- |
| K | 28600 | 402 | 0.119 | +0.0% | 45.7% |
| KD | 29099 | 378 | 0.111 | -5.8% | 44.1% |
| KP | 28183 | 403 | 0.119 | +0.3% | 46.0% |

## Findings

**Verdict under the prereg: not demonstrated.** Against the plain stopper, the learned decision-change head scored +15 [-18, +48] Elo. Against the entropy rule it scored +18 [-13, +50]. Holm-adjusted p is 0.26 for both. No retuning.

- **The head learns the right target, but only a little better than free statistics.** On held-out positions it predicts "search will change the net's first choice" with AUC 0.78. The net's own top prior gets 0.76 and the prior gap 0.76, so the head adds 0.02 AUC over a number the search already has. The X1d uncertainty head gets 0.55 on this target, which explains X1d's null.
- **In play the head is at least as good as the stopper on fewer nodes.** KD used 5.8% fewer nodes than K (within the 10% validity band) and scored +15, but that is not significant.
- **At this scale, effort allocation is worth tens of Elo, not hundreds.** The stopper's +63 over fixed allocation (X1d) is the only effort gain that has passed a gate so far.

