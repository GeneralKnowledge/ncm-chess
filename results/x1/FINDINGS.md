# X1 findings

Pre-registered decision rules (`prereg/x1.json`) applied to `REPORT.md`. All Elo figures are for the first-named arm, with 95% intervals over 200 opening pairs.

## Verdicts

| Question | Equal nodes (X1b) | Equal time (X1c) | Verdict under the prereg |
| --- | --- | --- | --- |
| Specialists beat one general net with routed stacks? (S vs Gs) | -219 [-260, -182] | -205 [-246, -169] | Not demonstrated; clearly worse |
| Hybrid beats it? (H vs Gs) | -300 [-350, -258] | -348 [-406, -302] | Not demonstrated; clearly worse |
| Messages between specialists help? (H vs Hn) | -42 [-74, -10] | -41 [-73, -9] | Not demonstrated; messages hurt |
| Cheap routed stacks help? (Gs vs G) | -36 [-68, -4] | -26 [-61, +8] | No gain |
| Asking only 2 of 5 specialists beats asking all? (Hn vs S) | -61 [-94, -28] | -92 [-127, -60] | Sparse is worse |

The plain general network (G) is the strongest design tested. No arm was retuned after the games.

## Why the specialist arms lost

- **Weaker move choice.** At equal parameters each specialist gets a narrow trunk (width 132 vs 480). Move-prediction top-1 drops from 0.29 (G) to 0.25 (S) and 0.24 (Hn, H), while value loss is almost equal (0.808 vs 0.809 to 0.822). In a 200 to 530 node search the policy prior carries most of the strength.
- **The sparse gate collapsed instead of specialising.** In Hn the king-safety specialist gets 0.2% of the weight and the endgame specialist 64 to 68% in middlegames as well as endgames. The load-balancing term (weight 0.01) did not prevent this, so the sparse arms do not test real division of labour.
- **Messages cost accuracy.** H matches Hn on move choice and is worse on value loss in both seeds.

## Practical speed

At 0.15 s per move every arm searched 517 to 546 nodes. Network inference is 50 to 95 microseconds per position out of about 280 microseconds per node; the rest is the Python search and move generation. So with this implementation equal time is almost equal nodes, and the speed side of "strength per second" could not separate the architectures. An incremental or compiled evaluator (the NNUE lesson) is needed before speed differences between architectures can show up in play.

## What worked

- The uncertainty head works for every arm. Its predicted error ranks the actual value error with a Spearman correlation of 0.43 to 0.47 on held-out positions. Search overrode the network's first choice on 31 to 34% of moves at 200 nodes and 39 to 43% at about 530 nodes. Both are the raw material for the effort controller (X1d).
- Decision records exist for all 4,000 games (about 296,000 moves) under `data/x1/records/` (not committed, regenerable from the nets).

## Limits

- One training recipe (4 epochs) for all arms. Specialists might do better with longer training or a different design, such as a shared trunk with specialist heads, or a gate with stronger balancing. That would be a new pre-registered arm, not a retune of this one.
- The pawn-structure auxiliary task barely learned in any arm (micro-F1 0.00 to 0.07). The auxiliary signal was too weak to make the pawn specialist a pawn specialist.
- No external anchor: running Ethereal as a fixed opponent was blocked in this session, so strength is relative between arms only.
- Games are short and mostly adjudicated (median about 60 plies, about 66% adjudicated by the pre-registered rule), as expected for nets this small.
