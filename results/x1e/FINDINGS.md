## Findings

**Verdict under the prereg: not demonstrated.** Against the plain stopper, the learned decision-change head scored +15 [-18, +48] Elo. Against the entropy rule it scored +18 [-13, +50]. Holm-adjusted p is 0.26 for both. No retuning.

- **The head learns the right target, but only a little better than free statistics.** On held-out positions it predicts "search will change the net's first choice" with AUC 0.78. The net's own top prior gets 0.76 and the prior gap 0.76, so the head adds 0.02 AUC over a number the search already has. The X1d uncertainty head gets 0.55 on this target, which explains X1d's null.
- **In play the head is at least as good as the stopper on fewer nodes.** KD used 5.8% fewer nodes than K (within the 10% validity band) and scored +15, but that is not significant.
- **At this scale, effort allocation is worth tens of Elo, not hundreds.** The stopper's +63 over fixed allocation (X1d) is the only effort gain that has passed a gate so far.
