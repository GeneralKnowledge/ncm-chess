## Findings

**Verdict under the prereg: controller not demonstrated.** The uncertainty controller (U) ties fixed allocation (-17 [-48, +15]). It loses clearly to the Lc0-style stopper (-106 [-140, -74]) and beats only the fast/slow split (+64 [+32, +98]). The rule needed U to beat all three. All four policies spent within 1.4% of the same average budget, so the comparison is valid.

- **The best effort policy uses search statistics, not the net's self-assessment.** The stopper (K) ends a search once the leading move can no longer be overtaken and spends the saved nodes up to its cap elsewhere. It beats fixed allocation by +63 [+36, +91].
- **Random effort allocation hurts.** Fast/slow loses 93 [60, 129] Elo to fixed. Spending 200 nodes on three quarters of moves costs more than 1,000 nodes on the rest gains.
- **The uncertainty head predicts the wrong thing for this job.** It is trained to predict how wrong the value is, not whether more search would change the move. Under fixed 400 nodes, search overrode the net's first choice most often in the middle uncertainty quintile (58%), and least often in the lowest (31%) and highest (36%). The most uncertain positions are often lost or chaotic ones, where extra search rarely changes the choice. A controller has to target decision sensitivity, which the stopper measures directly.
- Next signal to test: a head trained on the decision records to predict "search will override the policy". It has about 340,000 labelled moves from X1b to X1d, and it could be combined with the stopper rather than replace it.
