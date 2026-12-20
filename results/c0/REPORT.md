# C0 results

NCM Chess (Neural Cognitive Models), stage C0. Pre-registration: `prereg/c0.json`. Cloud CPU only.

## Gate 1: labels

**PASS.** Stored labels against an independent recomputation, first 10,000 test positions per family.

| Family | Checked | Mismatches | Checker |
| --- | --- | --- | --- |
| T1 | 10,000 | 0 | independent recomputation |
| T2 | 10,000 | 0 | independent recomputation |
| T3 | 10,000 | 0 | independent recomputation |
| T4 | 10,000 | 0 | independent recomputation |
| T5 | 10,000 | 0 | Syzygy WDL (measurement only) |
| T6 | 10,000 | 0 | independent recomputation |

T5 exhaustive: every legal KQK, KRK and KPK position in both colours, 2,197,832 positions, 0 mismatches against Syzygy WDL.

## Datasets

40,000 train / 5,000 val / 10,000 test per family, disjoint by position.

- T2 is balanced by rejection sampling; natural rates over 1,354,212 random positions: class 0: 99.0%, class 1: 1.0%.
- T6 is balanced by rejection sampling; natural rates over 637,346 random positions: class 0: 2.9%, class 1: 13.1%, class 2: 84.0%.

## Gate 2: baselines and noise floor

Primary metric = mean over heads of micro-F1 (multilabel) or balanced accuracy (class), test split. B1 = MLP on planes, 5 seeds.

| Family | B0 | B1 mean | B1 sd | 95% CI half-width | B1 params | B1 FLOPs/position |
| --- | --- | --- | --- | --- | --- | --- |
| T1 Geometry | 0.4886 | 0.9460 | 0.0005 | 0.0007 | 248,536 | 496,016 |
| T2 Tactics | 0.2500 | 0.4542 | 0.0210 | 0.0261 | 249,002 | 496,944 |
| T3 Pawn structure | 0.0000 | 0.8365 | 0.0054 | 0.0067 | 248,750 | 496,272 |
| T4 King safety | 0.1870 | 0.5557 | 0.0085 | 0.0106 | 249,212 | 497,424 |
| T5 Endgames | 0.3333 | 0.8904 | 0.0052 | 0.0064 | 249,371 | 497,760 |
| T6 Composite | 0.3333 | 0.5143 | 0.0031 | 0.0039 | 249,371 | 497,760 |

### Per head

| Family | Head | B0 | B1 mean | B1 sd |
| --- | --- | --- | --- | --- |
| T1 | attacked | 0.4886 | 0.9460 | 0.0005 |
| T2 | hanging | 0.0000 | 0.1739 | 0.0416 |
| T2 | mate_in_1 | 0.5000 | 0.7344 | 0.0043 |
| T3 | passed | 0.0000 | 0.8045 | 0.0044 |
| T3 | isolated | 0.0000 | 0.8905 | 0.0050 |
| T3 | doubled | 0.0000 | 0.8144 | 0.0099 |
| T4 | zone_attackers | 0.2000 | 0.5041 | 0.0063 |
| T4 | escapes | 0.1111 | 0.3961 | 0.0088 |
| T4 | open_files | 0.2500 | 0.7668 | 0.0133 |
| T5 | wdl | 0.3333 | 0.8904 | 0.0052 |
| T6 | material | 0.3333 | 0.5143 | 0.0031 |

## Notes

- Best validation epoch per seed (of 30): T1 [28, 30, 30, 30, 27]; T2 [30, 30, 30, 30, 30]; T3 [30, 30, 30, 30, 30]; T4 [17, 26, 19, 17, 12]; T5 [8, 7, 10, 8, 10]; T6 [3, 3, 2, 2, 2]. B1 is still improving at epoch 30 on T1 to T3 and overfits early on T5 and T6. The recipe is the pre-registered one and is not tuned after the fact; later stages compare arms at equal training steps, so this noise floor applies to this recipe only.
- T6 sits well below B1's ceiling (about 0.51 against chance 0.33), which leaves room for the synergy tests it exists for. T2's hanging-piece head is the noisiest (sd about 0.04), so T2 comparisons need larger differences or more seeds.
- B0 scores 0 on multilabel heads where every square's majority label is 0 (micro-F1 with no positive predictions).
