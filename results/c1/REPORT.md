# C1 results: board representations

NCM Chess (Neural Cognitive Models), stage C1. Pre-registration: `prereg/c1.json`. Cloud CPU only. All models ~250,000 parameters, same recipe and training steps. Differences are paired by seed against planes (E1), with 95% t intervals; * = interval excludes zero.

## 1. Representation: test score at equal budget

| Family | E1 planes | E2 piece tokens | E3 square graph | E4 relation tokens | Best (H1b) |
| --- | --- | --- | --- | --- | --- |
| T1 Geometry | 0.9459 ± 0.0005 (n=5) | 0.8719 ± 0.0016 (n=3) | 0.9363 ± 0.0175 (n=3) | 0.8759 ± 0.0032 (n=3) | E1 (not clear) |
| T2 Tactics | 0.4527 ± 0.0114 (n=5) | 0.4027 ± 0.0040 (n=3) | 0.4398 ± 0.0013 (n=3) | 0.4025 ± 0.0021 (n=3) | E1 (not clear) |
| T3 Pawn structure | 0.8399 ± 0.0092 (n=5) | 0.8997 ± 0.0140 (n=3) | 0.9687 ± 0.0067 (n=3) | 0.9187 ± 0.0064 (n=3) | E3 (clear) |
| T4 King safety | 0.5530 ± 0.0098 (n=5) | 0.5595 ± 0.0147 (n=3) | 0.6377 ± 0.0045 (n=3) | 0.6088 ± 0.0165 (n=3) | E3 (not clear) |
| T5 Endgames | 0.8899 ± 0.0037 (n=5) | 0.9164 ± 0.0017 (n=3) | 0.9443 ± 0.0046 (n=3) | 0.9432 ± 0.0052 (n=3) | E3 (not clear) |
| T6 Composite | 0.5157 ± 0.0034 (n=5) | 0.5371 ± 0.0067 (n=5) | 0.5343 ± 0.0107 (n=5) | 0.5433 ± 0.0092 (n=5) | E4 (not clear) |

Paired difference against planes (E1):

| Family | E2 - E1 | E3 - E1 | E4 - E1 |
| --- | --- | --- | --- |
| T1 | -0.0740 ± 0.0047 * | -0.0096 ± 0.0425 | -0.0700 ± 0.0088 * |
| T2 | -0.0570 ± 0.0190 * | -0.0198 ± 0.0213 | -0.0571 ± 0.0243 * |
| T3 | +0.0576 ± 0.0529 * | +0.1266 ± 0.0382 * | +0.0766 ± 0.0165 * |
| T4 | +0.0089 ± 0.0672 | +0.0871 ± 0.0270 * | +0.0582 ± 0.0551 * |
| T5 | +0.0265 ± 0.0145 * | +0.0545 ± 0.0192 * | +0.0533 ± 0.0078 * |
| T6 | +0.0215 ± 0.0121 * | +0.0186 ± 0.0116 * | +0.0276 ± 0.0143 * |

## 2. Sample efficiency (from validation curves)

Training examples seen (thousands) until validation first reaches 90% of the best final validation score of any encoding on that family; mean over seeds (– = not reached in 30 epochs). AULC = mean validation score over the 30 epochs.

| Family | E1 examples | E1 AULC | E2 examples | E2 AULC | E3 examples | E3 AULC | E4 examples | E4 AULC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 240 | 0.9062 | 720 | 0.8445 | 227 | 0.9022 | 667 | 0.8463 |
| T2 | 1112 | 0.3824 | – | 0.3908 | 893 | 0.3906 | – | 0.3929 |
| T3 | – | 0.6310 | 973 | 0.7082 | 360 | 0.8740 | 813 | 0.7339 |
| T4 | – | 0.5209 | – | 0.5126 | 627 | 0.5483 | 653 | 0.5450 |
| T5 | 184 | 0.8708 | 480 | 0.8581 | 640 | 0.8115 | 107 | 0.9113 |
| T6 | 72 | 0.4914 | 168 | 0.5159 | 232 | 0.5183 | 160 | 0.5259 |

## 3. Training stability

Seed sd of the test score, and mean absolute epoch-to-epoch change of the validation score after epoch 5. Best epoch = mean best-validation epoch of 30.

| Family | E1 sd | E1 wobble | E1 best epoch | E2 sd | E2 wobble | E2 best epoch | E3 sd | E3 wobble | E3 best epoch | E4 sd | E4 wobble | E4 best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 0.0005 | 0.0033 | 29.6 | 0.0016 | 0.0023 | 30.0 | 0.0175 | 0.0028 | 30.0 | 0.0032 | 0.0024 | 30.0 |
| T2 | 0.0114 | 0.0055 | 30.0 | 0.0040 | 0.0083 | 20.3 | 0.0013 | 0.0097 | 28.3 | 0.0021 | 0.0091 | 22.0 |
| T3 | 0.0092 | 0.0172 | 30.0 | 0.0140 | 0.0149 | 29.7 | 0.0067 | 0.0072 | 28.7 | 0.0064 | 0.0150 | 29.7 |
| T4 | 0.0098 | 0.0059 | 17.4 | 0.0147 | 0.0075 | 26.7 | 0.0045 | 0.0115 | 27.0 | 0.0165 | 0.0086 | 28.0 |
| T5 | 0.0037 | 0.0017 | 9.0 | 0.0017 | 0.0099 | 25.7 | 0.0046 | 0.0290 | 27.7 | 0.0052 | 0.0104 | 25.3 |
| T6 | 0.0034 | 0.0031 | 2.4 | 0.0067 | 0.0057 | 13.0 | 0.0107 | 0.0077 | 22.4 | 0.0092 | 0.0057 | 13.8 |

## 4. Generalisation

Gap = train-subset score minus test score (memorisation). Shift = test minus shifted-test score (shifted set: 101-160-ply uniform-random playouts; T5 has none). Shifted score in brackets.

| Family | E1 gap | E1 shift | E2 gap | E2 shift | E3 gap | E3 shift | E4 gap | E4 shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | +0.0175 | +0.0401 (0.9058) | +0.0285 | +0.1091 (0.7628) | +0.0037 | +0.0427 (0.8935) | +0.0260 | +0.1060 (0.7699) |
| T2 | +0.2294 | +0.0321 (0.4206) | +0.0591 | +0.0094 (0.3933) | +0.0670 | +0.0164 (0.4234) | +0.0664 | +0.0072 (0.3953) |
| T3 | +0.0776 | +0.0373 (0.8026) | +0.0637 | +0.0276 (0.8721) | +0.0162 | +0.0060 (0.9627) | +0.0535 | +0.0128 (0.9059) |
| T4 | +0.3431 | +0.1599 (0.3931) | +0.2218 | +0.1706 (0.3889) | +0.0787 | +0.1488 (0.4890) | +0.2023 | +0.1759 (0.4329) |
| T5 | +0.1093 | – | +0.0732 | – | +0.0205 | – | +0.0473 | – |
| T6 | +0.1231 | +0.0950 (0.4207) | +0.1015 | +0.0816 (0.4555) | +0.1471 | +0.0787 (0.4556) | +0.1108 | +0.0716 (0.4717) |

## 5. T6 combinations: does an encoding help more in combination than alone?

| Arm | Test | Shifted | n |
| --- | --- | --- | --- |
| B2: all four in one network (250K) | 0.5388 ± 0.0032 | 0.4565 | 3 |
| B2 without E1 planes (250K) | 0.5384 ± 0.0081 | 0.4585 | 3 |
| B2 without E2 piece tokens (250K) | 0.5312 ± 0.0088 | 0.4508 | 3 |
| B2 without E3 square graph (250K) | 0.5462 ± 0.0082 | 0.4638 | 3 |
| B2 without E4 relation tokens (250K) | 0.5303 ± 0.0053 | 0.4622 | 3 |
| B3: late fusion of 4 small models (4 x 62.5K) | 0.5616 ± 0.0067 | 0.4619 | 3 |
| Reference: late fusion of 4 full-size models (1M, not equal budget) | 0.5674 ± 0.0044 | 0.4748 | 5 |
| Single E1 planes (250K) | 0.5157 ± 0.0034 | 0.4207 | 5 |
| Single E2 piece tokens (250K) | 0.5371 ± 0.0067 | 0.4555 | 5 |
| Single E3 square graph (250K) | 0.5343 ± 0.0107 | 0.4556 | 5 |
| Single E4 relation tokens (250K) | 0.5433 ± 0.0092 | 0.4717 | 5 |

Contribution of each encoding inside the combination (B2 all minus B2 without it, paired by seed), next to its rank when used alone:

| Encoding | Alone (rank of 4) | Contribution in combination | Combination vs best single |
| --- | --- | --- | --- |
| E1 planes | 0.5157 (4) | +0.0004 ± 0.0278 | -0.0057 ± 0.0351 |
| E2 piece tokens | 0.5371 (2) | +0.0075 ± 0.0139 |  |
| E3 square graph | 0.5343 (3) | -0.0074 ± 0.0256 |  |
| E4 relation tokens | 0.5433 (1) | +0.0085 ± 0.0064 * |  |

Paired comparisons (seeds 1-3):

- B3 late fusion (equal parameters) minus B2 all-in-one: +0.0228 ± 0.0240
- B3 late fusion minus best single encoding (E4): +0.0171 ± 0.0113 *
- B2 all-in-one minus best single encoding (E4): -0.0057 ± 0.0351
- Budget note: B3's four members have equal total parameters, but each is trained for the full schedule, so B3 uses four times the gradient steps of B2 (each step on a quarter-size model).

## 6. Separate learning-curve analysis (exploratory, seed 1, 60 epochs)

Validation score at epochs 10, 20, 30, 45 and 60. Not part of the primary comparison.

| Family | Encoding | ep10 | ep20 | ep30 | ep45 | ep60 | best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | E1 | 0.9089 | 0.9391 | 0.9459 | 0.9486 | 0.9497 | 57 |
| T1 | E2 | 0.8420 | 0.8653 | 0.8746 | 0.8803 | 0.8813 | 58 |
| T1 | E3 | 0.8766 | 0.9089 | 0.9202 | 0.9338 | 0.9387 | 59 |
| T1 | E4 | 0.8431 | 0.8684 | 0.8792 | 0.8887 | 0.8934 | 60 |
| T3 | E1 | 0.6113 | 0.7910 | 0.8285 | 0.8799 | 0.9010 | 60 |
| T3 | E2 | 0.6647 | 0.8606 | 0.9131 | 0.9341 | 0.9461 | 60 |
| T3 | E3 | 0.9252 | 0.9657 | 0.9738 | 0.9767 | 0.9788 | 55 |
| T3 | E4 | 0.7139 | 0.8664 | 0.9163 | 0.9351 | 0.9443 | 60 |

## 7. Budget accounting

| Encoding | Parameters (T6) | Inference FLOPs per position (T6) |
| --- | --- | --- |
| E1 planes | 249,371 | 497,760 |
| E2 piece tokens | 249,995 | 1,814,172 |
| E3 square graph | 249,363 | 3,532,328 |
| E4 relation tokens | 249,999 | 1,814,038 |
| B2 all four | 249,523 | 3,434,172 |
