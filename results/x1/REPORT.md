# X1 results: general vs specialists vs hybrid

NCM Chess v2, experiment X1 (pre-registered in `prereg/x1.json`, commit aeb9d88). Cloud CPU only. All arms ~1.1M parameters, same data (2.27M positions from 345K Lichess games, both players 2000+), same targets and schedule, same search.

## X1a static screen (test split, 47,948 positions; screening only)

| Arm | Seed | Move top-1 | Value loss | Uncertainty rank corr. | Tactics aux | King aux | Pawns aux | Endgame aux | Positional aux | us/pos (batch 8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G general | 1 | 0.2901 | 0.8076 | 0.460 | 0.502 | 0.442 | 0.070 | 0.182 | 0.390 | 49 |
| Gs general + routed stacks | 1 | 0.2875 | 0.8090 | 0.457 | 0.510 | 0.435 | 0.071 | 0.181 | 0.386 | 94 |
| S specialists, dense gate | 1 | 0.2566 | 0.8094 | 0.466 | 0.416 | 0.580 | 0.007 | 0.176 | 0.490 | 95 |
| Hn specialists, top-2 gate | 1 | 0.2451 | 0.8158 | 0.443 | 0.413 | 0.800 | 0.005 | 0.178 | 0.643 | 67 |
| H top-2 + messages | 1 | 0.2432 | 0.8221 | 0.429 | 0.419 | 0.797 | 0.000 | 0.176 | 0.428 | 59 |
| G general | 2 | 0.2875 | 0.8096 | 0.459 | 0.500 | 0.431 | 0.063 | 0.180 | 0.387 | 52 |
| Gs general + routed stacks | 2 | 0.2851 | 0.8102 | 0.457 | 0.502 | 0.438 | 0.063 | 0.181 | 0.380 | 54 |
| S specialists, dense gate | 2 | 0.2546 | 0.8083 | 0.464 | 0.416 | 0.567 | 0.001 | 0.174 | 0.495 | 62 |
| Hn specialists, top-2 gate | 2 | 0.2403 | 0.8120 | 0.455 | 0.446 | 0.821 | 0.003 | 0.175 | 0.654 | 54 |
| H top-2 + messages | 2 | 0.2422 | 0.8165 | 0.447 | 0.422 | 0.808 | 0.002 | 0.177 | 0.601 | 79 |

Gate use (seed 1, share of weight per specialist: tactics, king, pawns, endgame, positional):

- S specialists, dense gate: all [0.20239999890327454, 0.1437000036239624, 0.12780000269412994, 0.387800008058548, 0.13830000162124634], endgames [0.21070000529289246, 0.1509999930858612, 0.15360000729560852, 0.33169999718666077, 0.15299999713897705], middlegames [0.1995999962091446, 0.14219999313354492, 0.12250000238418579, 0.4000999927520752, 0.1356000006198883]
- Hn specialists, top-2 gate: all [0.25360000133514404, 0.002099999925121665, 0.061900001019239426, 0.667900025844574, 0.014399999752640724], endgames [0.34700000286102295, 0.0017000000225380063, 0.005499999970197678, 0.6359000205993652, 0.009800000116229057], middlegames [0.22939999401569366, 0.002300000051036477, 0.07750000059604645, 0.6766999959945679, 0.014100000262260437]
- H top-2 + messages: all [0.10350000113248825, 0.005400000140070915, 0.17749999463558197, 0.574999988079071, 0.13860000669956207], endgames [0.2831000089645386, 0.0015999999595806003, 0.0357000008225441, 0.4966000020503998, 0.18299999833106995], middlegames [0.05739999935030937, 0.006300000008195639, 0.20340000092983246, 0.5903000235557556, 0.14259999990463257]

## X1b: games at equal nodes (200 per move)

| Pairing | Question | First arm's Elo [95% CI] | Pairs | W-D-L (first arm) | Pentanomial 0..2 | Adjudicated |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | specialisation (S vs Gs) | -219 [-260, -182] | 200 | 77-23-300 | [111, 17, 62, 4, 6] | 264 |
| P2 | hybrid (H vs Gs) | -300 [-350, -258] | 200 | 53-15-332 | [138, 10, 47, 3, 2] | 280 |
| P3 | communication (H vs Hn) | -42 [-74, -10] | 200 | 155-42-203 | [48, 25, 82, 17, 28] | 253 |
| P4 | cheap routing (Gs vs G) | -36 [-68, -4] | 200 | 170-19-211 | [52, 9, 98, 10, 31] | 265 |
| P5 | sparse vs dense (Hn vs S) | -61 [-94, -28] | 200 | 156-19-225 | [60, 12, 93, 7, 28] | 288 |

Holm-adjusted one-sided p (first arm better): P1 1.0000, P2 1.0000.

## X1c: games at equal time (0.15 s per move)

| Pairing | Question | First arm's Elo [95% CI] | Pairs | W-D-L (first arm) | Pentanomial 0..2 | Adjudicated |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | specialisation (S vs Gs) | -205 [-246, -169] | 200 | 85-18-297 | [108, 16, 65, 2, 9] | 261 |
| P2 | hybrid (H vs Gs) | -348 [-406, -302] | 200 | 40-15-345 | [150, 12, 33, 3, 2] | 275 |
| P3 | communication (H vs Hn) | -41 [-73, -9] | 200 | 166-21-213 | [51, 14, 97, 7, 31] | 245 |
| P4 | cheap routing (Gs vs G) | -26 [-61, +8] | 200 | 175-20-205 | [57, 6, 85, 14, 38] | 256 |
| P5 | sparse vs dense (Hn vs S) | -92 [-127, -60] | 200 | 139-18-243 | [71, 12, 89, 6, 22] | 283 |

Holm-adjusted one-sided p (first arm better): P1 1.0000, P2 1.0000.

## Decision records (all engine moves)

| Stage | Arm | Moves | Mean nodes | Mean seconds | Search overrode policy | Mean root uncertainty |
| --- | --- | --- | --- | --- | --- | --- |
| X1b | G | 14331 | 202 | 0.060 | 31.6% | 0.145 |
| X1b | Gs | 41984 | 202 | 0.098 | 31.0% | 0.141 |
| X1b | H | 31073 | 203 | 0.078 | 32.7% | 0.152 |
| X1b | Hn | 31113 | 202 | 0.058 | 34.4% | 0.142 |
| X1b | S | 27791 | 202 | 0.098 | 32.1% | 0.145 |
| X1c | G | 13439 | 534 | 0.152 | 41.1% | 0.154 |
| X1c | Gs | 39260 | 524 | 0.152 | 39.0% | 0.143 |
| X1c | H | 27817 | 536 | 0.152 | 41.4% | 0.157 |
| X1c | Hn | 28444 | 546 | 0.152 | 43.1% | 0.148 |
| X1c | S | 26546 | 517 | 0.152 | 41.0% | 0.147 |

