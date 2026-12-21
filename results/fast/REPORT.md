# Faster engine (F1): compiled search + incremental evaluator

Engineering step chosen 2026-12-21 ("Faster engine first"). Goal: make strength per second measurable, so that
architecture comparisons at equal time stop being dominated by Python overhead. No new architecture was trained.

## What was built

- `engine/board.c`: bitboard board, legal move generation (ray-based sliders, pseudo-legal + legality check),
  Zobrist keys, python-chess draw rules (insufficient material, 50 moves, repetition).
- `engine/nn.c`: loader for G/Gs nets exported by `ncm_chess/x1/fast.py`; first layer as an incremental
  accumulator per perspective (NNUE-style, updated by bitboard diff); dense layers; policy computes only the
  q/k rows the legal moves need; optional batched evaluation (MAXB 16).
- `engine/search.c`: the same batched PUCT as `ncm_chess/x1/search.py` (cpuct 1.5, batch 8, virtual loss 1,
  FPU -0.3, terminal visits count as nodes, smart pruning), same JSON decision record.
- `ncm_chess/x1/fast.py`: `export_weights` + ctypes `FastEngine`; game runner spec `("fast", arm, bin)`.
- Build: `engine/build.sh`. Export: `python3 -c "from ncm_chess.x1.fast import export_weights; export_weights('G','runs/x1/G-s1.pt','runs/fast/G-s1.bin')"`.
- Team arms (S, Hn, H) are not supported in C yet; G and Gs are.

## Correctness

| Check | Result |
|---|---|
| Perft, 6 standard positions (start d4, kiwipete d3, pos3 d5, pos4 d4, pos5 d3, pos6 d3) | all exact |
| Legal moves vs python-chess, 5,000 game positions | 0 mismatches |
| Evaluation vs numpy, G | max abs diff value 5.3e-7, prior 2.1e-6, error head 8.9e-8 (Gs similar) |
| Search vs Python, 810 positions from 12 games, 400 nodes (half with smart pruning) | 805/810 same move and same top-5 visit counts |
| Batched vs unbatched evaluation, 30 positions | identical |

## Speed (one core)

| | Python | C |
|---|---|---|
| Seconds per move at 400 nodes | 0.1149 | 0.0150 (7.7x) |

Nodes per second at 2,000 nodes on 30 openings:

| Net | incremental | incremental + batched | batched, full first layer |
|---|---|---|---|
| G | 26,574 | 26,603 | 26,084 |
| Gs | 30,969 | 30,172 | 27,382 |

Per call: network evaluation 45.8 us, move generation 0.4 us, Zobrist 0.02 us, accumulator update 0.17 us
(full refresh 2.21 us). The dense layers (480x480, 480x256, policy rows) dominate, so the incremental first layer is
worth only about 10% and batching gives nothing. Further speed must come from the network shape (narrower dense
layers, int8/int16 arithmetic), which is an architecture choice, not engineering.

## Sanity games (prereg/fast.json, openings seed 1060001, 60 pairs, fast-G vs Python G, same net)

| Stage | Budget | Elo (fast-G) | 95% CI | Pentanomial | W-D-L | Nodes/move fast vs Python |
|---|---|---|---|---|---|---|
| F1n | 200 nodes | -20 | [-61, +20] | 7/4/42/3/4 | 53-7-60 | 202 vs 203 |
| F1t | 0.15 s/move | +708 | [+554, n/a] | 0/0/2/0/58 | 118-0-2 | 6,925 vs 507 (13.7x) |

Equal nodes: no measurable difference (as expected from the parity checks). Equal time: the compiled engine won
58 of 60 pairs outright; the score is too close to 100% for a finite upper bound. In games the C engine reaches
about 46K nodes/s (smaller trees later in the game), the Python engine about 3.4K.

## What this changes

Equal time is now a real test: at 0.15 s/move a G-size net gets ~7K nodes instead of ~500, so differences in
network speed (e.g. Gs at ~31K nodes/s vs G at ~27K) will show up in games instead of being hidden by Python.
X1/X1d/X1e conclusions were all measured at equal nodes or Python-bound equal time and stand as they are.
