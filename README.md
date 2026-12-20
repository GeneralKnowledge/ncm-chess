# NCM Chess: Neural Cognitive Models

**NCM here means Neural Cognitive Model.** It is unrelated to Next-Concept
Modeling (MNCM, NCM-LM), which uses the same three letters elsewhere.

NCM Chess is an independent research programme asking one question: can a
chess-playing intelligence emerge from several interacting Neural Cognitive
Models, each developing its own representation of the same world? Its central
objective is a concept that no module was trained to recognise but the
collective comes to represent and use.

The specification (hypotheses H1 to H6, baselines B0 to B6, stages C0 to C6,
stop gates) lives in the Claude Doc "NCM Chess research specification"; scope
was frozen on 2026-12-20.

## Rules this repository keeps

- **Independent of D1.** No code, nets, data or labels from the chess engine
  projects (chess-evolution-lab, the engine league), and none go back.
- **Exact rules only as training signal.** Labels come from python-chess and
  our own solvers. Stockfish and tablebases are measuring instruments only.
- **Equal budgets.** Every NCM system is compared with an equal-size single
  network (B1): parameters, data, training steps, inference FLOPs, and an
  end-to-end communication budget.
- **Pre-registered.** Each stage writes `prereg/<stage>.json` before its runs.
- **Small and CPU-only** for C0 to C5.

## Layout

| Path | What |
| --- | --- |
| `ncm_chess/positions.py` | Seeded random-playout position sampler |
| `ncm_chess/tasks/` | Task families T1 to T6: heads, exact labeller, independent checker, sampler |
| `ncm_chess/naive.py` | Deliberately naive ray-traced geometry used only by the checkers |
| `ncm_chess/tasks/endgames.py` | Own retrograde solver for KQK, KRK, KPK |
| `ncm_chess/budget.py` | Parameters, FLOPs, communication `Channel`, `LearningLedger` |
| `ncm_chess/baselines.py`, `train.py`, `metrics.py` | B0, B1 and the fixed training recipe |
| `scripts/` | `build_datasets.py`, `validate_labels.py`, `run_baselines.py` |
| `prereg/`, `results/` | Pre-registrations and results per stage |

## Task families

| Family | Heads | Ground truth |
| --- | --- | --- |
| T1 Geometry | squares attacked by the side to move (64 bits) | rules |
| T2 Tactics | hanging enemy pieces (64 bits), mate in one | rules, exhaustive over legal moves |
| T3 Pawn structure | passed, isolated, doubled pawns (3 x 64 bits) | rule definitions |
| T4 King safety | enemy pieces hitting the king zone, king escapes, open files by the king | rules |
| T5 Endgames | win / draw / loss in KQK, KRK, KPK | own retrograde solver |
| T6 Composite | material lost, held or won after a 2.5-ply exact lookahead | exhaustive search |

## Reproduce C0

```bash
pip install -r requirements.txt
python scripts/build_datasets.py          # data/ (not committed), manifests in results/c0/datasets/
NCM_SYZYGY=/path/to/syzygy python scripts/validate_labels.py   # KQvK, KRvK, KPvK .rtbw
python scripts/run_baselines.py
python -m pytest -q tests
```
