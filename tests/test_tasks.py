import chess
import pytest

from ncm_chess.tasks import FAMILIES, composite, endgames, king, pawns, tactics


@pytest.mark.parametrize("name", ["T1", "T2", "T3", "T4", "T6"])
def test_label_matches_independent_check(name):
    f = FAMILIES[name]
    from ncm_chess.positions import sample_positions

    for b in sample_positions(11, 60):
        assert f.label(b) == f.check(b), b.fen()


def test_mate_in_one_known():
    b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8#
    assert tactics.label(b)["mate_in_1"] == 1
    assert tactics.check(b)["mate_in_1"] == 1
    b = chess.Board("6k1/5pp1/7p/8/8/8/8/R5K1 w - - 0 1")  # luft: no mate
    assert tactics.label(b)["mate_in_1"] == 0


def test_hanging_ignores_defended():
    b = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")  # d5 pawn attacked, undefended
    assert tactics.label(b)["hanging"][chess.D5] == 1
    b = chess.Board("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1")  # now defended by c6
    assert tactics.label(b)["hanging"][chess.D5] == 0


def test_pawn_structure_known():
    b = chess.Board("4k3/8/8/8/8/8/P1P1P3/4K3 w - - 0 1")
    lab = pawns.label(b)
    assert lab["isolated"][chess.A2] == lab["isolated"][chess.C2] == lab["isolated"][chess.E2] == 1
    assert lab["passed"][chess.A2] == 1
    b = chess.Board("4k3/8/8/8/8/P7/P7/4K3 w - - 0 1")
    assert pawns.label(b)["doubled"][chess.A2] == pawns.label(b)["doubled"][chess.A3] == 1


def test_king_escapes_in_corner():
    b = chess.Board("7k/8/8/8/8/8/8/K6R b - - 0 1")
    lab = king.label(b)
    assert lab["escapes"] == 2  # g8, g7 (h7 is attacked by the rook)
    assert lab == king.check(b)


def test_endgames_known():
    # Black has the opposition: draw. King on the sixth in front of the pawn: win.
    assert endgames.label(chess.Board("8/8/4k3/8/4K3/4P3/8/8 w - - 0 1"))["wdl"] == 1
    assert endgames.label(chess.Board("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"))["wdl"] == 2
    # Pawn on the seventh, Black to move: stalemate defence, draw.
    assert endgames.label(chess.Board("4k3/4P3/4K3/8/8/8/8/8 b - - 0 1"))["wdl"] == 1
    # KQK with White to move is a win.
    assert endgames.label(chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1"))["wdl"] == 2
    # Same, Black to move: loss for Black.
    assert endgames.label(chess.Board("7k/8/8/8/8/8/8/KQ6 b - - 0 1"))["wdl"] == 0
    # Black to move takes the undefended queen: draw.
    assert endgames.label(chess.Board("7k/6Q1/8/8/8/8/8/K7 b - - 0 1"))["wdl"] == 1


def test_composite_classes():
    # White can take a hanging queen.
    b = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    assert composite.value_fast(b) == composite.value_brute(b) == 9
    # Quiet symmetric position: nothing to win or lose.
    b = chess.Board("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1")
    assert composite.label(b)["material"] == 1
