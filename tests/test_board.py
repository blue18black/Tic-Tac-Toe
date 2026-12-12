"""盤面・完全読み・プレイヤー・対戦のテスト。"""
import pytest

from tictactoe import CROSS, NOUGHT, Board, sq_to_str, str_to_sq
from tictactoe import solver
from tictactoe.board import SYM_BITS, SYM_PERM
from tictactoe.match import play_game, run_match
from tictactoe.players import MinimaxPlayer, PerfectPlayer, RandomPlayer, make_player


def count_games(b: Board, tally: dict) -> None:
    if b.is_game_over():
        tally[b.result_cross()] += 1
        return
    for m in b.legal_moves():
        count_games(b.play(m), tally)


# ---------------------------------------------------------------- 盤面
def test_game_count():
    """終局までの手順は 255,168 通り（× 勝ち 131,184 / ○ 勝ち 77,904 / 引き分け 46,080）。"""
    tally = {1: 0, -1: 0, 0: 0}
    count_games(Board(), tally)
    assert tally == {1: 131184, -1: 77904, 0: 46080}


def test_reachable_positions():
    assert len(solver.reachable_positions(include_terminal=True)) == 5478
    assert len(solver.reachable_positions()) == 4520


def test_notation_and_string():
    assert [sq_to_str(s) for s in (0, 2, 4, 6, 8)] == ["a1", "c1", "b2", "a3", "c3"]
    assert all(str_to_sq(sq_to_str(s)) == s for s in range(9))
    b = Board().play(4).play(0).play(8)
    assert b.to_string() == "O---X---X"
    assert Board.from_string(b.to_string()) == b
    assert b.color == NOUGHT
    with pytest.raises(ValueError):
        Board.from_string("XX-------")


def test_win_and_illegal():
    b = Board.from_string("XX-OO----")
    assert not b.is_game_over() and b.color == CROSS
    w = b.play(2)
    assert w.is_game_over() and w.winner() == CROSS and w.result_cross() == 1 and w.result() == -1
    assert w.legal_moves() == []
    with pytest.raises(ValueError):
        b.play(0)  # 埋まっている
    with pytest.raises(ValueError):
        w.play(5)  # 終局後
    full = Board.from_string("XOXXOOOXX")
    assert full.is_game_over() and full.winner() is None and full.result() == 0


def test_symmetry():
    assert len({tuple(p) for p in SYM_PERM}) == 8
    assert all(sorted(p) == list(range(9)) for p in SYM_PERM)
    b = Board.from_string("XO--X---O")
    for k in range(8):
        t = b.transform(k)
        assert t.P == SYM_BITS[k][b.P] and t.empties() == b.empties()
        assert solver.value(t) == solver.value(b)
        assert t.canonical_key() == b.canonical_key()
    # 対称性を除いた局面数は 765
    assert len({b.canonical_key() for b in solver.reachable_positions(include_terminal=True)}) == 765


# ---------------------------------------------------------------- 完全読み
def test_solver_values():
    assert solver.value(Board()) == 0  # 両者最善なら引き分け
    assert sorted(solver.optimal_moves(Board())) == list(range(9))  # 初手はどこでも引き分け
    # 角に打たれて中央以外に打つと ○ は負ける
    b = Board().play(0)
    assert solver.optimal_moves(b) == [4]
    # すぐ勝てる手があればそれが最善（最短勝ち）
    b = Board.from_string("XX-OO----")
    assert solver.best_moves(b) == [2] and solver.score(b) == 5  # 勝った時点で空き 4 マス
    # × のダブルリーチ（c1 と a3）。○ は一方しか防げないので負け
    b = Board.from_string("XX-XO---O")
    assert b.color == NOUGHT and solver.value(b) == -1 and solver.optimal_moves(b) == b.legal_moves()


# ---------------------------------------------------------------- プレイヤー・対戦
def test_minimax_finds_win_and_block():
    b = Board.from_string("XX-OO----")  # × の手番: c1 で勝ち
    assert MinimaxPlayer(1).select_move(b) == 2
    b = Board.from_string("XX-O-----")  # ○ の手番: c1 を防ぐ
    assert MinimaxPlayer(2).select_move(b) == 2


def test_perfect_never_loses():
    r = run_match("perfect", "random", 200, progress=False)
    assert r.losses == 0 and r.wins > 150
    r = run_match("perfect", "perfect", 20, progress=False)
    assert r.draws == 20


def test_make_player():
    assert isinstance(make_player("random"), RandomPlayer)
    assert make_player("mm:3").depth == 3
    assert isinstance(make_player("perfect"), PerfectPlayer)
    with pytest.raises(ValueError):
        make_player("foo")


def test_play_game_opening():
    r = play_game(PerfectPlayer(0), PerfectPlayer(1), opening=[0, 1])  # ○ の悪手 b1 の後は × が勝つ
    assert r.moves[:2] == [0, 1] and r.result_cross == 1
