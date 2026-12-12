"""AlphaZero 部分と検証のテスト（CPU で動く）。"""
import os
import random

import numpy as np
import pytest
import torch

from tictactoe import Board
from tictactoe import solver, verify
from tictactoe.az.config import load_config
from tictactoe.az.encode import SYM_PERM, encode, transform_policy, untransform_policy
from tictactoe.az.games import MCTSAgent, outcome_targets, run_games
from tictactoe.az.mcts import search, search_many
from tictactoe.az.network import AZNet, Evaluator, UniformEvaluator, load_model, save_model
from tictactoe.az.player import AZPlayer, decide_all
from tictactoe.az.replay_buffer import ReplayBuffer
from tictactoe.players import PerfectPlayer, RandomPlayer

ROOT = os.path.join(os.path.dirname(__file__), "..")


# ---------------------------------------------------------------- 入力・対称変換
def test_encode_planes():
    b = Board.from_string("XO--X----")  # ○ の手番: P=○, O=×
    planes, mask = encode([b.P], [b.O])
    assert set(np.flatnonzero(planes[0, 0].reshape(9))) == {1}
    assert set(np.flatnonzero(planes[0, 1].reshape(9))) == {0, 4}
    assert (planes[0, 2] == 1).all()
    assert set(np.flatnonzero(mask[0])) == set(b.legal_moves())


def test_encode_symmetry_matches_board_transform():
    rng = random.Random(0)
    for _ in range(50):
        b = random.choice(solver.reachable_positions())
        k = rng.randrange(8)
        planes, _ = encode([b.P], [b.O], [k])
        t = b.transform(k)
        expect, _ = encode([t.P], [t.O])
        assert np.array_equal(planes, expect)


def test_policy_transform_roundtrip():
    pi = np.random.default_rng(0).random((8, 9)).astype(np.float32)
    syms = np.arange(8)
    t = transform_policy(pi, syms)
    for k in range(8):
        assert t[k, SYM_PERM[k, 3]] == pi[k, 3]
    assert np.allclose(untransform_policy(t, syms), pi)


def test_evaluator_symmetry_average_is_invariant():
    torch.manual_seed(0)
    ev = Evaluator(AZNet(1, 8), "cpu", symmetry="average")
    b = Board.from_string("X---O----")
    pri, v = ev.evaluate(np.array([b.P]), np.array([b.O]))
    assert pri[0, [0, 4]].sum() == 0 and abs(pri.sum() - 1) < 1e-5
    for k in range(8):
        t = b.transform(k)
        pri_t, v_t = ev.evaluate(np.array([t.P]), np.array([t.O]))
        assert np.allclose(pri_t[0, SYM_PERM[k]], pri[0], atol=1e-5)
        assert abs(v_t[0] - v[0]) < 1e-5


# ---------------------------------------------------------------- MCTS
def test_mcts_finds_win_and_block_with_uniform_prior():
    ev = UniformEvaluator()
    b = Board.from_string("XX-OO----")  # × の手番: c1 で勝ち
    assert search(ev, b.P, b.O, 200).choose_move() == 2
    b = Board.from_string("XX-O-----")  # ○ の手番: c1 を防がないと負け
    assert search(ev, b.P, b.O, 400).choose_move() == 2


def test_search_many_matches_search():
    ev = UniformEvaluator()
    boards = solver.reachable_positions()[:30]
    trees = search_many(ev, [(b.P, b.O) for b in boards], 50)
    for b, t in zip(boards, trees):
        assert t.root.visits == 50
        assert t.choose_move() in b.legal_moves()


def test_zero_simulations_uses_prior():
    ev = UniformEvaluator()
    b = Board.from_string("X--------")
    t = search(ev, b.P, b.O, 0)
    assert t.root.visits == 0 and t.choose_move() in b.legal_moves()
    assert np.isclose(t.policy().sum(), 1)


def test_run_games_and_targets():
    agent = MCTSAgent("u", simulations=20, add_noise=True, temperature_moves=2, record=True)
    res = run_games(lambda i: (agent, agent, (), i), 6, {"u": UniformEvaluator()}, concurrent=3, seed=0)
    assert len(res) == 6
    for r in res:
        P, O, pi, z = outcome_targets(r)
        assert len(P) == len(r.moves) - (1 if len(r.moves) == 9 else 0)  # 最後の 1 手は探索しない
        assert np.allclose(pi.sum(1), 1)
        assert set(np.unique(np.abs(z))) <= {0.0, 1.0}
        if r.result_cross:
            assert z[0] == r.result_cross  # 初手は ×
    # Player との混在
    res = run_games(lambda i: (agent, RandomPlayer(i), (), i), 4, {"u": UniformEvaluator()})
    assert len(res) == 4


# ---------------------------------------------------------------- バッファ・保存・学習
def test_replay_buffer(tmp_path):
    buf = ReplayBuffer(10)
    P = np.arange(15, dtype=np.int64)
    buf.add(P, P * 0, np.full((15, 9), 1 / 9, dtype=np.float32), np.ones(15, dtype=np.float32))
    assert len(buf) == 10 and buf.total_added == 15
    x, pi, z = buf.sample(4, np.random.default_rng(0))
    assert x.shape == (4, 3, 3, 3) and pi.shape == (4, 9)
    path = str(tmp_path / "b.npz")
    buf.save(path)
    buf2 = ReplayBuffer(10)
    buf2.load(path)
    assert sorted(buf2.P.tolist()) == list(range(5, 15))


def test_save_load_model(tmp_path):
    m = AZNet(1, 8)
    path = str(tmp_path / "m.pt")
    save_model(m, path)
    m2 = load_model(path)
    x = torch.zeros(2, 3, 3, 3)
    m.eval()
    assert torch.allclose(m(x)[0], m2(x)[0])
    p = AZPlayer(path, 10)
    assert p.select_move(Board()) in range(9)


def test_trainer_smoke(tmp_path):
    from tictactoe.az.trainer import Trainer

    cfg = load_config(os.path.join(ROOT, "config.yaml"), [
        f"paths.checkpoint_dir={tmp_path / 'ck'}", f"paths.log_dir={tmp_path / 'runs'}",
        f"paths.results={tmp_path / 'r.jsonl'}", "run_name=t", "iterations=2", "model.blocks=1",
        "model.channels=8", "mcts.simulations=8", "selfplay.games_per_iteration=40",
        "train.min_buffer=10", "evaluation.interval=2", "evaluation.simulations=4", "evaluation.games=4",
    ])
    Trainer(cfg).run()
    d = tmp_path / "ck" / "t"
    assert (d / "best.pt").exists() and (d / "iter_00002.pt").exists()
    cfg.iterations = 3
    Trainer(cfg, resume=True).run()
    assert (d / "iter_00003.pt").exists()
    with pytest.raises(SystemExit):
        Trainer(cfg)  # 途中のデータがあるのに --resume なし


# ---------------------------------------------------------------- 検証
def test_verify_perfect_player_is_perfect():
    pos = verify.all_positions()
    moves = [solver.best_moves(b)[0] for b in pos.boards]
    rep, tx, to = verify.full_check(moves, pos.value.astype(float))
    assert rep.perfect and rep.optimal_rate == 1 and rep.best_rate == 1 and rep.value_rate == 1
    assert tx.losses == 0 and to.losses == 0 and tx.lines > 0 and to.lines > tx.lines


def test_verify_catches_mistakes():
    pos = verify.all_positions()
    moves = [b.legal_moves()[0] for b in pos.boards]  # 常に一番若い空きマス
    rep, tx, to = verify.full_check(moves)
    assert not rep.perfect and tx.losses + to.losses > 0
    assert all(m not in solver.optimal_moves(b) for b, m in rep.mistakes)


def test_decide_all_uniform():
    pos = verify.all_positions()
    moves, values = decide_all(UniformEvaluator(), pos.boards[:20], 0)
    assert len(moves) == 20 and all(m in b.legal_moves() for b, m in zip(pos.boards, moves))
