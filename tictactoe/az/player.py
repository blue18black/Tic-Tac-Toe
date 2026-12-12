"""学習済みモデル + MCTS の Player（arena.py などから 'az:<モデルのパス>@<シミュレーション数>' で使う）。

シミュレーション数 0 なら探索せず、方策ネットワークが一番高い確率を付けた手を打つ。
"""
from __future__ import annotations

import os

import numpy as np

from ..players import Player
from .mcts import search, search_many
from .network import Evaluator, load_model, resolve_device

DEFAULT_SIMS = 200


class AZPlayer(Player):
    def __init__(self, path: str, simulations: int = DEFAULT_SIMS, device: str = "auto", evaluator=None):
        self.evaluator = evaluator or Evaluator(load_model(path, resolve_device(device)))
        self.simulations = simulations
        self.name = f"az({os.path.basename(path)}@{simulations})"
        self.last_value = 0.0  # 直前の局面の評価（手番視点 -1..1）

    def select_move(self, board):
        legal = board.legal_moves()
        tree = search(self.evaluator, board.P, board.O, self.simulations)
        self.last_value = tree.root_value() if tree.root.visits else float(self.evaluator.evaluate(
            np.array([board.P]), np.array([board.O]))[1][0])
        return legal[0] if len(legal) == 1 else tree.choose_move()


def from_spec(arg: str) -> AZPlayer:
    """'path' / 'path@400' から作る。"""
    path, sep, sims = arg.rpartition("@")
    return AZPlayer(path, int(sims)) if sep else AZPlayer(arg)


def decide_all(evaluator, boards, simulations: int, mcts_kw: dict | None = None):
    """局面のリストに対する (着手[N], 価値[N]) をまとめて求める（全局面の検証用）。

    価値は、探索したなら根の平均価値、しなければ価値ネットワークの出力（どちらも手番視点）。
    """
    kw = {k: v for k, v in (mcts_kw or {}).items() if k in ("c_puct", "fpu_reduction")}
    Ps = np.array([b.P for b in boards], dtype=np.int64)
    Os = np.array([b.O for b in boards], dtype=np.int64)
    trees = search_many(evaluator, list(zip(Ps.tolist(), Os.tolist())), simulations, **kw)
    moves = np.array([t.choose_move() for t in trees], dtype=np.int64)
    if simulations > 0:
        values = np.array([t.root_value() for t in trees], dtype=np.float32)
    else:
        values = evaluator.evaluate(Ps, Os)[1]
    return moves, values
