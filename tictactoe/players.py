"""AI プレイヤーの共通インターフェースと、文字列指定からの生成。

プレイヤー指定の例（arena.py などで使う）:
  random        ランダム
  mm:2          ミニマックス 深さ 2（2 手先まで読む。勝てる手は打ち、負けそうなら防ぐ）
  perfect       完全読み（同点の手からはランダム。mm:9 と同じ強さ）
  az:<モデルのパス>@400   学習済みモデル + MCTS（400 シミュレーション、省略時 200）
  az:<モデルのパス>@0     学習済みモデルの方策だけ（読まない）
"""
from __future__ import annotations

import random
from typing import Callable

from .board import Board


class Player:
    """すべての AI の基底クラス。"""

    name = "player"

    def reset(self, seed: int | None = None) -> None:
        """対局開始時に呼ばれる（乱数の種の設定など）。"""

    def select_move(self, board: Board) -> int:
        """合法手（0..8）を返す。終局局面では呼ばれない。"""
        raise NotImplementedError


class RandomPlayer(Player):
    """合法手から一様ランダムに選ぶ。"""

    def __init__(self, seed: int | None = None):
        self.name = "random"
        self.rng = random.Random(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def select_move(self, board):
        return self.rng.choice(board.legal_moves())


def negamax(b: Board, depth: int) -> int:
    """深さ制限つきネガマックス。読み切れない局面は 0 点（solver.score と同じ尺度）。"""
    if b.is_game_over():
        return b.result() * (b.empties() + 1)
    if depth == 0:
        return 0
    return max(-negamax(b.play(m), depth - 1) for m in b.legal_moves())


class MinimaxPlayer(Player):
    """depth 手先まで読み、最も点数の高い手から（同点ならランダムに）選ぶ。"""

    def __init__(self, depth: int = 2, seed: int | None = None):
        self.depth = depth
        self.name = f"mm{depth}"
        self.rng = random.Random(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def select_move(self, board):
        scores = {m: -negamax(board.play(m), self.depth - 1) for m in board.legal_moves()}
        top = max(scores.values())
        return self.rng.choice([m for m, s in scores.items() if s == top])


class PerfectPlayer(MinimaxPlayer):
    """完全読み（メモ化つき）。最短で勝ち、負けるなら最長で粘る。"""

    def __init__(self, seed: int | None = None):
        super().__init__(9, seed)
        self.name = "perfect"

    def select_move(self, board):
        from .solver import best_moves

        return self.rng.choice(best_moves(board))


# ---------------------------------------------------------------- 文字列指定 → プレイヤー
_FACTORIES: dict[str, Callable[[str], Player]] = {}


def register_player(prefix: str, factory: Callable[[str], Player]) -> None:
    """'prefix:引数' 形式のプレイヤーを登録する（factory は引数文字列を受け取る）。"""
    _FACTORIES[prefix] = factory


def _make_az(arg: str) -> Player:
    from .az.player import from_spec  # PyTorch の読み込みを必要になるまで遅らせる

    return from_spec(arg)


register_player("random", lambda arg: RandomPlayer(int(arg) if arg else None))
register_player("mm", lambda arg: MinimaxPlayer(int(arg) if arg else 2))
register_player("perfect", lambda arg: PerfectPlayer(int(arg) if arg else None))
register_player("az", _make_az)


def make_player(spec: str) -> Player:
    """'mm:2' のような指定文字列からプレイヤーを生成する。"""
    prefix, _, arg = spec.partition(":")
    if prefix not in _FACTORIES:
        raise ValueError(f"unknown player '{spec}'. 使えるもの: {sorted(_FACTORIES)}")
    return _FACTORIES[prefix](arg)
