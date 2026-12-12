"""複数局を同時に進め、MCTS の葉をまとめてバッチ推論する対局ランナー。

自己対局（学習データ生成）にも、モデルと他の AI との評価対戦にも使う。
各局の手番側エージェントは
  - MCTSAgent: NN + MCTS（evaluator_key で使う Evaluator を指定）
  - Player    : 通常のプレイヤー（完全読みなど。その場で手を返す）
のどちらか。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from ..board import CROSS, Board
from ..players import Player
from .mcts import MCTS


@dataclass(eq=False)
class MCTSAgent:
    evaluator_key: str
    simulations: int = 100
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    add_noise: bool = False
    dirichlet_alpha: float = 0.8
    dirichlet_eps: float = 0.25
    temperature_moves: int = 0  # この手数（通算 ply）までは訪問回数に比例して確率的に選ぶ
    record: bool = False  # 学習データとして (局面, 方策) を記録するか

    def new_tree(self, b: Board, rng) -> MCTS:
        return MCTS(b.P, b.O, self.c_puct, self.fpu_reduction, self.add_noise,
                    self.dirichlet_alpha, self.dirichlet_eps, rng)


@dataclass
class GameResult:
    tag: object  # 呼び出し側が付けた識別子
    result_cross: int  # × 視点の結果
    moves: list[int]
    # 学習データ: (P, O, 方策9, 手番の色) のリスト。勝敗は呼び出し側で付ける
    samples: list = field(default_factory=list)


class _Game:
    def __init__(self, cross, nought, opening, tag):
        self.agents = (cross, nought)
        self.board = Board()
        self.moves = []
        for m in opening:
            self.play(m)
        self.tag = tag
        self.tree: MCTS | None = None  # 今の手番の探索木（1 手ごとに作り直す）
        self.samples = []

    def play(self, move: int) -> None:
        self.board = self.board.play(move)
        self.moves.append(move)
        self.tree = None


def run_games(make_game, n_games: int, evaluators: dict, concurrent: int = 256, seed=None, on_finish=None):
    """n_games 局を最大 concurrent 局同時に打ち、GameResult のリストを返す。

    make_game(i) -> (× のエージェント, ○ のエージェント, 序盤手順, tag)
    evaluators: evaluator_key -> Evaluator
    """
    rng = np.random.default_rng(seed)
    pending = deque(range(n_games))
    active: list[_Game] = []
    results = []

    while active or pending:
        while pending and len(active) < concurrent:
            active.append(_Game(*make_game(pending.popleft())))

        requests = defaultdict(list)  # evaluator_key -> [(木, 葉)]
        still = []
        for g in active:
            while not g.board.is_game_over():
                b = g.board
                agent = g.agents[b.color]
                if not isinstance(agent, MCTSAgent):
                    g.play(agent.select_move(b))
                    continue
                legal = b.legal_moves()
                if len(legal) == 1:  # 一手しかないなら探索しない
                    g.play(legal[0])
                    continue
                if g.tree is None:
                    g.tree = agent.new_tree(b, rng)
                tree = g.tree
                if tree.root.prior is not None and tree.root.visits >= agent.simulations:
                    if agent.record:
                        g.samples.append((b.P, b.O, tree.policy(), b.color))
                    temp = 1.0 if len(g.moves) < agent.temperature_moves else 0.0
                    g.play(tree.choose_move(temp))
                    continue
                leaf = tree.select_leaf()
                if leaf is None:  # 終局ノードに当たった（内部でバックアップ済み）
                    continue
                requests[agent.evaluator_key].append((tree, leaf))
                break
            if g.board.is_game_over():
                r = GameResult(g.tag, g.board.result_cross(), g.moves, g.samples)
                results.append(r)
                if on_finish:
                    on_finish(r)
            else:
                still.append(g)
        active = still

        for key, reqs in requests.items():
            Ps = np.fromiter((leaf.P for _, leaf in reqs), dtype=np.int64, count=len(reqs))
            Os = np.fromiter((leaf.O for _, leaf in reqs), dtype=np.int64, count=len(reqs))
            pri, val = evaluators[key].evaluate(Ps, Os)
            for (tree, leaf), p, v in zip(reqs, pri, val):
                tree.expand_backup(leaf, p, v)
    return results


def outcome_targets(result: GameResult):
    """GameResult の samples に勝敗（各局面の手番視点 +1/0/-1）を付けて配列化。"""
    zc = float(result.result_cross)
    n = len(result.samples)
    P = np.empty(n, dtype=np.int64)
    O = np.empty(n, dtype=np.int64)
    pi = np.empty((n, 9), dtype=np.float32)
    z = np.empty(n, dtype=np.float32)
    for i, (p, o, pol, color) in enumerate(result.samples):
        P[i], O[i], pi[i] = p, o, pol
        z[i] = zc if color == CROSS else -zc
    return P, O, pi, z
