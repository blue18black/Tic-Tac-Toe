"""PUCT による MCTS（AlphaZero 方式）。

外部からバッチ推論を差し込めるように、1 回のシミュレーションを
  leaf = tree.select_leaf()          # 葉を選ぶ（終局なら内部で即バックアップして None）
  tree.expand_backup(leaf, pri, v)   # 推論結果で展開・逆伝播
の 2 段階に分けている。複数の木から葉を集めて 1 回で推論するのが search_many と games.py。

値はすべて「そのノードの手番側から見た値」（+1 勝ち / -1 負け）。
"""
from __future__ import annotations

import math

import numpy as np

from ..board import FULL, WIN, bits_to_list


class Node:
    """探索木のノード。子の統計は配列でまとめて持つ。"""

    __slots__ = ("P", "O", "moves", "prior", "N", "W", "children", "visits", "terminal")

    def __init__(self, P: int, O: int):
        self.P = P
        self.O = O
        self.moves = None  # 合法手の配列
        self.prior = None  # 展開済みなら事前確率の配列
        self.N = None  # 子ごとの訪問回数
        self.W = None  # 子ごとの価値の合計（このノードの手番視点）
        self.children = None
        self.visits = 0  # 子の訪問回数の合計
        self.terminal = None  # 終局なら手番視点の結果（+1/0/-1）

    def prepare(self) -> None:
        """合法手を求め、終局かどうかを判定する（展開前に 1 回だけ）。"""
        if self.moves is not None or self.terminal is not None:
            return
        if WIN[self.O]:  # 直前に打った相手が揃えた
            self.terminal = -1.0
        elif WIN[self.P]:
            self.terminal = 1.0
        elif self.P | self.O == FULL:
            self.terminal = 0.0
        else:
            self.moves = np.array(bits_to_list(FULL & ~(self.P | self.O)), dtype=np.int64)


class MCTS:
    """1 局面を根とする探索木。"""

    def __init__(self, P: int, O: int, c_puct=1.5, fpu_reduction=0.25,
                 add_noise=False, dirichlet_alpha=0.5, dirichlet_eps=0.25, rng=None):
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.add_noise = add_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng if rng is not None else np.random.default_rng()
        self.root = Node(P, O)
        self.root.prepare()
        self._path = None

    def _apply_noise(self, node: Node) -> None:
        """根の事前確率にディリクレノイズを混ぜる（自己対局の探索の多様性のため）。"""
        if len(node.prior) > 1:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(node.prior))
            node.prior = ((1 - self.dirichlet_eps) * node.prior + self.dirichlet_eps * noise).astype(np.float32)

    # ---- シミュレーション
    def _select_child(self, node: Node) -> int:
        """PUCT スコア最大の子の番号。未訪問の子の Q は親の平均値 - fpu_reduction。"""
        N, W = node.N, node.W
        fpu = W.sum() / node.visits - self.fpu_reduction if node.visits > 0 else 0.0
        q = np.where(N > 0, W / np.maximum(N, 1), fpu)
        u = self.c_puct * math.sqrt(node.visits + 1) * node.prior / (1.0 + N)
        return int(np.argmax(q + u))

    def select_leaf(self) -> Node | None:
        """根から PUCT で降りて未展開の葉を返す。終局に着いたら即バックアップして None。"""
        node = self.root
        path = []
        while node.prior is not None:
            idx = self._select_child(node)
            child = node.children[idx]
            if child is None:
                child = Node(node.O, node.P | 1 << int(node.moves[idx]))
                node.children[idx] = child
            path.append((node, idx))
            node = child
        node.prepare()
        if node.terminal is not None:
            self._backup(path, node.terminal)
            return None
        self._path = path
        return node

    def expand_backup(self, leaf: Node, priors: np.ndarray, value: float) -> None:
        """葉を推論結果（9 次元の事前確率と手番視点の価値）で展開し、値を根まで伝える。"""
        if leaf.prior is None:
            p = priors[leaf.moves].astype(np.float32)
            s = p.sum()
            leaf.prior = p / s if s > 0 else np.full(len(p), 1 / len(p), dtype=np.float32)
            n = len(p)
            leaf.N = np.zeros(n, dtype=np.float32)
            leaf.W = np.zeros(n, dtype=np.float32)
            leaf.children = [None] * n
            if leaf is self.root and self.add_noise:
                self._apply_noise(leaf)
        self._backup(self._path, float(value))
        self._path = None

    @staticmethod
    def _backup(path, value: float) -> None:
        """value は葉の手番視点。1 段上がるごとに手番が替わるので符号を反転する。"""
        v = value
        for node, idx in reversed(path):
            v = -v
            node.N[idx] += 1
            node.W[idx] += v
            node.visits += 1

    # ---- 結果の取り出し
    def policy(self) -> np.ndarray:
        """根の訪問回数分布（9 次元。探索していなければ事前確率）。学習の方策ターゲットになる。"""
        pi = np.zeros(9, dtype=np.float32)
        r = self.root
        if r.visits > 0:
            pi[r.moves] = r.N / r.N.sum()
        elif r.prior is not None:
            pi[r.moves] = r.prior
        return pi

    def choose_move(self, temperature: float = 0.0) -> int:
        """temperature>0 なら訪問回数^(1/T) に比例して確率的に、0 なら最多訪問手（同数なら事前確率の高い方）。

        探索していない（シミュレーション 0 回）ときは訪問回数の代わりに事前確率を使う。
        """
        r = self.root
        w = r.N if r.visits > 0 else r.prior
        if temperature > 0:
            w = w.astype(np.float64) ** (1.0 / temperature)
            return int(r.moves[self.rng.choice(len(w), p=w / w.sum())])
        best = np.flatnonzero(w == w.max())
        return int(r.moves[best[np.argmax(r.prior[best])]])

    def root_value(self) -> float:
        """根の平均価値（手番視点）。"""
        r = self.root
        return float(r.W.sum() / r.visits) if r.visits else 0.0


def search_many(evaluator, positions, simulations: int, **kw) -> list[MCTS]:
    """複数の局面 [(P, O), ...] を同時に探索し、葉をまとめてバッチ推論する。

    根は必ず展開する（simulations=0 なら方策ネットワークの出力だけで手を選ぶことになる）。
    """
    trees = [MCTS(P, O, **kw) for P, O in positions]

    def unfinished(t: MCTS) -> bool:
        return t.root.terminal is None and (t.root.prior is None or t.root.visits < simulations)

    active = [t for t in trees if unfinished(t)]
    while active:
        reqs = []
        for t in active:
            while unfinished(t):
                leaf = t.select_leaf()
                if leaf is not None:
                    reqs.append((t, leaf))
                    break
        if reqs:
            Ps = np.fromiter((leaf.P for _, leaf in reqs), dtype=np.int64, count=len(reqs))
            Os = np.fromiter((leaf.O for _, leaf in reqs), dtype=np.int64, count=len(reqs))
            pri, val = evaluator.evaluate(Ps, Os)
            for (t, leaf), p, v in zip(reqs, pri, val):
                t.expand_backup(leaf, p, v)
        active = [t for t in active if unfinished(t)]
    return trees


def search(evaluator, P: int, O: int, simulations: int, **kw) -> MCTS:
    """1 局面だけを探索する簡易関数。"""
    return search_many(evaluator, [(P, O)], simulations, **kw)[0]
