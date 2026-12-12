"""完全読み（全局面のネガマックス。結果はメモ化するので 2 回目からは表引き）。

score(b) は手番視点の点数:
  勝ち = +(勝った時点の空きマス数 + 1)   … 早く勝つほど大きい
  負け = -(負けた時点の空きマス数 + 1)   … 遅く負けるほど 0 に近い
  引き分け = 0
value(b) = 符号だけ（+1 勝ち / 0 引き分け / -1 負け。両者最善を尽くしたときの結果）。

AI の学習には使わず、強さを確かめる「採点役」として使う。
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

from .board import Board


@lru_cache(maxsize=None)
def _score(P: int, O: int, color: int) -> int:
    b = Board(P, O, color)
    if b.is_game_over():
        r = b.result()
        return r * (b.empties() + 1)
    return max(-_score(c.P, c.O, c.color) for c in map(b.play, b.legal_moves()))


def score(b: Board) -> int:
    return _score(b.P, b.O, b.color)


def value(b: Board) -> int:
    s = score(b)
    return (s > 0) - (s < 0)


def move_scores(b: Board) -> dict[int, int]:
    """合法手ごとの点数（打った側から見た値）。"""
    return {m: -score(b.play(m)) for m in b.legal_moves()}


def optimal_moves(b: Board) -> list[int]:
    """勝敗を落とさない手（勝ちなら勝ちのまま、引き分けなら引き分けのまま）。"""
    v = value(b)
    return [m for m, s in move_scores(b).items() if (s > 0) - (s < 0) == v]


def best_moves(b: Board) -> list[int]:
    """最善手（勝ちは最短、負けは最長）。"""
    ms = move_scores(b)
    top = max(ms.values())
    return [m for m, s in ms.items() if s == top]


def reachable_positions(include_terminal: bool = False) -> list[Board]:
    """初期局面から到達できる局面をすべて（手数順）。"""
    start = Board()
    seen = {start}
    order = []
    q = deque([start])
    while q:
        b = q.popleft()
        if b.is_game_over():
            if include_terminal:
                order.append(b)
            continue
        order.append(b)
        for m in b.legal_moves():
            c = b.play(m)
            if c not in seen:
                seen.add(c)
                q.append(c)
    return order
