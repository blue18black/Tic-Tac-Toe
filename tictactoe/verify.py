"""AI が本当に「最強」かを、完全読みの正解と照らし合わせて確かめる。

まるばつは到達できる局面が 5,478（うち終局でないもの 4,520）しかないので、
  1. 全局面の正答率   … 終局でない全 4,520 局面で、勝敗を落とさない手（最善手）を選べるか
  2. 全応手の無敗検証 … AI を ×・○ それぞれ持たせ、相手のあらゆる打ち方を全部試して一度も負けないか
を、対局のサンプリングではなく全数で調べられる。1 が 100% なら 2 も必ず無敗で、
さらに相手のミスを一度も見逃さない（勝てる局面は必ず勝ち切る）ことになる。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import solver
from .board import CROSS, Board, sq_to_str


@dataclass
class Positions:
    """終局でない全局面と、その正解。"""

    boards: list[Board]
    value: np.ndarray  # 両者最善での結果（手番視点 +1/0/-1）
    optimal: np.ndarray  # [N, 9] 勝敗を落とさない手
    best: np.ndarray  # [N, 9] 最善手（勝ちは最短・負けは最長）

    @property
    def P(self) -> np.ndarray:
        return np.array([b.P for b in self.boards], dtype=np.int64)

    @property
    def O(self) -> np.ndarray:
        return np.array([b.O for b in self.boards], dtype=np.int64)


_POSITIONS: Positions | None = None


def all_positions() -> Positions:
    global _POSITIONS
    if _POSITIONS is None:
        boards = solver.reachable_positions()
        n = len(boards)
        value = np.empty(n, dtype=np.int64)
        optimal = np.zeros((n, 9), dtype=bool)
        best = np.zeros((n, 9), dtype=bool)
        for i, b in enumerate(boards):
            value[i] = solver.value(b)
            optimal[i, solver.optimal_moves(b)] = True
            best[i, solver.best_moves(b)] = True
        _POSITIONS = Positions(boards, value, optimal, best)
    return _POSITIONS


@dataclass
class Report:
    positions: int
    optimal_rate: float  # 勝敗を落とさない手を選んだ割合
    best_rate: float  # 最善手（最短勝ち・最長負け）を選んだ割合
    mistakes: list[tuple[Board, int]] = field(default_factory=list)  # (局面, 選んだ手) 勝敗を落とした手
    value_rate: float | None = None  # 価値の予測が正しい勝敗に一番近かった割合
    value_mae: float | None = None

    @property
    def perfect(self) -> bool:
        return not self.mistakes

    def summary(self) -> str:
        s = (f"全{self.positions:,}局面の正答率 {self.optimal_rate * 100:.2f}%（間違い {len(self.mistakes)}局面）"
             f"  最短勝ち・最長負けまで一致 {self.best_rate * 100:.2f}%")
        if self.value_rate is not None:
            s += f"  勝敗予測の正答率 {self.value_rate * 100:.2f}%（平均誤差 {self.value_mae:.3f}）"
        return s


def check_moves(moves, values=None, pos: Positions | None = None) -> Report:
    """全局面での着手 moves[N]（と価値の予測 values[N]）を採点する。"""
    pos = pos or all_positions()
    moves = np.asarray(moves, dtype=np.int64)
    idx = np.arange(len(moves))
    ok = pos.optimal[idx, moves]
    rep = Report(len(moves), float(ok.mean()), float(pos.best[idx, moves].mean()),
                 [(pos.boards[i], int(moves[i])) for i in np.flatnonzero(~ok)])
    if values is not None:
        v = np.asarray(values, dtype=np.float64)
        pred = np.where(v > 0.5, 1, np.where(v < -0.5, -1, 0))
        rep.value_rate = float((pred == pos.value).mean())
        rep.value_mae = float(np.abs(v - pos.value).mean())
    return rep


@dataclass
class TreeReport:
    """AI を片方の色に固定し、相手のあらゆる打ち方を全部試した結果（数は終局までの手順の数）。"""

    color: int
    wins: int = 0
    draws: int = 0
    losses: int = 0
    losing_lines: list[list[int]] = field(default_factory=list)

    @property
    def lines(self) -> int:
        return self.wins + self.draws + self.losses

    def summary(self) -> str:
        who = "×（先手）" if self.color == CROSS else "○（後手）"
        s = f"{who}で相手の全{self.lines:,}通りの打ち方と対局: {self.wins}勝 {self.draws}分 {self.losses}敗"
        if self.losing_lines:
            s += "  負けた手順の例: " + " ".join(sq_to_str(m) for m in self.losing_lines[0])
        return s


def exhaustive_check(move_of, color: int) -> TreeReport:
    """move_of(board) -> 手 の AI を color 側に置き、相手の手をすべて試す。"""
    rep = TreeReport(color)

    def rec(b: Board, line: list[int]) -> None:
        if b.is_game_over():
            r = b.result_cross() * (1 if color == CROSS else -1)
            if r > 0:
                rep.wins += 1
            elif r < 0:
                rep.losses += 1
                if len(rep.losing_lines) < 10:
                    rep.losing_lines.append(line)
            else:
                rep.draws += 1
            return
        if b.color == color:
            m = move_of(b)
            rec(b.play(m), line + [m])
        else:
            for m in b.legal_moves():
                rec(b.play(m), line + [m])

    rec(Board(), [])
    return rep


def full_check(moves, values=None) -> tuple[Report, TreeReport, TreeReport]:
    """全局面の正答率と、×・○ それぞれでの全応手の無敗検証をまとめて行う。"""
    pos = all_positions()
    table = {(b.P, b.O): int(m) for b, m in zip(pos.boards, moves)}

    def move_of(b):
        return table[(b.P, b.O)]

    return check_moves(moves, values, pos), exhaustive_check(move_of, CROSS), exhaustive_check(move_of, 1 - CROSS)
