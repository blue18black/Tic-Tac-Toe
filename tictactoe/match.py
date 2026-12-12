"""AI 同士の対局と、N 局の対戦（勝ち・引き分け・負けの集計）。

公平にするため、先後を入れ替えて 2 局ずつ打つ。opening_plies > 0 なら序盤をランダムに作り、
決定的な AI 同士でも毎回同じ棋譜になるのを防ぐ。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .board import CROSS, Board
from .players import Player, make_player


@dataclass
class GameResult:
    result_cross: int  # × 視点の結果（+1 / 0 / -1）
    moves: list[int]
    time_cross: float  # × の思考時間合計 [秒]
    time_nought: float


def play_game(cross: Player, nought: Player, opening=(), seed: int | None = None) -> GameResult:
    """1 局打つ。opening の手順を打った局面から開始する。"""
    cross.reset(seed)
    nought.reset(None if seed is None else seed + 1)
    b = Board()
    moves = []
    for m in opening:
        b = b.play(m)
        moves.append(m)
    t = [0.0, 0.0]
    while not b.is_game_over():
        player = cross if b.color == CROSS else nought
        t0 = time.perf_counter()
        m = player.select_move(b)
        t[b.color] += time.perf_counter() - t0
        b = b.play(m)  # 不正な手なら ValueError
        moves.append(m)
    return GameResult(b.result_cross(), moves, t[0], t[1])


def random_openings(n: int, plies: int, seed: int) -> list[tuple[int, ...]]:
    """ランダムな序盤手順を n 個作る（重複はなるべく避ける）。"""
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    out = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        b, seq = Board(), []
        for _ in range(plies):
            if b.is_game_over():
                break
            m = rng.choice(b.legal_moves())
            b = b.play(m)
            seq.append(m)
        if tuple(seq) not in seen:
            seen.add(tuple(seq))
            out.append(tuple(seq))
    while len(out) < n:  # 手順の種類が足りなければ使い回す
        out.append(out[len(out) % len(seen)])
    return out


@dataclass
class MatchResult:
    spec_a: str
    spec_b: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    time_a: float = 0.0
    time_b: float = 0.0
    losing_games: list[list[int]] = field(default_factory=list)  # A が負けた棋譜（原因調査用）

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score_rate(self) -> float:
        """勝率（引き分けは 0.5 勝）。"""
        return (self.wins + 0.5 * self.draws) / max(1, self.games)

    def add(self, result_a: int, moves: list[int] | None = None) -> None:
        if result_a > 0:
            self.wins += 1
        elif result_a < 0:
            self.losses += 1
            if moves is not None:
                self.losing_games.append(moves)
        else:
            self.draws += 1

    def summary(self) -> str:
        n = max(1, self.games)
        return (f"{self.spec_a} vs {self.spec_b}: {self.wins}勝 {self.draws}分 {self.losses}敗 "
                f"(勝率 {self.score_rate * 100:.1f}%) 思考時間/局 A={self.time_a / n:.3f}s B={self.time_b / n:.3f}s")

    def to_dict(self) -> dict:
        return {"a": self.spec_a, "b": self.spec_b, "games": self.games,
                "wins": self.wins, "draws": self.draws, "losses": self.losses,
                "score_rate": round(self.score_rate, 4)}


def run_match(spec_a: str, spec_b: str, n_games: int = 100, opening_plies: int = 0, seed: int = 0,
              progress: bool = True) -> MatchResult:
    """A と B を n_games 局（偶数に切り上げ）対戦させる。"""
    a, b = make_player(spec_a), make_player(spec_b)
    if spec_b == spec_a:
        b = make_player(spec_b)  # 同じ指定でも別のインスタンスにする（乱数を独立させる）
    openings = random_openings((n_games + 1) // 2, opening_plies, seed)
    res = MatchResult(spec_a, spec_b)
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=2 * len(openings), desc=f"{spec_a} vs {spec_b}", ncols=100)
    for i, op in enumerate(openings):
        for a_is_cross in (True, False):
            s = seed * 100003 + 2 * i + (not a_is_cross)
            if a_is_cross:
                r = play_game(a, b, op, s)
                res.add(r.result_cross, r.moves)
                res.time_a += r.time_cross
                res.time_b += r.time_nought
            else:
                r = play_game(b, a, op, s)
                res.add(-r.result_cross, r.moves)
                res.time_a += r.time_nought
                res.time_b += r.time_cross
            if bar:
                bar.update(1)
                bar.set_postfix_str(f"{res.wins}-{res.draws}-{res.losses}")
    if bar:
        bar.close()
    return res
