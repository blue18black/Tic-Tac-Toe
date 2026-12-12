"""ブラウザ対戦画面のサーバー（Flask）。

サーバーは対局の状態を持たない。ブラウザが初手からの手順 moves を毎回送り、
サーバーはそれを再生して局面を返す。「待った」はブラウザ側で moves を短くするだけで済む。

AI の計算はすべて 1 本のスレッドで順番に行う。
"""
from __future__ import annotations

import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from flask import Flask, abort, jsonify, request, send_file

from . import solver
from .az.mcts import search
from .board import CROSS, LINES, Board, sq_to_str
from .players import MinimaxPlayer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX_HTML = os.path.join(ROOT, "web", "index.html")
DEFAULT_MODEL = os.path.join(ROOT, "checkpoints", "az4x64", "best.pt")


@dataclass(frozen=True)
class Level:
    name: str
    note: str
    kind: str  # random / minimax / model
    depth: int = 0  # minimax の深さ
    sims: int = 0  # MCTS のシミュレーション回数（0 = 方策ネットワークだけ）
    temperature: float = 0.0  # >0 なら方策の確率に従ってばらつかせる


LEVELS = {
    "1": Level("入門", "でたらめに打つ", "random"),
    "2": Level("初級", "勝てる手は打ち、負けそうなら防ぐ（2手先まで）", "minimax", depth=2),
    "3": Level("中級", "AI の直感で打つ。ときどき迷う", "model", temperature=1.0),
    "4": Level("上級", "AI の直感で打つ（読まない）", "model"),
    "5": Level("最強", "AI の直感＋1手800通り読む", "model", sims=800),
}


class BadMoves(ValueError):
    """手順が不正（範囲外・合法でない手など）。"""


def replay(moves) -> Board:
    if not isinstance(moves, list) or len(moves) > 9:
        raise BadMoves("moves が不正です")
    b = Board()
    for m in moves:
        if type(m) is not int or not b.is_legal(m):
            raise BadMoves(f"打てない手です: {m!r}")
        b = b.play(m)
    return b


def state_of(b: Board, moves: list[int]) -> dict:
    """画面に表示する内容。"""
    over = b.is_game_over()
    w = b.winner()
    line = []
    if w is not None:
        bits = b.cross_nought()[w]
        line = next([sq for sq in range(9) if ln >> sq & 1] for ln in LINES if bits & ln == ln)
    return {
        "moves": moves,
        "board": b.to_string(),  # X=× O=○ -=空き
        "turn": "cross" if b.color == CROSS else "nought",
        "legal": b.legal_moves(),
        "over": over,
        "winner": None if not over else "draw" if w is None else "cross" if w == CROSS else "nought",
        "line": line,
    }


class Engine:
    """学習済みモデルを使った着手・形勢判断・ヒント。呼び出しは Engine.run 経由で 1 スレッドに集める。"""

    def __init__(self, model_path: str, device: str = "cpu", evaluator=None):
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="engine")
        self._evaluator = evaluator
        self._model_path, self._device = model_path, device
        self.rng = random.Random()
        self.ready = threading.Event()
        self._warm = self._pool.submit(self._load)

    def run(self, fn, *args):
        self._warm.result()  # 読み込みに失敗していたらここで例外になる
        return self._pool.submit(fn, *args).result()

    def _load(self):
        if self._evaluator is None:
            from .az.network import Evaluator, load_model, resolve_device

            self._evaluator = Evaluator(load_model(self._model_path, resolve_device(self._device)))
        solver.score(Board())  # 完全読みの表を作っておく
        search(self._evaluator, 0, 0, 8)
        self.ready.set()

    def _net(self, b: Board):
        pri, v = self._evaluator.evaluate(np.array([b.P]), np.array([b.O]))
        return pri[0], float(v[0])

    # ---- 以下は engine スレッドで動く
    def move(self, b: Board, lv: Level) -> int:
        legal = b.legal_moves()
        if lv.kind == "random":
            return self.rng.choice(legal)
        if lv.kind == "minimax":
            return MinimaxPlayer(lv.depth, self.rng.randrange(1 << 30)).select_move(b)
        if lv.sims > 0:
            return search(self._evaluator, b.P, b.O, lv.sims).choose_move()
        pri, _ = self._net(b)
        if lv.temperature > 0:
            w = pri[legal] ** (1 / lv.temperature)
            return int(self.rng.choices(legal, weights=w.tolist())[0])
        return int(legal[int(np.argmax(pri[legal]))])

    def evaluate(self, b: Board) -> dict:
        """形勢: ai = AI の評価（× から見た -1..1）、exact = 両者最善のときの結果（× から見た +1/0/-1）。"""
        sign = 1 if b.color == CROSS else -1
        if b.is_game_over():
            r = b.result_cross()
            return {"ai": float(r), "exact": r}
        _, v = self._net(b)
        return {"ai": round(sign * v, 4), "exact": sign * solver.value(b)}

    def hint(self, b: Board) -> list[dict]:
        """合法手ごとの AI の確率と、完全読みでの結果（手番側から見た +1/0/-1）。AI の確率が高い順。"""
        pri, _ = self._net(b)
        scores = solver.move_scores(b)
        best = max((s > 0) - (s < 0) for s in scores.values())
        out = [{"move": m, "prob": round(float(pri[m]), 4), "result": (s > 0) - (s < 0),
                "best": (s > 0) - (s < 0) == best} for m, s in scores.items()]
        return sorted(out, key=lambda h: -h["prob"])


def create_app(engine: Engine) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.before_request
    def _local_only():
        # 他サイトのページから（DNS リバインディングなどで）呼ばれないよう、宛先をこの PC に限る
        if request.host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            abort(403)

    @app.errorhandler(BadMoves)
    def _bad(e):
        return jsonify(error=str(e)), 400

    def body() -> dict:
        d = request.get_json()  # JSON 以外は 415 / 400
        if not isinstance(d, dict):
            raise BadMoves("リクエストが不正です")
        return d

    @app.get("/")
    def index():
        return send_file(INDEX_HTML, max_age=0)

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    @app.get("/api/config")
    def config():
        return jsonify(levels=[{"id": k, "name": v.name, "note": v.note} for k, v in LEVELS.items()])

    @app.post("/api/state")
    def state():
        moves = body().get("moves")
        return jsonify(state_of(replay(moves), moves))

    @app.post("/api/eval")
    def evaluate():
        return jsonify(engine.run(engine.evaluate, replay(body().get("moves"))))

    @app.post("/api/ai")
    def ai():
        d = body()
        moves = d.get("moves")
        b = replay(moves)
        lv = LEVELS.get(str(d.get("level")))
        if lv is None:
            raise BadMoves("level が不正です")
        if b.is_game_over():
            raise BadMoves("対局は終わっています")
        m = int(engine.run(engine.move, b, lv))
        moves = moves + [m]
        return jsonify(move=m, name=sq_to_str(m), **state_of(b.play(m), moves))

    @app.post("/api/hint")
    def hint():
        b = replay(body().get("moves"))
        return jsonify(hints=[] if b.is_game_over() else engine.run(engine.hint, b))

    return app
