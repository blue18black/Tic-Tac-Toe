"""AlphaZero の学習ループ。

1 イテレーション = 自己対局（最新モデル） → 学習 → 全局面の採点 → 保存

Othello との違い:
  - 強いモデル同士はすべて引き分けになり新旧対戦では強さを比べられないので、ゲーティングの代わりに
    完全読みの正解で全 4,520 局面を採点し、正答率が最も高いモデルを best.pt にする
    （完全読みは採点だけに使い、学習データには使わない。学習は自己対局のみ）
  - 小さいので 1 プロセスで動かす（複数局を同時に進めて推論をまとめるのは同じ）

checkpoints/<run_name>/
  iter_00000.pt   初期モデル。以後イテレーションごとの学習後モデル
  best.pt         採点が最も良かったモデルのコピー（対戦や UI からはこれを使う）
  state.pt        再開用: 学習中モデル・オプティマイザ・イテレーション番号など
  buffer.npz      再開用: リプレイバッファ
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import verify
from ..board import Board
from ..players import RandomPlayer
from .config import dumps, to_dict
from .games import MCTSAgent, outcome_targets, run_games
from .network import AZNet, Evaluator, resolve_device, save_model
from .player import decide_all
from .replay_buffer import ReplayBuffer


def lr_at(schedule, step: int) -> float:
    """[[開始ステップ, 学習率], ...] の区分定数から現在の学習率を求める。"""
    lr = schedule[0][1]
    for s, v in schedule:
        if step >= s:
            lr = v
    return lr


def random_opening(rng: random.Random, max_plies: int) -> list[int]:
    """0〜max_plies 手のランダムな序盤。決着がつく手は避ける（避けられなければそこで止める）。

    強い者同士の自己対局では「どちらかが悪手を打った後の局面」がほとんど出てこないので、
    そうした局面からも打たせて学ばせる。
    """
    b, seq = Board(), []
    for _ in range(rng.randint(0, max_plies)):
        moves = [m for m in b.legal_moves() if not b.play(m).is_game_over()]
        if not moves:
            break
        m = rng.choice(moves)
        b = b.play(m)
        seq.append(m)
    return seq


class Trainer:
    def __init__(self, cfg, resume: bool = False):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.dir = os.path.join(cfg.paths.checkpoint_dir, cfg.run_name)
        self.mcts_cfg = to_dict(cfg.mcts)
        state_path = os.path.join(self.dir, "state.pt")
        if os.path.exists(state_path) and not resume:
            raise SystemExit(f"{self.dir} に学習途中のデータがあります。続きからなら --resume を、"
                             "新しく始めるなら --set run_name=別名 を指定してください。")
        if resume and not os.path.exists(state_path):
            raise SystemExit(f"{state_path} が無いので再開できません（--resume を外してください）。")
        os.makedirs(self.dir, exist_ok=True)
        torch.manual_seed(cfg.seed)

        self.model = AZNet(cfg.model.blocks, cfg.model.channels).to(self.device)
        self.opt = self._make_optimizer()
        self.buffer = ReplayBuffer(cfg.train.buffer_size)
        self.iteration = 0
        self.step = 0
        self.best_key = None  # best.pt の採点結果（大きいほど良い）
        self.perfect_streak = 0  # 方策ネットワークだけで全問正解が続いた回数
        if resume:
            self._load_state(state_path)
        else:
            save_model(self.model, self._model_path(0))

        from torch.utils.tensorboard import SummaryWriter

        self.tb = SummaryWriter(os.path.join(cfg.paths.log_dir, cfg.run_name), purge_step=self.iteration + 1)
        self.tb.add_text("config", "```\n" + dumps(cfg) + "\n```", self.iteration)

    # ---------------------------------------------------------------- 保存・再開
    def _model_path(self, it: int) -> str:
        return os.path.join(self.dir, f"iter_{it:05d}.pt")

    def _make_optimizer(self):
        t = self.cfg.train
        lr = t.lr_schedule[0][1]
        if t.optimizer == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=t.weight_decay)
        return torch.optim.SGD(self.model.parameters(), lr=lr, momentum=t.momentum,
                               weight_decay=t.weight_decay, nesterov=True)

    def _save_state(self) -> None:
        """一時ファイルに書いてから置き換える（保存中に落ちても前回分が壊れないように）。"""
        buf = os.path.join(self.dir, "buffer.npz")
        self.buffer.save(buf + ".tmp.npz")
        os.replace(buf + ".tmp.npz", buf)
        path = os.path.join(self.dir, "state.pt")
        torch.save({"arch": self.model.arch, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "iteration": self.iteration, "step": self.step, "best_key": self.best_key,
                    "perfect_streak": self.perfect_streak}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _load_state(self, path: str) -> None:
        st = torch.load(path, map_location=self.device, weights_only=True)
        if st["arch"] != self.model.arch:
            raise SystemExit(f"モデル構成が保存時と違います: 保存={st['arch']} 設定={self.model.arch}")
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.iteration, self.step = st["iteration"], st["step"]
        self.best_key = tuple(st["best_key"]) if st["best_key"] is not None else None
        self.perfect_streak = st["perfect_streak"]
        self.buffer.load(os.path.join(self.dir, "buffer.npz"))
        print(f"再開: iteration={self.iteration} step={self.step} buffer={len(self.buffer):,}")

    # ---------------------------------------------------------------- 各工程
    def _evaluator(self, symmetry: str, seed=None) -> Evaluator:
        return Evaluator(self.model, self.device, symmetry=symmetry, seed=seed)

    def _selfplay(self, it: int) -> dict:
        sp, m = self.cfg.selfplay, self.cfg.mcts
        agent = MCTSAgent("net", m.simulations, m.c_puct, m.fpu_reduction, True, m.dirichlet_alpha,
                          m.dirichlet_eps, sp.temperature_moves, record=True)
        rng = random.Random(self.cfg.seed * 1000003 + it)
        ev = self._evaluator("random", [self.cfg.seed, it, 1])
        t = time.perf_counter()
        results = run_games(lambda i: (agent, agent, random_opening(rng, sp.random_opening_max), i),
                            sp.games_per_iteration, {"net": ev}, sp.concurrent_games, seed=[self.cfg.seed, it, 2])
        st = {"games": len(results), "positions": 0, "seconds": time.perf_counter() - t, "evals": ev.n_evals,
              "cross_wins": sum(r.result_cross > 0 for r in results),
              "nought_wins": sum(r.result_cross < 0 for r in results)}
        st["draws"] = st["games"] - st["cross_wins"] - st["nought_wins"]
        for r in results:
            P, O, pi, z = outcome_targets(r)
            self.buffer.add(P, O, pi, z)
            st["positions"] += len(P)
        return st

    def _train(self, new_positions: int, rng) -> dict | None:
        c = self.cfg.train
        if len(self.buffer) < c.min_buffer:
            return None
        n_steps = max(1, round(new_positions * c.sample_reuse / c.batch_size))
        t = time.perf_counter()
        self.model.train()
        losses = []
        for _ in range(n_steps):
            lr = lr_at(c.lr_schedule, self.step)
            for g in self.opt.param_groups:
                g["lr"] = lr
            x, pi, z = (torch.from_numpy(a).to(self.device) for a in self.buffer.sample(c.batch_size, rng))
            logits, v = self.model(x)
            lp = -(pi * F.log_softmax(logits, dim=1)).sum(1).mean()
            lv = F.mse_loss(v, z)
            loss = lp + c.value_loss_weight * lv
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.step += 1
            losses.append(torch.stack([lp.detach(), lv.detach()]))
        self.model.eval()
        lp, lv = torch.stack(losses).mean(0).tolist()
        if not np.isfinite(lp + lv):
            raise RuntimeError(f"損失が発散しました (policy={lp}, value={lv})。学習率を下げて --resume してください。")
        return {"policy": lp, "value": lv, "lr": lr, "steps": n_steps, "seconds": time.perf_counter() - t}

    def _grade(self, simulations: int) -> verify.Report:
        """全局面を採点する（探索 simulations 回。0 なら方策ネットワークだけ）。"""
        pos = verify.all_positions()
        moves, values = decide_all(self._evaluator("average"), pos.boards, simulations, self.mcts_cfg)
        return verify.check_moves(moves, values, pos)

    # ---------------------------------------------------------------- メインループ
    def run(self) -> None:
        cfg = self.cfg
        print(f"device={self.device}  保存先={self.dir}", flush=True)
        verify.all_positions()  # 正解表を先に作っておく
        try:
            while self.iteration < cfg.iterations:
                if self._run_iteration(self.iteration + 1):
                    break
        except KeyboardInterrupt:
            print("\n中断しました。保存済みの最後のイテレーションから --resume で再開できます。", flush=True)
        finally:
            self.tb.close()

    def _run_iteration(self, it: int) -> bool:
        """1 イテレーション進める。学習を打ち切るなら True。"""
        cfg, tb = self.cfg, self.tb
        t0 = time.perf_counter()
        rng = np.random.default_rng([cfg.seed, it, 999])

        # 1. 自己対局
        sp = self._selfplay(it)
        g = sp["games"]
        tb.add_scalar("selfplay/games_per_sec", g / sp["seconds"], it)
        tb.add_scalar("selfplay/draw_rate", sp["draws"] / g, it)
        tb.add_scalar("selfplay/cross_win_rate", sp["cross_wins"] / g, it)
        tb.add_scalar("buffer/size", len(self.buffer), it)
        msg = (f"[{it:3d}] 自己対局 {g}局 {sp['seconds']:.1f}s"
               f"（×勝{sp['cross_wins']} ○勝{sp['nought_wins']} 分{sp['draws']}）")

        # 2. 学習
        tr = self._train(sp["positions"], rng)
        stop = False
        if tr is None:
            msg += f" | バッファ {len(self.buffer):,}/{cfg.train.min_buffer:,}（学習待ち）"
        else:
            tb.add_scalar("loss/policy", tr["policy"], it)
            tb.add_scalar("loss/value", tr["value"], it)
            tb.add_scalar("train/lr", tr["lr"], it)
            msg += f" | 学習 {tr['steps']}step {tr['seconds']:.1f}s 方策損失{tr['policy']:.3f} 価値損失{tr['value']:.3f}"

            # 3. 採点（方策ネットワークだけで全局面）
            path = self._model_path(it)
            save_model(self.model, path, iteration=it, step=self.step)
            rep = self._grade(0)
            tb.add_scalar("grade/net_optimal", rep.optimal_rate, it)
            tb.add_scalar("grade/net_best", rep.best_rate, it)
            tb.add_scalar("grade/net_value", rep.value_rate, it)
            key = (round(rep.optimal_rate, 6), round(rep.best_rate, 6), round(rep.value_rate, 6))
            better = self.best_key is None or key >= self.best_key  # 同点なら新しい方
            if better:
                self.best_key = key
                shutil.copyfile(path, os.path.join(self.dir, "best.pt.tmp"))
                os.replace(os.path.join(self.dir, "best.pt.tmp"), os.path.join(self.dir, "best.pt"))
            msg += (f" | 正答率 {rep.optimal_rate * 100:.2f}%（誤{len(rep.mistakes)}）"
                    f" 勝敗予測 {rep.value_rate * 100:.1f}%{' ★best' if better else ''}")
            self.perfect_streak = self.perfect_streak + 1 if rep.perfect else 0
            stop = cfg.stop_when_perfect > 0 and self.perfect_streak >= cfg.stop_when_perfect

            # 4. 定期評価（探索ありの採点・全応手の無敗検証・ランダムとの対戦）
            if it % cfg.evaluation.interval == 0 or stop:
                print(msg, flush=True)
                msg = f"[{it:3d}] 評価 " + self._evaluate(it)

        # 5. 保存
        self.iteration = it
        self._save_state()
        tb.add_scalar("time/iteration_sec", time.perf_counter() - t0, it)
        tb.flush()
        print(f"{msg} | 計{time.perf_counter() - t0:.1f}s", flush=True)
        if stop:
            print(f"方策ネットワークだけで全局面正解が {self.perfect_streak} 回続いたので終了します。", flush=True)
        return stop

    def _evaluate(self, it: int) -> str:
        ev = self.cfg.evaluation
        pos = verify.all_positions()
        moves, values = decide_all(self._evaluator("average"), pos.boards, ev.simulations, self.mcts_cfg)
        rep, tx, to = verify.full_check(moves, values)
        self.tb.add_scalar("grade/mcts_optimal", rep.optimal_rate, it)
        self.tb.add_scalar("eval/losses_in_all_lines", tx.losses + to.losses, it)

        # ランダム相手に勝ち切れるか（無敗検証は負けないことしか見ないので、こちらで勝ち切る力を見る）
        agent = MCTSAgent("net", ev.simulations, self.cfg.mcts.c_puct, self.cfg.mcts.fpu_reduction)
        rnd = RandomPlayer(self.cfg.seed)
        res = run_games(lambda i: (agent, rnd, (), 1) if i % 2 == 0 else (rnd, agent, (), -1),
                        ev.games, {"net": self._evaluator("average")})
        wins = sum(r.result_cross * r.tag > 0 for r in res)
        losses = sum(r.result_cross * r.tag < 0 for r in res)
        self.tb.add_scalar("eval/vs_random_win_rate", wins / len(res), it)

        rec = {"run": self.cfg.run_name, "iteration": it, "simulations": ev.simulations,
               "optimal_rate": rep.optimal_rate, "best_rate": rep.best_rate, "value_rate": rep.value_rate,
               "mistakes": len(rep.mistakes), "lines_cross": [tx.wins, tx.draws, tx.losses],
               "lines_nought": [to.wins, to.draws, to.losses],
               "vs_random": [wins, len(res) - wins - losses, losses], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        path = self.cfg.paths.results
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return (f"探索{ev.simulations}回: 正答率 {rep.optimal_rate * 100:.2f}%（誤{len(rep.mistakes)}）"
                f" | 全応手 ×{tx.losses}敗/{tx.lines} ○{to.losses}敗/{to.lines}"
                f" | vs ランダム {wins}勝{len(res) - wins - losses}分{losses}敗")
