"""学習済みモデルが「最強」かを確かめる。

1. 全 4,520 局面の正答率（完全読みの正解と照合）
2. 全応手の無敗検証（×・○ それぞれで、相手のあらゆる打ち方を全部試す）
3. 他の AI との対戦（ランダムの相手に勝ち切れるか、など）

例:
  python scripts/evaluate.py checkpoints/az4x64/best.pt
  python scripts/evaluate.py checkpoints/az4x64/best.pt --sims 0 50 200 --opponents random perfect
  python scripts/evaluate.py checkpoints/az4x64/iter_000*.pt --sims 0 --opponents   # 学習途中のモデルを比べる
"""
import argparse
import glob
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from tictactoe import sq_to_str, solver, verify  # noqa: E402
from tictactoe.az.games import MCTSAgent, run_games  # noqa: E402
from tictactoe.az.network import Evaluator, load_model, resolve_device  # noqa: E402
from tictactoe.az.player import decide_all  # noqa: E402
from tictactoe.players import make_player  # noqa: E402


def show_mistakes(rep: verify.Report, n: int) -> None:
    for b, m in rep.mistakes[:n]:
        ok = " ".join(sq_to_str(x) for x in solver.optimal_moves(b))
        print(f"      {b.to_string()} の局面で {sq_to_str(m)}（正解: {ok}）")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="学習済みモデルの強さを完全読みの正解で確かめる")
    ap.add_argument("models", nargs="+", help="モデルのパス（ワイルドカード可）")
    ap.add_argument("--sims", type=int, nargs="+", default=[0, 200], help="1 手あたりの探索回数（0 = 方策ネットワークだけ）")
    ap.add_argument("--opponents", nargs="*", default=["random", "mm:2", "perfect"])
    ap.add_argument("--games", type=int, default=1000, help="対戦の局数（先後半々）")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show", type=int, default=5, help="表示する間違いの数")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "evaluate.jsonl"), help="結果を追記するファイル")
    args = ap.parse_args()

    paths = sorted({p for pat in args.models for p in (glob.glob(pat) or [pat])})
    for p in paths:
        if not os.path.isfile(p):
            ap.error(f"モデルがありません: {p}")
    pos = verify.all_positions()
    for path in paths:
        print(path, flush=True)
        ev = Evaluator(load_model(path, resolve_device(args.device)))
        for sims in args.sims:
            t = time.perf_counter()
            moves, values = decide_all(ev, pos.boards, sims)
            rep, tx, to = verify.full_check(moves, values)
            label = "方策ネットワークだけ" if sims == 0 else f"探索{sims}回"
            print(f"  [{label}] {rep.summary()}  [{time.perf_counter() - t:.1f}s]")
            show_mistakes(rep, args.show)
            print(f"    {tx.summary()}\n    {to.summary()}")
            rec = {"model": path, "simulations": sims, "optimal_rate": rep.optimal_rate, "best_rate": rep.best_rate,
                   "value_rate": rep.value_rate, "mistakes": len(rep.mistakes),
                   "lines_cross": [tx.wins, tx.draws, tx.losses], "lines_nought": [to.wins, to.draws, to.losses]}

            # 他の AI との対戦（先後半々）
            agent = MCTSAgent("net", sims)
            for spec in args.opponents:
                opp = make_player(spec)
                res = run_games(lambda i: (agent, opp, (), 1) if i % 2 == 0 else (opp, agent, (), -1),
                                args.games, {"net": ev})
                w = sum(r.result_cross * r.tag > 0 for r in res)
                lo = sum(r.result_cross * r.tag < 0 for r in res)
                print(f"    vs {spec}: {w}勝 {len(res) - w - lo}分 {lo}敗")
                rec[f"vs_{spec}"] = [w, len(res) - w - lo, lo]
            rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
