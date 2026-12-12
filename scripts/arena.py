"""AI 同士を対戦させる（先後を入れ替えて 2 局ずつ）。

例:
  python scripts/arena.py perfect random --games 200
  python scripts/arena.py az:checkpoints/az4x64/best.pt@0 mm:2 --games 200 --opening-plies 2
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from tictactoe import sq_to_str  # noqa: E402
from tictactoe.match import run_match  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="AI 同士の対戦")
    ap.add_argument("a", help="プレイヤー A（例: perfect, mm:2, random, az:path@200）")
    ap.add_argument("b", help="プレイヤー B")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--opening-plies", type=int, default=0, help="序盤をランダムに打つ手数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="結果を JSON Lines で追記するファイル")
    args = ap.parse_args()

    r = run_match(args.a, args.b, args.games, args.opening_plies, args.seed)
    print(r.summary())
    for moves in r.losing_games[:3]:
        print("  A の負け:", " ".join(sq_to_str(m) for m in moves))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({**r.to_dict(), "opening_plies": args.opening_plies, "seed": args.seed,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
