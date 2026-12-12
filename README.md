# Tic-Tac-Toe

まるばつ（三目並べ）の最強 AI を機械学習（AlphaZero 方式）で作るプロジェクト。進め方は [Othello](../Othello) と同じ。

まるばつは到達できる局面が 5,478 しかないので、全局面を読み切る**完全読み**で正解が分かる。
完全読みは学習には使わず**採点役**にして、自己対局だけで学習したモデルが

1. 終局でない全 4,520 局面で、勝敗を落とさない手（最善手）を選べるか
2. ×・○ のどちらを持っても、相手のあらゆる打ち方に一度も負けないか

を全数で確かめる。1 が 100% なら 2 も必ず無敗で、相手のミスも一度も見逃さない（勝てる局面は必ず勝ち切る）。
これを**探索なし（ネットワークの直感だけ）**でも満たすことを「最強」の目標にする（探索ありなら未学習のネットでも正答率 98% 程度出るため）。

## セットアップ（Windows / PowerShell）

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU 版で十分
pip install -r requirements.txt
pytest
```

## ブラウザで対戦する

```powershell
.venv\Scripts\python scripts\play.py
```

ブラウザが自動で開く（この PC からだけ開ける。ポートは 5001）。終了は Ctrl+C。先に学習済みモデル `checkpoints/az4x64/best.pt` が必要。

| 強さ | 内容 |
|---|---|
| 入門 | ランダム |
| 初級 | ミニマックス 深さ 2（勝てる手は打ち、負けそうなら防ぐ。両取りは見抜けない） |
| 中級 | 学習済みモデルの方策から確率的に選ぶ（読まない） |
| 上級 | 学習済みモデルの方策で最も確率の高い手（読まない） |
| 最強 | 同 + 1 手 800 シミュレーション |

「ヒント」で各マスに打った場合の完全読みの結果（勝ち・引き分け・負け）と AI の確率が出る。形勢欄には AI の判断と完全読みの結果を並べて表示する。

## ディレクトリ構成

```
config.yaml        学習設定
tictactoe/
  board.py         盤面（9bit × 2、対称変換、勝敗判定、文字列入出力）
  solver.py        完全読み（全局面をメモ化。採点役）
  players.py       共通インターフェース Player.select_move(board) -> int（ランダム・ミニマックス・完全読み）
  match.py         N 局対戦・勝敗集計
  verify.py        全局面の正答率・全応手の無敗検証
  web.py           ブラウザ対戦画面のサーバー（Flask）
  az/              AlphaZero
    encode.py        入力プレーン・対称変換
    network.py       ResNet と、バッチ推論 Evaluator（8 通りの対称変換の平均）
    mcts.py          PUCT MCTS（複数局面をまとめて探索する search_many）
    games.py         複数局を同時に進めてバッチ推論する対局ランナー
    replay_buffer.py リプレイバッファ
    trainer.py       学習ループ
    player.py        学習済みモデルの Player
web/index.html     ブラウザ対戦画面
scripts/           play.py, train.py, evaluate.py, arena.py
tests/             pytest
```

## 盤面表現

- `P` = 手番側の印、`O` = 相手の印（常に手番視点の 9bit 整数 2 つ）
- マス番号 `sq = row * 3 + col`（a1=0, c1=2, a3=6, c3=8）
- `Board` はイミュータブル。`board.play(sq)` が新しい盤面を返す

```python
from tictactoe import Board, solver, str_to_sq, sq_to_str
b = Board().play(str_to_sq("a1"))
print(b)                                              # * は合法手
print([sq_to_str(m) for m in solver.optimal_moves(b)])  # ['b2']（角に打たれたら中央以外は負け）
```

## AI 同士の対戦

```powershell
python scripts/arena.py perfect random --games 200
```

先後を入れ替えて 2 局ずつ打つ（`--opening-plies 2` で序盤をランダムにする）。プレイヤー指定は次のとおり。

| 指定 | 内容 |
|---|---|
| `random` | ランダム |
| `mm:2` | ミニマックス 深さ 2 |
| `perfect` | 完全読み（最短で勝ち、最長で粘る。同点の手からはランダム） |
| `az:checkpoints/az4x64/best.pt@200` | 学習済みモデル（1 手 200 シミュレーション） |
| `az:checkpoints/az4x64/best.pt@0` | 学習済みモデルの方策だけ（読まない） |

## AlphaZero の学習

```powershell
python scripts/train.py              # 新規に開始（設定は config.yaml）
python scripts/train.py --resume     # 続きから（Ctrl+C で中断してよい）
tensorboard --logdir runs            # 損失・正答率のグラフ
```

Othello との違い:

- 強いモデル同士はすべて引き分けになり、新旧対戦（ゲーティング）では強さを比べられない。
  そこで毎イテレーション、**方策ネットワークだけで全局面を採点**し、正答率が最も高いモデルを `best.pt` にする
- 自己対局は 0〜7 手をランダムに打った局面からも始める。強い者同士では「相手が悪手を打った後の局面」がほとんど出てこず、
  最初の試行（0〜4 手）では両取りで勝てる局面を見逃すなど 20 局面ほど間違いが残ったため
- 方策ネットワークだけで全局面正解が `stop_when_perfect` 回続いたら自動で終了する
- 小さいので 1 プロセス・CPU で動かす（1 イテレーション約 10 秒）

## 強さの評価

```powershell
python scripts/evaluate.py checkpoints/az4x64/best.pt                      # 探索なし・探索 200 回
python scripts/evaluate.py checkpoints/az4x64/iter_000*.pt --sims 0 --opponents   # 学習途中のモデルを比べる
```

全局面の正答率・間違えた局面の例・全応手の無敗検証・ランダム / ミニマックス / 完全読みとの対戦を表示し、`results/evaluate.jsonl` に追記する。

### 結果（az4x64、CPU で 33 イテレーション・約 5 分）

`best.pt`（23 イテレーション目）を `evaluate.py --sims 0 800 --games 1000` で調べた結果:

| | 探索なし（方策ネットワークだけ） | 探索 800 回 |
|---|---|---|
| 全 4,520 局面の正答率 | **100%**（間違い 0） | **100%** |
| 最短勝ち・最長負けまで一致 | 99.47% | 99.47% |
| 勝敗予測の正答率 | 98.85% | 100% |
| ×で相手の全 97 通りの打ち方と | 93勝 4分 **0敗** | 93勝 4分 **0敗** |
| ○で相手の全 457 通りの打ち方と | 378勝 79分 **0敗** | 378勝 79分 **0敗** |
| vs ランダム（1000 局） | 951勝 49分 0敗 | 949勝 51分 0敗 |
| vs ミニマックス深さ 2 | 469勝 531分 0敗 | 468勝 532分 0敗 |
| vs 完全読み | 0勝 1000分 0敗 | 0勝 1000分 0敗 |

勝敗の意味では完全読みと同じ強さ（どの局面でも勝敗を落とさない）。ただ、勝ち方が最短でない局面が 0.5% ほどある（勝ちは逃さない）。

## 進捗

- [x] フェーズ1: 盤面エンジン・完全読み
- [x] フェーズ2: ランダム・ミニマックス・arena
- [x] フェーズ3: AlphaZero 学習
- [x] フェーズ4: 完全読みとの照合（全局面の正答率・全応手の無敗検証）
- [x] フェーズ5: ブラウザ対戦画面
