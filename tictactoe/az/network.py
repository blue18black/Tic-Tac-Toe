"""AlphaZero 用の小さな ResNet と、バッチ推論を行う Evaluator。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import N_ACTIONS, N_PLANES, encode, untransform_policy


class ResBlock(nn.Module):
    """conv-bn-relu-conv-bn + スキップ接続。"""

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    """入力 [B, 3, 3, 3] → (方策ロジット [B, 9], 価値 [B] ∈ [-1, 1]（手番視点）)。"""

    def __init__(self, blocks: int = 4, channels: int = 64):
        super().__init__()
        self.arch = {"blocks": blocks, "channels": channels}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # 方策ヘッド
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * 9, N_ACTIONS)
        # 価値ヘッド
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.body(self.stem(x))
        p = self.p_fc(self.p_conv(h).flatten(1))
        v = torch.tanh(self.v_fc(self.v_conv(h).flatten(1))).squeeze(1)
        return p, v


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' なら CUDA があれば GPU、無ければ CPU。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_model(model: AZNet, path: str, **extra) -> None:
    torch.save({"arch": model.arch, "model": model.state_dict(), **extra}, path)


def load_model(path: str, device="cpu") -> AZNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = AZNet(**ck["arch"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class Evaluator:
    """(P, O) の配列をまとめて推論し、合法手に限った事前確率と価値を返す。

    symmetry:
      "average" … 8 通りの対称変換すべてで推論して平均する（決定的。対局・検証用の既定）
      "random"  … 局面ごとにランダムな変換を 1 つ掛ける（自己対局用。速い）
      "none"    … 変換しない
    """

    def __init__(self, model: AZNet, device=None, symmetry: str = "average", seed=None):
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device).eval()
        if symmetry not in ("average", "random", "none"):
            raise ValueError(f"symmetry が不正です: {symmetry}")
        self.symmetry = symmetry
        self.rng = np.random.default_rng(seed)
        self.n_evals = 0

    @torch.inference_mode()
    def _forward(self, planes: np.ndarray):
        p, v = self.model(torch.from_numpy(planes).to(self.device))
        return p.float().cpu().numpy(), v.float().cpu().numpy()

    def evaluate(self, Ps, Os):
        """戻り値: priors[B, 9]（非合法手は 0、合計 1）, values[B]（手番視点）。"""
        Ps = np.asarray(Ps, dtype=np.int64)
        Os = np.asarray(Os, dtype=np.int64)
        n = len(Ps)
        _, mask = encode(Ps, Os)
        if self.symmetry == "average":  # 変換 k の n 局面ずつを縦に並べる
            syms = np.repeat(np.arange(8), n)
            Ps, Os, mask = np.tile(Ps, 8), np.tile(Os, 8), np.tile(mask, (8, 1))
        elif self.symmetry == "random":
            syms = self.rng.integers(0, 8, n)
        else:
            syms = np.zeros(n, dtype=np.int64)
        planes, _ = encode(Ps, Os, syms)
        logits_t, v = self._forward(planes)
        logits = untransform_policy(logits_t, syms)
        logits = np.where(mask, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        pri = np.exp(logits)
        pri /= pri.sum(axis=1, keepdims=True)
        if self.symmetry == "average":
            pri = pri.reshape(8, n, N_ACTIONS).mean(0)
            v = v.reshape(8, n).mean(0)
        self.n_evals += n
        return pri.astype(np.float32), v.astype(np.float32)


class UniformEvaluator:
    """NN なし: 合法手に一様な事前確率、価値 0（テストやデバッグ用）。"""

    def __init__(self):
        self.n_evals = 0

    def evaluate(self, Ps, Os):
        _, mask = encode(Ps, Os)
        pri = mask.astype(np.float32)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += len(Ps)
        return pri, np.zeros(len(Ps), dtype=np.float32)
