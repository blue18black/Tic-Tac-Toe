"""NN 入力プレーンの作成と、8 通りの対称変換によるデータ拡張（numpy でまとめて処理）。

入力プレーン（すべて手番視点, 3x3）:
  0: 自分の印  1: 相手の印  2: 全マス 1（盤端をネットに伝える）
方策は 9 次元（マス番号 0..8）。
"""
import numpy as np

from ..board import FULL, N_SQUARES, SYM_PERM as _SYM_PERM

N_PLANES = 3
N_ACTIONS = N_SQUARES

# SYM_PERM[k, a] = 対称変換 k を適用したとき行動 a が移る先
SYM_PERM = np.array(_SYM_PERM, dtype=np.int64)
# INV_PERM[k, a] = 変換後のマス a に来る、変換前のマス
INV_PERM = np.argsort(SYM_PERM, axis=1)
_SHIFTS = np.arange(N_SQUARES, dtype=np.int64)


def bits_to_planes(bits) -> np.ndarray:
    """9bit 整数の配列 -> [B, 9] の 0/1。"""
    return ((np.asarray(bits, dtype=np.int64)[:, None] >> _SHIFTS) & 1).astype(np.float32)


def encode(Ps, Os, syms=None):
    """(P, O) の配列に対称変換 syms[i] を掛けて、(planes[B,3,3,3], 合法手マスク[B,9]) を返す。

    合法手マスク（空きマス）は変換前の座標。MCTS の葉は終局でないので、空きマス = 合法手。
    """
    Ps = np.asarray(Ps, dtype=np.int64)
    Os = np.asarray(Os, dtype=np.int64)
    n = len(Ps)
    x = np.empty((n, N_PLANES, N_SQUARES), dtype=np.float32)
    x[:, 0] = bits_to_planes(Ps)
    x[:, 1] = bits_to_planes(Os)
    x[:, 2] = 1.0
    mask = bits_to_planes(FULL & ~(Ps | Os)).astype(bool)
    if syms is not None:
        # 変換後のマス a には、変換前のマス INV_PERM[k, a] の値が来る
        x = np.take_along_axis(x, INV_PERM[np.asarray(syms)][:, None, :], axis=2)
    return x.reshape(n, N_PLANES, 3, 3), mask


def transform_policy(pi, syms):
    """方策 pi[B, 9] を対称変換: 戻り値[i, SYM_PERM[k, a]] = pi[i, a]。"""
    out = np.zeros_like(pi)
    np.put_along_axis(out, SYM_PERM[np.asarray(syms)], pi, axis=1)
    return out


def untransform_policy(pi_t, syms):
    """transform_policy の逆: 変換後の座標で出た方策を元の座標に戻す。"""
    return np.take_along_axis(pi_t, SYM_PERM[np.asarray(syms)], axis=1)
