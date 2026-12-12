"""まるばつ（三目並べ）の盤面。

- マス番号 sq = row * 3 + col（a1=0, c1=2, a3=6, c3=8）。列は a〜c、行は 1〜3
- P = 手番側の印、O = 相手の印（9bit 整数。常に手番視点）
- color は手番の色（CROSS=× が先手、NOUGHT=○ が後手）
- Board はイミュータブル。board.play(sq) が新しい盤面を返す
"""
from __future__ import annotations

CROSS, NOUGHT = 0, 1
COLOR_NAMES = ("×", "○")
FULL = 0x1FF
N_SQUARES = 9

# 縦横斜めの 8 本の列
LINES = tuple(
    sum(1 << sq for sq in line)
    for line in (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # 横
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # 縦
        (0, 4, 8), (2, 4, 6),  # 斜め
    )
)
# WIN[bits] = その印の並びに 3 つ揃った列があるか
WIN = tuple(any(bits & line == line for line in LINES) for bits in range(1 << N_SQUARES))


def _sym_square(sq: int, k: int) -> int:
    """対称変換 k（0..7）でマス sq が移る先。k&3 回 90° 回転し、k&4 なら左右反転する。"""
    r, c = divmod(sq, 3)
    for _ in range(k & 3):
        r, c = c, 2 - r
    if k & 4:
        c = 2 - c
    return r * 3 + c


# SYM_PERM[k][sq] = 対称変換 k を掛けたときマス sq が移る先
SYM_PERM = tuple(tuple(_sym_square(sq, k) for sq in range(N_SQUARES)) for k in range(8))
# SYM_BITS[k][bits] = 印の並び bits に対称変換 k を掛けたもの
SYM_BITS = tuple(
    tuple(sum(1 << SYM_PERM[k][sq] for sq in range(N_SQUARES) if bits >> sq & 1) for bits in range(1 << N_SQUARES))
    for k in range(8)
)


def sq_to_str(sq: int) -> str:
    return "abc"[sq % 3] + str(sq // 3 + 1)


def str_to_sq(s: str) -> int:
    s = s.strip().lower()
    if len(s) != 2 or s[0] not in "abc" or s[1] not in "123":
        raise ValueError(f"マスの表記が不正です: {s!r}（a1〜c3）")
    return (int(s[1]) - 1) * 3 + "abc".index(s[0])


def bits_to_list(bits: int) -> list[int]:
    return [sq for sq in range(N_SQUARES) if bits >> sq & 1]


class Board:
    __slots__ = ("P", "O", "color")

    def __init__(self, P: int = 0, O: int = 0, color: int = CROSS):
        self.P = P
        self.O = O
        self.color = color

    # ---- 状態
    def occupied(self) -> int:
        return self.P | self.O

    def empties(self) -> int:
        return N_SQUARES - self.occupied().bit_count()

    def ply(self) -> int:
        """打たれた手数。"""
        return self.occupied().bit_count()

    def winner(self) -> int | None:
        """3 つ揃えた側の色。まだ誰も揃えていなければ None。"""
        if WIN[self.O]:  # 揃えられるのは直前に打った側だけ
            return 1 - self.color
        if WIN[self.P]:
            return self.color
        return None

    def is_game_over(self) -> bool:
        return WIN[self.O] or WIN[self.P] or self.occupied() == FULL

    def result(self) -> int:
        """終局局面の結果（手番視点 +1 勝ち / 0 引き分け / -1 負け）。"""
        w = self.winner()
        return 0 if w is None else (1 if w == self.color else -1)

    def result_cross(self) -> int:
        """終局局面の結果（× 視点）。"""
        r = self.result()
        return r if self.color == CROSS else -r

    def cross_nought(self) -> tuple[int, int]:
        """(× の並び, ○ の並び)。"""
        return (self.P, self.O) if self.color == CROSS else (self.O, self.P)

    # ---- 着手
    def legal_mask(self) -> int:
        return 0 if self.is_game_over() else FULL & ~self.occupied()

    def legal_moves(self) -> list[int]:
        return bits_to_list(self.legal_mask())

    def is_legal(self, sq: int) -> bool:
        return 0 <= sq < N_SQUARES and bool(self.legal_mask() >> sq & 1)

    def play(self, sq: int) -> Board:
        if not self.is_legal(sq):
            raise ValueError(f"打てない手です: {sq}")
        return Board(self.O, self.P | 1 << sq, 1 - self.color)

    def transform(self, k: int) -> Board:
        """対称変換 k（0..7）を掛けた盤面。"""
        return Board(SYM_BITS[k][self.P], SYM_BITS[k][self.O], self.color)

    def canonical_key(self) -> tuple[int, int]:
        """対称な局面どうしで同じになるキー。"""
        return min((SYM_BITS[k][self.P], SYM_BITS[k][self.O]) for k in range(8))

    # ---- 文字列
    def to_string(self) -> str:
        """9 文字（a1, b1, c1, a2, ... の順に X / O / -）。手番は印の数から決まる。"""
        x, o = self.cross_nought()
        return "".join("X" if x >> sq & 1 else "O" if o >> sq & 1 else "-" for sq in range(N_SQUARES))

    @classmethod
    def from_string(cls, s: str) -> Board:
        s = "".join(s.split()).upper()
        if len(s) != N_SQUARES or set(s) - set("XO-"):
            raise ValueError(f"盤面の文字列が不正です: {s!r}")
        x = sum(1 << i for i, ch in enumerate(s) if ch == "X")
        o = sum(1 << i for i, ch in enumerate(s) if ch == "O")
        nx, no = x.bit_count(), o.bit_count()
        if nx == no:
            return cls(x, o, CROSS)
        if nx == no + 1:
            return cls(o, x, NOUGHT)
        raise ValueError(f"× と ○ の数が合いません: {s!r}")

    def __str__(self) -> str:
        x, o = self.cross_nought()
        legal = self.legal_mask()
        rows = ["  a b c"]
        for r in range(3):
            cells = []
            for c in range(3):
                sq = r * 3 + c
                cells.append("X" if x >> sq & 1 else "O" if o >> sq & 1 else "*" if legal >> sq & 1 else ".")
            rows.append(f"{r + 1} " + " ".join(cells))
        rows.append("終局" if self.is_game_over() else f"手番: {COLOR_NAMES[self.color]}")
        return "\n".join(rows)

    def __repr__(self) -> str:
        return f"Board('{self.to_string()}')"

    def __eq__(self, other) -> bool:
        return isinstance(other, Board) and (self.P, self.O, self.color) == (other.P, other.O, other.color)

    def __hash__(self) -> int:
        return hash((self.P, self.O, self.color))
