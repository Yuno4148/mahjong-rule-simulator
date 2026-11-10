"""本体（Rust）が返すトークンを、学習で使う形（numpy の配列）にする。

PyTorch には依存しない（numpy だけ）。トークンの並びと次元は本体の
`riichienv-core/src/ai/tokens.rs` と同じで、ここでは学習の側で必要な位置だけを定数にする。

正規化：本体は、局の供託・本場と各者の持ち点（開始点との差）を生の値で返す。
これらは、全ツッパの機械どうしの対局から測った値（`normalize.py`）で割る。
残りの親番の数や副露の数は小さな範囲に収まるので、そのまま入れる。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

ROUND_DIM = 49
PLAYER_DIM = 17
DISCARD_DIM = 239
CALL_DIM = 282
KAN_DIM = 224

# 局のトークンの中の、供託と本場の位置（残りの局の数8・場風4の次）。
ROUND_STICKS = 12
ROUND_HONBA = 13
# 各者のトークンの中の、位置。
PLAYER_SCORE = 0
PLAYER_RIICHI = 10
# 切る候補のトークンの中の、リーチ可能のフラグの位置（切る牌の印36 + 手の形114 + ドラの枚数1）。
DISCARD_RIICHI_POSSIBLE = 36 + 114 + 1
# 切る候補・鳴きの候補のトークンの中の、危険度の事実（下家・対面・上家 × 5種類の待ち）の範囲。
DANGER = slice(224, 239)


@dataclass
class Normalizer:
    """生の値を割る大きさ。`stats` には、測ったときの平均・標準偏差などを記録として残す。"""

    riichi_sticks: float = 1.0
    honba: float = 1.0
    score: float = 10000.0
    stats: dict[str, Any] = field(default_factory=dict)

    def apply(self, round_token: np.ndarray, players: np.ndarray) -> None:
        """局のトークンと各者のトークン（どちらも写し）を、その場で正規化する。"""
        round_token[ROUND_STICKS] /= self.riichi_sticks
        round_token[ROUND_HONBA] /= self.honba
        players[:, PLAYER_SCORE] /= self.score

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Normalizer:
        return cls(**data)

    @classmethod
    def load(cls, path: str) -> Normalizer:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())


def _floats(data: bytes, width: int) -> np.ndarray:
    """リトルエンディアンの float32 のバイト列を、(n, width) の配列（写し）にする。"""
    return np.frombuffer(data, dtype="<f4").astype(np.float32).reshape(-1, width)


class ObsRec:
    """1つの観測から作ったトークン一式（正規化済み）。同じ観測の中の複数の判断で使い回す。"""

    __slots__ = ("round", "players", "discard", "call", "kan")

    def __init__(self, round_: np.ndarray, players: np.ndarray, discard: np.ndarray, call: np.ndarray, kan: np.ndarray):
        self.round = round_  # (49,)
        self.players = players  # (4, 17)：自分・下家・対面・上家
        self.discard = discard  # (n, 239)
        self.call = call  # (n, 282)
        self.kan = kan  # (n, 224)

    @classmethod
    def from_tokens(cls, tokens: dict[str, Any], normalizer: Normalizer) -> ObsRec:
        """`RiichiEnv.ai_tokens` の返り値から作る。"""
        round_ = _floats(tokens["round"], ROUND_DIM)[0]
        players = _floats(tokens["players"], PLAYER_DIM)
        normalizer.apply(round_, players)
        return cls(
            round_,
            players,
            _floats(tokens["discard_tokens"], DISCARD_DIM),
            _floats(tokens["call_tokens"], CALL_DIM),
            _floats(tokens["kan_tokens"], KAN_DIM),
        )

    def opponent_riichi(self) -> bool:
        """自分以外にリーチしている人がいるか。"""
        return bool((self.players[1:, PLAYER_RIICHI] > 0.5).any())


# ---- 最終的なポイントの予測（段階2）の入力 ----

OUTCOME_DIM = 22  # 残りの局数8 + 場風4 + 供託と本場2 + 4人 × (持ち点と親の印)2


@dataclass
class KyokuStart:
    """局の始まりの時点の、場の状況（正規化の前の生の値）。席は絶対の席の番号で持つ。"""

    remaining: int  # 残りの局数（この局より後に続く局の数。1局だけの対局とオーラス・延長は0）
    wind: int  # 場風（0東 1南 2西）
    honba: int
    sticks: int  # 供託の本数
    scores: list[int]  # 4人の持ち点（開始点との差）
    oya: int


def remaining_kyokus(game_mode: str, wind: int, oya: int) -> int:
    """この局より後に続く局の数。本体の `future_dealers` と同じ数え方。"""
    total = 8 if "half" in game_mode else 4 if "east" in game_mode else 0
    return max(0, total - 1 - (wind * 4 + oya)) if total else 0


def outcome_features(start: KyokuStart, me: int, normalizer: Normalizer) -> np.ndarray:
    """`me` の席から見た入力（OUTCOME_DIM）。4人は自分・下家・対面・上家の順に並べる。

    持ち点は開始点との差を、トークンと同じ正規化の値（測った標準偏差）で割る。
    """
    f = np.zeros(OUTCOME_DIM, dtype=np.float32)
    f[min(start.remaining, 7)] = 1.0
    f[8 + start.wind % 4] = 1.0
    f[12] = start.sticks / normalizer.riichi_sticks
    f[13] = start.honba / normalizer.honba
    for rel in range(4):
        seat = (me + rel) % 4
        f[14 + rel * 2] = start.scores[seat] / normalizer.score
        f[15 + rel * 2] = 1.0 if seat == start.oya else 0.0
    return f
