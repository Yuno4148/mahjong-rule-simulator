"""成績の式：対局が終わったときの4人の点数から、4人それぞれの成績を決める。

対局AIの中で「最終的な成績」を出す所（局の成績・評価・目標の判定・対局の記録）は、すべてこの関数を通す。
式の名前と版（`payoff_name`）は、記録・保存した重み・評価と目標の判定の記録に残す。

- `tenhou`：段位戦のポイント（十段・鳳凰卓）。順位だけで決まり、素点は数えない。順位は本体の `ranks()`。
- `renmei`・`saikouisen`・`kyoukai`・`wrc`：本体の `points()`（素点と順位点）。
- `mjsoul`：未定。呼ばれたら誤りで止める。
- 1局だけの対局には、成績の式がない。表は、対局の長さ（東風戦・半荘戦）で引く（場風では引かない）。
"""

from __future__ import annotations

# 順位（1位から4位）ごとのポイント。
TENHOU_TABLE = {"east": (60.0, 30.0, 0.0, -120.0), "half": (90.0, 45.0, 0.0, -180.0)}
TENHOU_NAME = "tenhou-dan10-houou/1"
CORE_NAME = "core-points/1"
CORE_RULES = ("renmei", "saikouisen", "kyoukai", "wrc")


def payoff_name(rule: str) -> str:
    """ルール（プリセットの名前）の成績の式の、名前と版。"""
    if rule == "tenhou":
        return TENHOU_NAME
    if rule in CORE_RULES:
        return CORE_NAME
    raise ValueError(f"ルール {rule!r} の成績の式は決まっていない")


def game_length(game_mode: str) -> str:
    """対局の長さ：east か half。1局だけの対局は、成績の式がないので誤りで止める。"""
    for length in ("east", "half"):
        if length in game_mode:
            return length
    raise ValueError(f"対局の長さ {game_mode!r} には成績の式がない（東風戦・半荘戦だけ）")


def is_multi(game_mode: str) -> bool:
    """東風戦・半荘戦か（成績の式がある対局の長さか）。"""
    return "east" in game_mode or "half" in game_mode


def payoff_from_values(ranks, points, rule: str, game_mode: str) -> list[float]:
    """終わった対局の、4人（絶対の席の順）の最終順位（本体の `ranks()`）と `points()` の値から、成績を計算する。"""
    name = payoff_name(rule)
    length = game_length(game_mode)
    if name == TENHOU_NAME:
        table = TENHOU_TABLE[length]
        return [table[rank - 1] for rank in ranks]
    return [float(p) for p in points]


def payoff(env, rule: str, game_mode: str) -> list[float]:
    """終わった対局 `env` の、4人（絶対の席の順）の成績。"""
    return payoff_from_values(env.ranks(), env.points() if payoff_name(rule) != TENHOU_NAME else (), rule, game_mode)
