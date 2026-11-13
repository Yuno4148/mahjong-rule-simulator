"""結果ごとの表と、局の成績：局の分析モデル（`analysis.py`）の値を、条件計算機の一覧のすべての行に付ける。

- `outcome_table`：点数状況（値）から、局で起こりうる結果（条件計算機の行）ごとに、4人それぞれの最終順位の確率
  （1〜4位）と成績の見込みを出す。対局が終わらない行は、結果の後の点数状況をモデルにまとめて1回で通す。
  対局が終わる行は、モデルに通さず、行の最終順位と成績の式（`payoff_from_values`）で確定の値にする
  （最終順位の確率は、その順位が1）。
- `outlook`：いまの点数状況の、同じ見込み（局の始まりに使う）。
- `round_gain`：局の成績。局の終わりの値（次の局の始まりの見込み。対局が終わったときは確定の値）から、
  局の始まりの見込みを引く。4人の合計は0になり、1つの対局の合計は「最終の成績 − 最初の局の始まりの見込み」になる。

成績の見込みは、天鳳だけ。モデルと計算する場所（device）は、呼ぶ側が渡す。
"""

from __future__ import annotations

import numpy as np
import torch

from riichienv import GameRule
from riichienv import _riichienv as core

from .analysis import GAME_MODES, AnalysisModel, Situation, expected_payoff, features, rank_probs
from .payoff import payoff_from_values


@torch.no_grad()
def _outlook(model: AnalysisModel, sits: list[Situation], rule: str, device) -> tuple[np.ndarray, np.ndarray]:
    """点数状況の並びを1回でモデルに通す。(最終順位の確率 (N, 席, 順位), 成績の見込み (N, 席))"""
    x = torch.from_numpy(np.stack([features(s) for s in sits])).to(device)
    probs = rank_probs(model.to(device).eval().perm_probs(x))
    lengths = [GAME_MODES[s.length] - 1 for s in sits]
    return probs.cpu().numpy().astype(np.float64), expected_payoff(probs.cpu(), lengths, rule).numpy().astype(
        np.float64
    )


def outlook(model, scores, oya, round_wind, honba, sticks, length, rule: str, device="cpu"):
    """いまの点数状況（値。`scores` は4人の持ち点）の、(最終順位の確率 (席, 順位), 成績の見込み (席))。"""
    sit = Situation.from_values(scores, oya, round_wind, honba, sticks, length, GameRule.preset(rule))
    probs, payoff = _outlook(model, [sit], rule, device)
    return probs[0], payoff[0]


def outcome_table(model, scores, oya, round_wind, honba, sticks, length, rule: str, device="cpu") -> dict:
    """結果ごとの表。返すもの：`conditions`（`ai_conditions` の辞書）、`probs`（行, 席, 順位）、`payoff`（行, 席）、
    `fixed`（行ごとに、対局が終わる確定の値か）。"""
    game_rule = GameRule.preset(rule)
    conditions = core.ai_conditions(list(scores), oya, round_wind, honba, sticks, GAME_MODES[length], game_rule)
    table = np.frombuffer(conditions["table"], "<i4").reshape(conditions["rows"], len(conditions["columns"]))
    col = {name: i for i, name in enumerate(conditions["columns"])}
    take = lambda prefix: table[:, [col[f"{prefix}{i}"] for i in range(4)]]  # noqa: E731
    fixed = table[:, col["game_end"]] == 1
    probs = np.zeros((len(table), 4, 4))
    payoff = np.zeros((len(table), 4))
    live = np.flatnonzero(~fixed)
    if len(live):
        sits = [
            Situation.from_values(
                take("score")[i],
                table[i, col["next_oya"]],
                table[i, col["next_round_wind"]],
                table[i, col["next_honba"]],
                table[i, col["next_sticks"]],
                length,
                game_rule,
            )
            for i in live
        ]
        probs[live], payoff[live] = _outlook(model, sits, rule, device)
    end_points = np.frombuffer(conditions["end_points"], "<f8").reshape(-1, 4)
    for i in np.flatnonzero(fixed):
        ranks = take("end_rank")[i]
        probs[i, np.arange(4), ranks - 1] = 1.0
        payoff[i] = payoff_from_values(ranks.tolist(), end_points[i].tolist(), rule, length)
    return {"conditions": conditions, "probs": probs, "payoff": payoff, "fixed": fixed}


def round_gain(start, end) -> np.ndarray:
    """局の成績（4人）：局の終わりの値 − 局の始まりの見込み。"""
    return np.asarray(end, np.float64) - np.asarray(start, np.float64)
