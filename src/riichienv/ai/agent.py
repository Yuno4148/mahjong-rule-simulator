"""本番のモデルの打ち手：5つの網（相手の読み・手の進行・押し引き・行動・価値）をまとめ、判断の場面ごとに決める。

1つの判断の場面の流れ（設計書9章「本番のモデルの再設計」の考える順番）：
1. 局の始まり（とリーチの成立）：結果ごとの表（`outcome_tokens`。条件計算機の行に局の分析モデルの値を付けた
   17のまとまり）を作り、局の間使い回す。
2. 相手を読む：相手の読みの網。各者のトークンと候補のトークンに、読みの値を足す。
3. 自分の手を見る：手の進行の読みの網（候補ごと）。
4. 押し引きを決める：押し引きの網（取りに行くもの、相手ごとの放銃の許容、高打点の下限）。
5. 行動を選ぶ：決定を候補と突き合わせた値（`nets.compare`）を候補に足し、行動の網で候補に点数を付けて選ぶ。

読みの網（相手の読み・手の進行）は、学習の対局の間は固定（勾配を流さない）。押し引き・行動・価値の網は、局の成績から
PPO で学ぶ（`learn.py`）。決定を選ぶ乱数は、局の始まりに1回だけ引いて、その局の間使い回す（`KyokuNoise`）。
場面ごとに見れば、各段が選ばれる確率は方策の確率と同じ。評価では、いちばん確率の高いものを選ぶ。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from . import nets
from .inputs import SITUATION_DROP, Scene, batch, fill, without

PARTS = ("opp", "progress", "push", "action", "value")


def outcome_tokens(table: dict, me: int) -> np.ndarray:
    """結果ごとの表（`round_table.outcome_table` の出力）を、席 `me` から見た17のまとまりのトークンにする。

    まとまりの並びは、自分から見た「誰が（4）× 誰から（4。同じならツモ）」の16通りと、流局。行は点数の段の順で、
    1行の値は、自分の最終順位の確率4、成績の見込み（÷90）、確定か、自分の点数の動き（÷10,000）。
    """
    cond = table["conditions"]
    rows = np.frombuffer(cond["table"], "<i4").reshape(cond["rows"], len(cond["columns"]))
    col = {name: i for i, name in enumerate(cond["columns"])}
    groups = np.frombuffer(cond["groups"], "<i4").reshape(17, 2)
    out = np.zeros((nets.N_GROUPS, nets.GROUP_DIM), np.float32)
    for g in range(17):
        start, n = groups[g]
        if g < 16:
            w, t = divmod(g, 4)
            rel = ((w - me) % 4) * 4 + (t - me) % 4
        else:
            rel = 16
        n = min(int(n), nets.GROUP_ROWS)
        idx = np.arange(start, start + n)
        feat = np.concatenate(
            [
                table["probs"][idx, me],
                table["payoff"][idx, me : me + 1] / 90.0,
                table["fixed"][idx, None].astype(np.float64),
                rows[idx, col[f"delta{me}"], None] / 10000.0,
            ],
            1,
        )
        out[rel, : n * nets.ROW_DIM] = feat.reshape(-1)
        out[rel, -1] = n / nets.GROUP_ROWS
    return out


@dataclass
class KyokuNoise:
    """1つの局の、席1つの決定の乱数（ガンベル分布）。"""

    goal: np.ndarray  # (GOALS,)
    tol: np.ndarray  # (3, TOL)
    floor: np.ndarray  # (FLOOR,)

    @classmethod
    def draw(cls, rng: np.random.Generator) -> KyokuNoise:
        g = lambda *shape: rng.gumbel(size=shape).astype(np.float32)  # noqa: E731
        return cls(g(nets.GOALS), g(3, nets.TOL), g(nets.FLOOR))

    @classmethod
    def zero(cls) -> KyokuNoise:
        return cls(
            np.zeros(nets.GOALS, np.float32), np.zeros((3, nets.TOL), np.float32), np.zeros(nets.FLOOR, np.float32)
        )


class Brain(nn.Module):
    """5つの網をまとめたもの（1つの世代）。"""

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.opp = nets.OpponentNet(width, layers)
        self.progress = nets.ProgressNet(width, layers)
        self.push = nets.PushNet(width, layers)
        self.action = nets.ActionNet(width, layers)
        self.value = nets.ValueNet(width, layers)
        self.width, self.layers = width, layers

    @torch.no_grad()
    def reads(self, x: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict, dict]:
        """読み（相手の読み・手の進行）。読みの値を足した入力 `x2` と、2つの網の出力。勾配は流さない。

        `x2` は、前からの相手の読みの値（`nets.read_inputs`）と、手の進行の読みの出力すべて（候補）を足したもの。
        行動の網はこれを受け取る。押し引きの網と価値の網の入力（相手の読みの出力すべてと、手の進行の読みの出力
        すべて。`nets.push_inputs`）は、`x2["all_reads"]` に入れる（価値の網は、候補のトークンを使わない）。"""
        opp = self.opp(x)
        x1 = nets.read_inputs(x, opp)
        progress = self.progress(x1)
        feats = nets.progress_features(progress)
        xp = nets.push_inputs(x, opp)
        xp["cand"] = torch.cat([xp["cand"], feats], -1)
        x2 = dict(x1)
        x2["cand"] = torch.cat([x1["cand"], feats], -1)
        x2["all_reads"] = xp
        return x2, opp, progress

    def decide_logits(self, x2: dict[str, Tensor]) -> dict[str, Tensor]:
        """押し引きの網の出力（対数の確率に直したもの）。"""
        out = self.push(x2["all_reads"])
        return {k: torch.log_softmax(v, -1) for k, v in out.items()}

    def action_logits(self, x2, opp, progress, goal, tol, floor) -> Tensor:
        """行動の網の、候補ごとの対数の確率。点数状況は外し、決定を候補と突き合わせた値を足す。"""
        xa = without(x2, SITUATION_DROP)
        cmp = nets.compare(x2, opp, progress, goal, tol, floor)
        xa["cand"] = torch.cat([xa["cand"], cmp], -1)
        logits = self.action(xa)
        return torch.log_softmax(logits, -1)

    def value_of(self, x2: dict[str, Tensor]) -> Tensor:
        """局の見込み（相手の読みの出力すべてを足した入力で）。"""
        return self.value(x2["all_reads"])


def to_batch(scenes: list[Scene], groups: list[np.ndarray], device) -> dict[str, Tensor]:
    """場面と結果ごとの表を、網に通すテンソルの辞書にする。"""
    x = batch(scenes, device)
    x["groups"] = torch.from_numpy(np.stack(groups)).to(device)
    return x


@dataclass
class Choice:
    """1つの判断の場面で選んだもの。"""

    goal: int
    tol: np.ndarray  # (3,)
    floor: int
    action: int
    logp_decide: float  # 決定の確率の対数（goal・tol 3つ・floor の和）
    logp_action: float
    value: float


@torch.no_grad()
def choose(brain: Brain, scenes, groups, noises: list[KyokuNoise], device, greedy: bool) -> list[Choice]:
    """場面の並びについて、決定と行動を選ぶ。`noises` は場面ごとの局の乱数（評価では使わない）。"""
    n = len(scenes)  # MPS では束を段に詰める（inputs.fill）。足した行の答えは捨てる
    scenes, groups, noises = (fill(list(v), device) if v is not None else v for v in (scenes, groups, noises))
    x = to_batch(scenes, groups, device)
    x2, opp, progress = brain.reads(x)
    d = brain.decide_logits(x2)
    if greedy:
        goal = d["goal"].argmax(-1)
        tol = d["tol"].argmax(-1)
        floor = d["floor"].argmax(-1)
    else:
        ng = torch.from_numpy(np.stack([n.goal for n in noises])).to(device)
        nt = torch.from_numpy(np.stack([n.tol for n in noises])).to(device)
        nf = torch.from_numpy(np.stack([n.floor for n in noises])).to(device)
        goal = (d["goal"] + ng).argmax(-1)
        tol = (d["tol"] + nt).argmax(-1)
        floor = (d["floor"] + nf).argmax(-1)
    lp_decide = (
        d["goal"].gather(-1, goal[:, None])[:, 0]
        + d["tol"].gather(-1, tol[..., None])[..., 0].sum(-1)
        + d["floor"].gather(-1, floor[:, None])[:, 0]
    )
    la = brain.action_logits(x2, opp, progress, goal, tol, floor)
    if greedy:
        action = la.argmax(-1)
    else:
        action = torch.multinomial(la.exp(), 1)[:, 0]
    lp_action = la.gather(-1, action[:, None])[:, 0]
    value = brain.value_of(x2)
    out = []
    for i in range(n):
        out.append(
            Choice(
                int(goal[i]),
                tol[i].cpu().numpy(),
                int(floor[i]),
                int(action[i]),
                float(lp_decide[i]),
                float(lp_action[i]),
                float(value[i]),
            )
        )
    return out
