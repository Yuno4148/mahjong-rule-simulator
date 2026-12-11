"""一人麻雀の評価モデルの網（設計書9章「本番のモデルの再設計・第2版」の、速度評価モデルと打点評価モデル）。

- `SoloNet`：候補ごとに、評価の値を1つ出す。値は、一人麻雀の結果の値（solo.py の `Trial.value`）の見込み。
  速度の狙いは0〜1、打点の狙いは −1〜1（届かない和了を選ぶと −1）。出力はロジットで、シグモイドに通した0〜1を、
  狙いごとの幅に引き伸ばす（`to_value`・`to_unit`）。
- 速度評価モデルは、狙いの入力を持たない（`aims=0`）。打点評価モデルは、狙い（3900以上・7700以上・跳満以上）を、
  候補のトークンに印として足す（`aims=3`）。
- 打点評価モデルには、候補ごとに、どの区分まで届くかの印も足す（`REACH_DIM`。solo.py の `reach_marks`）。
  「その形のままで届く区分」と「リーチ込みで届く区分」のそれぞれについて、5つの区分ごとの「この区分以上に届く」。
  報酬を決める判別の材料を、報酬の判定と同じ計算から作って見せる。狙いとの比べは、網が自分でする。
- 入力は、自分の手に関する事実だけ。相手が関わるまとまり（危険、当たりうる形の数、払い、点数状況など）は、0にして
  渡さない（`SOLO_DROP`）。捨て牌のトークンは使わない（見えている枚数は、牌の種類のトークンに入っている）。
- `SoloBrain`：2つの網をまとめたもの。狙いの番号（solo.py の `AIMS`）で、どちらの網に通すかを決める。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from . import solo
from .inputs import Scene, batch, fill, without
from .nets import Encoder

# 相手が関わる、または点数状況のまとまり（評価モデルには渡さない）
SOLO_DROP = frozenset(
    {
        "round.situation",
        "players.conditions",
        "kinds.danger",
        "kinds.hard_shape",
        "kinds.harai",
        "cand.danger",
        "cand.safe",
        "cand.combos",
        "cand.riichi_conditions",
    }
)
POINT_AIMS = 3  # 打点評価モデルの狙いの数（3900以上、7700以上、跳満以上）
# 打点評価モデルの候補に足す、届く区分の印の数：（その形のままで届く、リーチ込みで届く）× 区分ごとの
# 「この区分以上に届く」（3900未満、3900以上、7700以上、跳満、倍満以上）
REACH_DIM = 2 * solo.N_CLASSES


def to_value(unit, aim: int):
    """シグモイドの出力（0〜1）を、狙い `aim` の値の幅（速度は0〜1、打点は −1〜1）に引き伸ばす。"""
    low = solo.value_low(aim)
    return low + (1 - low) * unit


def to_unit(value: float, aim: int) -> float:
    """狙い `aim` の結果の値を、0〜1 に縮める（`to_value` の逆。損失の正解に使う）。"""
    low = solo.value_low(aim)
    return (value - low) / (1 - low)


ODDS = 2  # 候補ごとの確率の出力：狙いを満たして和了する確率、流局のときにテンパイしている確率


class SoloNet(nn.Module):
    """候補ごとの、評価の値と、和了の役・ドラの印と、和了の最終形の印と、確率の出力（どれもロジット）。`aims` が
    0でなければ、狙いの印（one-hot）を候補に足す。

    役・ドラの印（solo.py の `FORM_NAMES`）と、最終形の印（solo.py の `win_shape`）は、「この候補を選んだら、
    その役・その手で（狙いを満たして）和了る」見込み。和了れなかった試行は、どの印も0として学ぶ。

    確率の出力（`odds`。打牌選択モデルの報酬関数に使う）：
    - 0：この候補を切ったあと、狙いを守って打ったときに、狙いを満たして和了する確率（純粋な確率。速さや、流局の
      ときの形を混ぜない）。
    - 1：この候補を切ったあと、狙いを守って打って流局したときに、テンパイしている確率。打牌選択モデルが使うのは、
      速度評価モデルのものだけ（流局したときのテンパイの確率は、狙いに関係なく1つ）。
    評価の値（`head`）は、手牌価値モデル自身が一人麻雀の打ち方を学ぶための値で、確率の出力とは別に持つ。"""

    USE = ("round", "players", "melds", "kinds", "cand")

    def __init__(self, aims: int = 0, width: int = 128, layers: int = 3):
        super().__init__()
        self.aims = aims
        self.enc = Encoder({"cand": aims + REACH_DIM if aims else 0}, width, layers)
        self.head = nn.Linear(width, 1)
        self.form = nn.Linear(width, len(solo.FORM_NAMES))
        self.shape = nn.Linear(width, solo.SHAPE_DIM)
        self.odds = nn.Linear(width, ODDS)

    def forward(
        self, x: dict[str, Tensor], aim: Tensor | None = None, reach: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """`x` は `inputs.batch` の辞書。`aim`（B,）は、狙いの番号（0〜aims−1）。`reach`（B, C, 2）は、候補ごとの
        届く区分（`reach_of`。渡さなければ、どの候補も、どの区分にも届かない扱い）。

        候補ごとの、値のロジット（B, C）と、役・ドラの印のロジット（B, C, 印の数）と、最終形の印のロジット
        （B, C, 印の数）と、確率の出力のロジット（B, C, ODDS）を返す。"""
        x = without(x, SOLO_DROP)
        if self.aims:
            cand = x["cand"]
            flag = torch.nn.functional.one_hot(aim, self.aims).to(cand.dtype)
            if reach is None:
                marks = cand.new_zeros(*cand.shape[:2], REACH_DIM)
            else:  # (B, C, 2, 区分)：「この区分以上に届く」
                marks = (reach.unsqueeze(-1) >= torch.arange(solo.N_CLASSES, device=reach.device)).flatten(2)
            x["cand"] = torch.cat([cand, flag.unsqueeze(1).expand(-1, cand.shape[1], -1), marks.to(cand.dtype)], -1)
        h = self.enc(x, self.USE)["cand"]
        value = self.head(h).squeeze(-1).masked_fill(~x["cand_mask"], -1e9)
        return value, self.form(h), self.shape(h), self.odds(h)


def reach_of(scenes: list[Scene], width: int, device) -> Tensor:
    """場面の並びの、候補ごとの届く区分（N, `width`, 2）。場面に付いていなければ、−1（どの区分にも届かない扱い）。"""
    out = np.full((len(scenes), width, 2), -1, dtype=np.int8)
    for i, s in enumerate(scenes):
        if s.reach is not None:
            out[i, : s.n_cands] = s.reach
    return torch.from_numpy(out).to(device)


def widen(state: dict[str, Tensor], like: dict[str, Tensor]) -> list[str]:
    """残してある網の重み `state` のうち、今の網 `like` より入力の列が少ない全結合に、0の列を足す（入力を足す前の
    網を、続きから学ばせるため。足した入力は、学ぶまで、出力を変えない）。広げた重みの名前を返す。"""
    names = []
    for name, v in state.items():
        w = like.get(name)
        if w is not None and v.ndim == 2 and w.ndim == 2 and v.shape[0] == w.shape[0] and v.shape[1] < w.shape[1]:
            state[name] = torch.cat([v, v.new_zeros(v.shape[0], w.shape[1] - v.shape[1])], 1)
            names.append(name)
    return names


class SoloBrain(nn.Module):
    """速度評価モデルと打点評価モデル。"""

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.speed = SoloNet(0, width, layers)
        self.points = SoloNet(POINT_AIMS, width, layers)
        self.width, self.layers = width, layers

    def outputs(self, scenes: list[Scene], aims: list[int], device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """場面と狙い（solo.py の `AIMS` の番号。0＝速度）の並びの、候補ごとの、値のロジット（N, C）と、
        役・ドラの印のロジット（N, C, 印の数）と、最終形の印のロジット（N, C, 印の数）と、確率の出力のロジット
        （N, C, ODDS）。

        同じ網に通すものだけを渡す（速度だけ、または打点だけ）。"""
        x = batch(scenes, device)
        if aims[0] == 0:
            return self.speed(x)
        aim = torch.tensor([a - 1 for a in aims], device=device)
        return self.points(x, aim, reach_of(scenes, x["cand"].shape[1], device))

    @torch.no_grad()
    def values(self, scenes: list[Scene], aims: list[int], device) -> list[np.ndarray]:
        """場面ごとの、候補ごとの評価の値（速度は0〜1、打点は −1〜1）。速度と打点が混ざっていてよい。"""
        out: list[np.ndarray | None] = [None] * len(scenes)
        for speed in (True, False):
            idx = [i for i, a in enumerate(aims) if (a == 0) == speed]
            if not idx:
                continue
            n = len(idx)
            sc = fill([scenes[i] for i in idx], device)  # MPS では束を段に詰める。足した行の答えは捨てる
            am = fill([aims[i] for i in idx], device)
            v = torch.sigmoid(self.outputs(sc, am, device)[0]).float().cpu().numpy()
            for j, i in enumerate(idx[:n]):
                out[i] = to_value(v[j, : scenes[i].n_cands], aims[i])
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def forms(self, scenes: list[Scene], aim: int, device) -> list[np.ndarray]:
        """場面ごとの、候補ごとの、役・ドラの印の見込み（候補の数, 印の数。0〜1）。狙いは、どの場面も `aim`。"""
        f = torch.sigmoid(self.outputs(scenes, [aim] * len(scenes), device)[1]).float().cpu().numpy()
        return [f[i, : s.n_cands] for i, s in enumerate(scenes)]


@torch.no_grad()
def probe(net: SoloNet, scenes: list[Scene], aims: list[int], device) -> dict:
    """網 `net` に場面 `scenes`（狙い `aims`。打点の網なら1〜3）を通して、網の中の様子を測る。網が、どの候補にも
    同じ値を出す形に崩れていないかを見るため（2026-11-19、打点の網が、最後の層の出力が位置によらず同じになる形に
    崩れた）。

    - `spread`：場面ごとの、選べる候補の値の、最大と最小の差の平均（値は、狙いの幅に引き伸ばしたもの）。
    - `ties`：いちばん高い値が、2つ以上の候補でまったく同じになる場面の割合（そうなると、選ぶ候補は並びの順で
      決まる。差が縮みすぎて、計算の細かさを下回ったかどうかを見る）。
    - `head_bias`：値を出す最後の全結合の、ずれ。
    - `layers`：Transformer の層ごとに、`attn`（注意の出力の大きさ）、`ff`（全結合の出力の大きさ）、`spread`（層の
      出力の、トークンの位置ごとの違い：位置についての標準偏差の、幅の向きの平均）、`common`（層の出力の、どの位置でも
      同じ成分の大きさ：位置についての平均の長さ）。大きさは、どれも数の絶対値の平均。場面ごとに、本物のトークン
      だけで測って、場面について平均する。"""
    net.eval()
    x = batch(scenes, device)
    seen: dict[str, Tensor] = {}
    hooks = [
        net.enc.tf.register_forward_pre_hook(
            lambda _m, _a, kw: seen.__setitem__("pad", kw["src_key_padding_mask"]), with_kwargs=True
        )
    ]
    for i, layer in enumerate(net.enc.tf.layers):
        hooks += [
            layer.self_attn.register_forward_hook(lambda _m, _a, o, i=i: seen.__setitem__(f"attn{i}", o[0])),
            layer.linear2.register_forward_hook(lambda _m, _a, o, i=i: seen.__setitem__(f"ff{i}", o)),
            layer.register_forward_hook(lambda _m, _a, o, i=i: seen.__setitem__(f"out{i}", o)),
        ]
    try:
        flag = torch.tensor([a - 1 for a in aims], device=device) if net.aims else None
        logits = net(x, flag, reach_of(scenes, x["cand"].shape[1], device) if net.aims else None)[0]
    finally:
        for h in hooks:
            h.remove()
    real = (~seen["pad"]).T.unsqueeze(-1).float()  # (列, 束, 1)：本物のトークン
    count = real.sum(0)  # (束, 1)

    def size(t: Tensor) -> float:
        return float(((t.abs() * real).sum((0, 2)) / (count.squeeze(-1) * t.shape[-1])).mean())

    layers = []
    for i in range(len(net.enc.tf.layers)):
        out = seen[f"out{i}"].float()
        mean = (out * real).sum(0) / count  # (束, 幅)
        std = (((out - mean) ** 2 * real).sum(0) / count).sqrt()
        layers.append(
            {
                "attn": size(seen[f"attn{i}"].float()),
                "ff": size(seen[f"ff{i}"].float()),
                "spread": float(std.mean()),
                "common": float(mean.norm(dim=-1).mean()),
            }
        )
    low = [solo.value_low(a) for a in aims]
    values = torch.sigmoid(logits.float()).cpu().numpy()
    gaps, ties = [], 0
    for j, s in enumerate(scenes):
        u = values[j, : s.n_cands]
        ties += int((u == u.max()).sum() > 1)
        v = u * (1 - low[j]) + low[j]
        gaps.append(float(v.max() - v.min()))
    return {
        "spread": float(np.mean(gaps)),
        "ties": ties / len(scenes),
        "head_bias": float(net.head.bias),
        "layers": layers,
    }


def load_brain(path: str, device, need_odds: bool = False) -> SoloBrain:
    """保存してある一人麻雀の網（solo_learn.py の solo.pt）を読んで、評価の状態で返す。確率の出力（`odds`）を
    学ばせる前の網なら、確率の出力は学んでいないまま読む。`need_odds` なら、そういう網は読まずに止まる（打牌選択
    モデルの学習には、確率の出力を学ばせ直した手牌価値モデルが要る）。"""
    d = torch.load(path, map_location=device, weights_only=False)
    brain = SoloBrain(d["cfg"]["width"], d["cfg"]["layers"]).to(device)
    missing = [k for k in brain.state_dict() if k not in d["brain"]]
    if not all(".odds." in k for k in missing):
        raise SystemExit(f"残してある手牌価値モデルの形が、今の網と合わない：{missing}")
    if missing and need_odds:
        raise SystemExit("手牌価値モデルが、確率の出力をまだ学んでいない（solo_learn.py で学ばせ直す）")
    brain.load_state_dict(d["brain"], strict=False)
    return brain.eval()
