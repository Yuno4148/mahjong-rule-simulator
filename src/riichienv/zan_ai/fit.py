"""ザンルールの対局AIの学ばせ方（docs/sanma_zan_ai_design.md 4.1・5.8）。

ネットが出す数は、チップの枚数 ÷ 30。データ1件（1つの判断）ごとに、値を測った候補の間で、「ネットが出す数の差」が
「教える値の差」に合うように学ぶ。
"""

from __future__ import annotations

import torch
from torch import Tensor

from .model import DIRECT, _is

SCALE = 30.0  # チップの枚数を割る数（設計書 4.1）
LAMBDA_DISCARD = 0.01  # 度合い：攻められていないときの打牌（序盤・中盤・終盤）のデータ
LAMBDA_OTHER = 0.02  # 度合い：そのほかの種類のデータ
FLOOR = 0.05  # 一様な重みでの分散に掛ける数


def gain(t: int, r: float = 0.0) -> float:
    """反復 t の、実測の割合 K（設計書 5.8）。r は、運の分を引いた効き目（1つ前の反復で測った値。なければ 0）。"""
    k = 0.9 * (1 + max(0, t - 1) / 4) ** (-2 / 3)
    return k / (k + (1 - k) * (1 - r))


def teaching(frozen: Tensor, measured_value: Tensor, k: float) -> Tensor:
    """教える値 ＝（1 − K）× 学習を始める前のネットが出す数 ＋ K × 実測値（どちらも、チップの枚数 ÷ 30）。"""
    return (1 - k) * frozen + k * measured_value


def loss(s: Tensor, teach: Tensor, measured: Tensor, lam: Tensor, k: float, kind: Tensor) -> Tensor:
    """全体の誤差（設計書 5.8）。

    s：ネットが出す数（B × 候補の数。選べない所は -inf）。teach：教える値。measured：値を測った候補。
    lam：データごとの度合い（B）。k：実測の割合。kind：候補の種類。

    データ1件の誤差 ＝（1 ÷（2 × 度合い））×［π の重みでの e の分散 ＋ 0.05 × 一様な重みでの e の分散］。
    e ＝ s − teach、π ＝ 測った候補の中での softmax(s ÷ 度合い)（勾配を流さない）。
    全体 ＝（データ1件の誤差の和 ＋ K × 高さを留める項の和）÷（測った候補が2つ以上のデータの件数）。
    高さを留める項は、（測った打牌と、測った白ポッチのアガリ牌の、s の平均）の2乗。
    """
    n = measured.sum(dim=1)
    use = n >= 2
    zero = torch.zeros_like(teach)
    lam2 = lam[:, None]
    e = torch.where(measured, s - teach, zero)
    z = torch.where(measured, s.detach() / lam2, torch.full_like(teach, float("-inf")))
    z = torch.where(measured.any(dim=1, keepdim=True), z, zero)  # 測った候補がないデータ（使わない）で、NaN を出さない
    pi = torch.softmax(z, dim=1)
    var_pi = (pi * (e - (pi * e).sum(dim=1, keepdim=True)) ** 2).sum(dim=1)
    count = n.clamp(min=1).to(teach.dtype)
    mean_e = e.sum(dim=1, keepdim=True) / count[:, None]
    var_flat = (torch.where(measured, e - mean_e, zero) ** 2).sum(dim=1) / count
    row = (var_pi + FLOOR * var_flat) / (2 * lam)
    held = measured & _is(kind, DIRECT)
    held_n = held.sum(dim=1)
    height = torch.where(held, s, zero).sum(dim=1) / held_n.clamp(min=1).to(teach.dtype)
    anchor = torch.where(held_n > 0, height**2, torch.zeros_like(height))
    used = use.to(teach.dtype)
    return ((row + k * anchor) * used).sum() / used.sum().clamp(min=1)
