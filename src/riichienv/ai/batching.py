"""トークンの束を、モデルに渡すテンソルにまとめる。選ぶ・確率を出す部分もここにある。

対局中の推論（`runner.py`）と、PPO の更新（`ppo.py`）が同じ関数を使うので、入力の作り方は同じになる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .features import ObsRec
from .models import AiModels


@dataclass
class Inputs:
    round: Tensor  # (B, 49)
    players: Tensor  # (B, 4, 17)
    cand: Tensor  # (B, n, 次元)：切る候補・鳴きの候補（カンでは今の14枚の切る候補）
    cand_mask: Tensor  # (B, n)
    kan: Tensor | None = None  # (B, k, 224)
    kan_mask: Tensor | None = None


def pad(arrays: list[np.ndarray], device) -> tuple[Tensor, Tensor]:
    """(n_i, 次元) の配列の並びを、(B, 最大の n, 次元) と有効な位置の印にそろえる。"""
    batch = len(arrays)
    width = arrays[0].shape[1]
    n = max(1, *(len(a) for a in arrays))
    out = np.zeros((batch, n, width), dtype=np.float32)
    mask = np.zeros((batch, n), dtype=bool)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
        mask[i, : len(a)] = True
    return torch.from_numpy(out).to(device), torch.from_numpy(mask).to(device)


def collate_push(recs: list[ObsRec], cand_kind: str, device) -> Inputs:
    """押し引きモデルへの入力。候補は、その観測のすべての切る候補（または鳴きの候補）。"""
    cands = [getattr(r, cand_kind) for r in recs]
    cand, mask = pad(cands, device)
    return Inputs(
        torch.from_numpy(np.stack([r.round for r in recs])).to(device),
        torch.from_numpy(np.stack([r.players for r in recs])).to(device),
        cand,
        mask,
    )


def collate_choice(kind: str, items: list[tuple[ObsRec, np.ndarray | None]], device) -> Inputs:
    """判断の入力。`items` は (観測のトークン, 候補の選び方) の並び。"""
    recs = [r for r, _ in items]
    round_ = torch.from_numpy(np.stack([r.round for r in recs])).to(device)
    players = torch.from_numpy(np.stack([r.players for r in recs])).to(device)
    if kind == "call":
        cand, mask = pad([r.call[s] for r, s in items], device)
        return Inputs(round_, players, cand, mask)
    if kind in ("discard", "riichi"):
        cand, mask = pad([r.discard[s] for r, s in items], device)
        return Inputs(round_, players, cand, mask)
    if kind == "kyushu":
        cand, mask = pad([r.discard for r in recs], device)
        return Inputs(round_, players, cand, mask)
    if kind == "kan":
        cand, mask = pad([r.discard for r in recs], device)
        kan, kan_mask = pad([r.kan[s] for r, s in items], device)
        return Inputs(round_, players, cand, mask, kan, kan_mask)
    raise ValueError(kind)


def decision_scores(models: AiModels, kind: str, inp: Inputs, push: Tensor) -> Tensor:
    """判断の点数。discard・call・kan は候補ごとの点数 (B, n)（kan は先頭が「しない」で0）、
    riichi・kyushu は、する方の値 (B,)。"""
    if kind == "discard":
        return models.discard(inp.players, inp.cand, inp.cand_mask, push)
    if kind == "call":
        return models.call(inp.round, inp.players, inp.cand, inp.cand_mask, push)
    return models.declare(kind, inp.round, inp.players, inp.cand, inp.cand_mask, push, inp.kan, inp.kan_mask)


def is_flag(kind: str) -> bool:
    """する・しないの判断（sigmoid の確率）か。"""
    return kind in ("riichi", "kyushu")


def log_prob_entropy(kind: str, scores: Tensor, choice: Tensor) -> tuple[Tensor, Tensor]:
    """選んだものの対数確率と、方策のエントロピー。"""
    if is_flag(kind):
        logp = -torch.nn.functional.softplus(-scores) * choice - torch.nn.functional.softplus(scores) * (1 - choice)
        p = torch.sigmoid(scores)
        entropy = torch.nn.functional.softplus(scores) - p * scores
        return logp, entropy
    log_probs = torch.log_softmax(scores, dim=-1)
    logp = log_probs.gather(1, choice.long().unsqueeze(1)).squeeze(1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return logp, entropy


def choose(kind: str, scores: Tensor, generator: torch.Generator | None, greedy: bool) -> tuple[np.ndarray, np.ndarray]:
    """点数から選ぶ。学習中は確率どおりに、評価（greedy）では最も高いものを選ぶ。
    返り値は、選んだもの（する・しないは 1・0）と、その対数確率。"""
    scores = scores.detach().float().cpu()
    if is_flag(kind):
        p = torch.sigmoid(scores)
        choice = (p > 0.5) if greedy else (torch.rand(p.shape, generator=generator) < p)
        choice = choice.long()
    elif greedy:
        choice = scores.argmax(-1)
    else:
        # Gumbel-max：softmax の確率どおりに選ぶ。
        u = torch.rand(scores.shape, generator=generator).clamp_min(1e-12)
        choice = (scores - torch.log(-torch.log(u))).argmax(-1)
    logp, _ = log_prob_entropy(kind, scores, choice)
    return choice.numpy(), logp.numpy()
