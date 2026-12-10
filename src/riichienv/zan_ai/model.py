"""ザンルールの対局AIのモデル（docs/sanma_zan_ai_design.md 4章）。

入力のトークン7種類（局・各者・捨て牌・副露・牌の種類・自分の手・候補）を、それぞれ同じ幅に写して並べ、
Transformer で処理する。候補のトークンの出力から方策の値を1つずつ出し、局のトークンの出力から価値を2つ
（祝儀・飛び賞の価値、精算の価値）出す。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

KINDS = ("round", "players", "discards", "melds", "kinds", "hand", "cands")


class ZanNet(nn.Module):
    def __init__(self, dims: list[int], width: int = 128, layers: int = 3, heads: int = 4, ff: int = 512):
        super().__init__()
        self.dims = list(dims)
        self.proj = nn.ModuleList([nn.Linear(d, width) for d in dims])
        self.type_emb = nn.Embedding(len(KINDS), width)
        layer = nn.TransformerEncoderLayer(width, heads, ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.policy = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """方策の値（B × 候補の数。選べない所は -inf）と、価値（B × 2：祝儀・飛び賞、精算）。"""
        parts, masks = [], []
        for i, k in enumerate(KINDS):
            x = self.proj[i](batch[k]) + self.type_emb.weight[i]
            parts.append(x)
            masks.append(batch[k + "_mask"])
        x = torch.cat(parts, dim=1)
        pad = ~torch.cat(masks, dim=1)
        h = self.encoder(x, src_key_padding_mask=pad)
        n_c = batch["cands"].shape[1]
        logits = self.policy(h[:, -n_c:]).squeeze(-1)
        logits = logits.masked_fill(~batch["cands_mask"], float("-inf"))
        values = self.value(h[:, 0])
        return logits, values


def _rows(raw: bytes, dim: int) -> np.ndarray:
    a = np.frombuffer(raw, dtype="<f4")
    return a.reshape(-1, dim) if dim else a.reshape(0, 0)


def collate(items: list[dict], dims: list[int], device: torch.device) -> dict[str, Tensor]:
    """`zan_inputs` の dict の並びを、詰め物をした tensor にする。"""
    b = len(items)
    counts = {
        "round": [1] * b,
        "players": [3] * b,
        "discards": [it["n_discards"] for it in items],
        "melds": [it["n_melds"] for it in items],
        "kinds": [35] * b,
        "hand": [1] * b,
        "cands": [it["n_cands"] for it in items],
    }
    out: dict[str, Tensor] = {}
    for k, d in zip(KINDS, dims):
        n = max([1, *counts[k]])
        arr = np.zeros((b, n, d), dtype=np.float32)
        mask = np.zeros((b, n), dtype=bool)
        for i, it in enumerate(items):
            c = counts[k][i]
            if c:
                arr[i, :c] = _rows(it[k], d)
                mask[i, :c] = True
        # 空の種類（捨て牌・副露がない）は、1つ目を見える所にして、注意が空にならないようにする。
        if k in ("discards", "melds"):
            mask[:, 0] |= ~mask.any(axis=1)
        out[k] = torch.from_numpy(arr).to(device)
        out[k + "_mask"] = torch.from_numpy(mask).to(device)
    return out
