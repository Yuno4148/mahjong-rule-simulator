"""4つのモデル（押し引き・打牌・鳴き・宣言）。PyTorch を使う。

どれも同じ作りの部品（`TokenEncoder`）でできていて、重みは別々である。

- トークンの種類ごとに線形の変換で同じ幅に写し、種類を表す学習の埋め込みを足す。位置の埋め込みは使わない。
- 先頭に、まとめ用のトークン（学習するベクトル）を置き、Transformer の層を通す。

入力の次元（押し度を足した後）：

| モデル | 入力 | 出力 |
| --- | --- | --- |
| 押し引き | 局49・各者17×4・切る候補239 または 鳴きの候補282 | 押し度（0〜1）と価値の見積もり |
| 打牌 | 各者17×4・切る候補＋押し度＝240 | 候補ごとの点数 |
| 鳴き | 局・各者・鳴きの候補＋押し度＝283 | 候補ごとの点数（見送りを含む） |
| 宣言 | 局・各者・切る候補243・カンの候補228（押し度と種類3を足した後） | リーチ・九種九牌は値1つ、カンは候補ごと |

価値の見積もりは、押し引きモデルの中の別の枝（押し度の枝と重みを共有しない）で出す。このため、
価値の損失の勾配は押し度の枝に流れない。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import AiConfig
from .features import CALL_DIM, DISCARD_DIM, KAN_DIM, PLAYER_DIM, ROUND_DIM

# 宣言の種類のフラグ（リーチ・カン・九種九牌）。
DECLARE_FLAGS = {"riichi": (1.0, 0.0, 0.0), "kan": (0.0, 1.0, 0.0), "kyushu": (0.0, 0.0, 1.0)}
NEG = -1e9  # 候補でない位置の点数
# MPS で学習するとき、束の大きさとトークンの数をこの段に詰める（MPS は形ごとに計算グラフを作る。形の種類が
# 決まれば、作るのは最初の1回だけ）。束の最後の段は ppo.MPS_CHUNK_TURNS と同じ。
PAD_BATCH_STEPS = (16, 32, 64, 112)
PAD_TOKEN_STEPS = {"discard": 14, "call": 16, "kan": 4}  # 種類ごとの刻み（この倍数に切り上げる）


def padded_batch(b: int) -> int:
    """束の大きさ `b` 以上の最小の段。最後の段を超えたら、その倍数に切り上げる。"""
    for step in PAD_BATCH_STEPS:
        if b <= step:
            return step
    top = PAD_BATCH_STEPS[-1]
    return -(-b // top) * top


def padded_tokens(name: str, n: int) -> int:
    """種類 `name` のトークンの数 `n` を、刻みの倍数に切り上げる（刻みのない種類はそのまま）。"""
    step = PAD_TOKEN_STEPS.get(name)
    return n if step is None else -(-n // step) * step


def _pad(name: str, x: Tensor, valid: Tensor | None, big: int) -> tuple[Tensor, Tensor | None]:
    """1つの種類のトークンを、束 `big` とトークンの数の段に詰める。足した位置と足した束の行は、有効な位置の印を
    False にする（まとめ用のトークンは有効のままなので、どの行にも有効な位置が残る）。印のない種類は印を作らない。"""
    b, n, dim = x.shape
    m = padded_tokens(name, n)
    if m > n:
        valid = torch.ones(b, n, dtype=torch.bool, device=x.device) if valid is None else valid
        x, valid = torch.cat([x, x.new_zeros(b, m - n, dim)], 1), torch.cat([valid, valid.new_zeros(b, m - n)], 1)
    if big > b:
        x = torch.cat([x, x.new_zeros(big - b, m, dim)], 0)
        valid = None if valid is None else torch.cat([valid, valid.new_zeros(big - b, m)], 0)
    return x, valid


class TokenEncoder(nn.Module):
    """トークンの種類ごとの線形の変換 + 種類の埋め込み + まとめ用のトークン + Transformer。"""

    pad_shapes: bool | None = None  # 形を段に詰めるか。None なら MPS で学習するときだけ（テストで強制する）

    def __init__(self, dims: dict[str, int], width: int, layers: int, heads: int, ff: int):
        super().__init__()
        self.names = list(dims)
        self.proj = nn.ModuleDict({name: nn.Linear(dim, width) for name, dim in dims.items()})
        self.kind = nn.Parameter(torch.randn(len(dims), width) * 0.02)
        self.summary = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, ff, dropout=0.0, activation="gelu", batch_first=False, norm_first=True
        )  # 列を先にする：中の線形の計算に連続した並びを渡す（MPS は連続でない入力のとき、形ごとに計算グラフを作る）
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, inputs: dict[str, tuple[Tensor, Tensor | None]]) -> tuple[Tensor, dict[str, Tensor]]:
        """`inputs`：種類 → (トークン (B, n, 次元), 有効な位置の印 (B, n) または None)。

        返り値：まとめ用のトークンの出力 (B, 幅) と、種類ごとの出力 (B, n, 幅)。形を段に詰めたときは、B と n は
        詰めた大きさのまま返す（頭の線形の層も詰めた形で通すため。呼ぶ側が、頭の後で元の大きさに切る）。
        """
        first = next(iter(inputs.values()))[0]
        pad = self.pad_shapes if self.pad_shapes is not None else self.training and first.device.type == "mps"
        if pad:
            big = padded_batch(first.shape[0])
            inputs = {name: _pad(name, x, valid, big) for name, (x, valid) in inputs.items()}
            first = next(iter(inputs.values()))[0]
        batch = first.shape[0]
        parts = [self.summary.expand(batch, -1, -1)]
        valid = [torch.ones(batch, 1, dtype=torch.bool, device=first.device)]
        spans: dict[str, tuple[int, int]] = {}
        pos = 1
        for i, name in enumerate(self.names):
            if name not in inputs:
                continue
            tokens, mask = inputs[name]
            parts.append(self.proj[name](tokens) + self.kind[i])
            n = tokens.shape[1]
            valid.append(mask if mask is not None else torch.ones(batch, n, dtype=torch.bool, device=first.device))
            spans[name] = (pos, pos + n)
            pos += n
        seq = torch.cat(parts, 1).transpose(0, 1).contiguous()  # (列, 束, 幅)
        h = self.norm(self.encoder(seq, src_key_padding_mask=~torch.cat(valid, 1)))
        return h[0], {name: h[a:b].transpose(0, 1).contiguous() for name, (a, b) in spans.items()}


def add_columns(cands: Tensor, push: Tensor, flags: tuple[float, ...] | None = None) -> Tensor:
    """候補のトークンの末尾に、押し度（と宣言の種類のフラグ）を足す。`push` は (B,)。"""
    b, n, _ = cands.shape
    cols = [cands, push.reshape(b, 1, 1).expand(b, n, 1)]
    if flags is not None:
        cols.append(torch.tensor(flags, dtype=cands.dtype, device=cands.device).reshape(1, 1, -1).expand(b, n, -1))
    return torch.cat(cols, -1)


class PushModel(nn.Module):
    """押し引きモデル。押し度の枝と、価値の見積もりの枝（重みを共有しない）を持つ。"""

    def __init__(self, cfg: AiConfig):
        super().__init__()
        dims = {"round": ROUND_DIM, "player": PLAYER_DIM, "discard": DISCARD_DIM, "call": CALL_DIM}
        args = (cfg.width, cfg.layers, cfg.heads, cfg.ff)
        self.push_net = TokenEncoder(dims, *args)
        self.push_head = nn.Linear(cfg.width, 1)
        self.value_net = TokenEncoder(dims, *args)
        self.value_head = nn.Linear(cfg.width, 1)

    @staticmethod
    def _inputs(round_: Tensor, players: Tensor, cand_kind: str, cands: Tensor, mask: Tensor):
        return {"round": (round_.unsqueeze(1), None), "player": (players, None), cand_kind: (cands, mask)}

    def push(self, round_: Tensor, players: Tensor, cand_kind: str, cands: Tensor, mask: Tensor) -> Tensor:
        """押し度（0〜1）。(B,)"""
        cls, _ = self.push_net(self._inputs(round_, players, cand_kind, cands, mask))
        return torch.sigmoid(self.push_head(cls)).squeeze(-1)[: round_.shape[0]]

    def value(self, round_: Tensor, players: Tensor, cand_kind: str, cands: Tensor, mask: Tensor) -> Tensor:
        """価値の見積もり。(B,)"""
        cls, _ = self.value_net(self._inputs(round_, players, cand_kind, cands, mask))
        return self.value_head(cls).squeeze(-1)[: round_.shape[0]]


class DiscardModel(nn.Module):
    def __init__(self, cfg: AiConfig):
        super().__init__()
        self.net = TokenEncoder(
            {"player": PLAYER_DIM, "discard": DISCARD_DIM + 1}, cfg.width, cfg.layers, cfg.heads, cfg.ff
        )
        self.head = nn.Linear(cfg.width, 1)

    def forward(self, players: Tensor, cands: Tensor, mask: Tensor, push: Tensor) -> Tensor:
        """候補ごとの点数 (B, n)。候補でない位置は NEG。"""
        _, out = self.net({"player": (players, None), "discard": (add_columns(cands, push), mask)})
        return self.head(out["discard"]).squeeze(-1)[: mask.shape[0], : mask.shape[1]].masked_fill(~mask, NEG)


class CallModel(nn.Module):
    def __init__(self, cfg: AiConfig):
        super().__init__()
        self.net = TokenEncoder(
            {"round": ROUND_DIM, "player": PLAYER_DIM, "call": CALL_DIM + 1}, cfg.width, cfg.layers, cfg.heads, cfg.ff
        )
        self.head = nn.Linear(cfg.width, 1)

    def forward(self, round_: Tensor, players: Tensor, cands: Tensor, mask: Tensor, push: Tensor) -> Tensor:
        """候補ごとの点数 (B, n)（見送りを含む）。候補でない位置は NEG。"""
        inputs = {
            "round": (round_.unsqueeze(1), None),
            "player": (players, None),
            "call": (add_columns(cands, push), mask),
        }
        _, out = self.net(inputs)
        return self.head(out["call"]).squeeze(-1)[: mask.shape[0], : mask.shape[1]].masked_fill(~mask, NEG)


class DeclareModel(nn.Module):
    """宣言のモデル。リーチ・九種九牌はまとめ用のトークンから1つの値、カンは候補ごとの値を出す。"""

    def __init__(self, cfg: AiConfig):
        super().__init__()
        dims = {"round": ROUND_DIM, "player": PLAYER_DIM, "discard": DISCARD_DIM + 4, "kan": KAN_DIM + 4}
        self.net = TokenEncoder(dims, cfg.width, cfg.layers, cfg.heads, cfg.ff)
        self.flag_head = nn.Linear(cfg.width, 1)
        self.kan_head = nn.Linear(cfg.width, 1)

    def forward(
        self,
        kind: str,
        round_: Tensor,
        players: Tensor,
        discards: Tensor,
        discard_mask: Tensor,
        push: Tensor,
        kans: Tensor | None = None,
        kan_mask: Tensor | None = None,
    ) -> Tensor:
        """リーチ・九種九牌：する方の値 (B,)。カン：[しない（0に固定）, 候補0, 候補1, ...] の点数 (B, 1+n)。"""
        flags = DECLARE_FLAGS[kind]
        inputs = {
            "round": (round_.unsqueeze(1), None),
            "player": (players, None),
            "discard": (add_columns(discards, push, flags), discard_mask),
        }
        if kind != "kan":
            cls, _ = self.net(inputs)
            return self.flag_head(cls).squeeze(-1)[: round_.shape[0]]
        assert kans is not None
        inputs["kan"] = (add_columns(kans, push, flags), kan_mask)
        _, out = self.net(inputs)
        scores = self.kan_head(out["kan"]).squeeze(-1)[: kan_mask.shape[0], : kan_mask.shape[1]]
        scores = scores.masked_fill(~kan_mask, NEG)
        return torch.cat([torch.zeros_like(scores[:, :1]), scores], 1)


class AiModels(nn.Module):
    """4つのモデルをまとめたもの。"""

    def __init__(self, cfg: AiConfig):
        super().__init__()
        self.push = PushModel(cfg)
        self.discard = DiscardModel(cfg)
        self.call = CallModel(cfg)
        self.declare = DeclareModel(cfg)
