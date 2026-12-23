"""ザンルールの対局AIのモデル（docs/sanma_zan_ai_design.md 4章）。

入力のトークン7種類（局・各者・捨て牌・副露・牌の種類・自分の手・候補）を、それぞれ同じ幅に写して並べ、
Transformer で処理する（`_Trunk`）。出力の層は2通りある。

- `ZanValueNet`（設計書 4章）：候補のトークンの出力から、候補ごとの数（その候補を打った場合に、その席が半荘の
  終わりまでに得るチップの見込み ÷ 30）を出す。打つのは、数が最も高い候補（`best`）。
- `ZanNet`（作り替える前の PPO の学習が使う。設計書 9章）：候補ごとの方策の値と、局面の価値2つ（祝儀・飛び賞、
  精算）を出す。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

KINDS = ("round", "players", "discards", "melds", "kinds", "hand", "cands")


# 候補の種類の番号（本体の `zan_ai::tokens::CandKind` と同じ）。
DISCARD, RIICHI, OPEN_RIICHI, ANKAN, KAKAN, PASS, PON, DAIMINKAN, TSUMO, RON, KITA, CONTINUE, END, POCCHI = range(14)
# 数の作り方（設計書 4.2）ごとの、候補の種類。
DIRECT = (DISCARD, POCCHI)  # 直接の数
ON_BASE = (RIICHI, OPEN_RIICHI)  # 同じ牌を切るだけの候補の数 + 差
POOL = (DISCARD, RIICHI, OPEN_RIICHI)  # 「最も高い数」を取る範囲
ON_BEST = (ANKAN, KAKAN, TSUMO, KITA)  # 上の範囲で最も高い数 + 差
GAP_ONLY = (RON, PON, DAIMINKAN, CONTINUE)  # 差そのもの（見送り・終えるの 0 からの差）。PASS・END は 0


class _Trunk(nn.Module):
    """入力のトークンを同じ幅に写して並べ、Transformer で処理する部分（どの出力の層でも同じ）。"""

    def __init__(self, dims: list[int], width: int = 128, layers: int = 3, heads: int = 4, ff: int = 512):
        super().__init__()
        self.dims = list(dims)
        self.proj = nn.ModuleList([nn.Linear(d, width) for d in dims])
        self.type_emb = nn.Embedding(len(KINDS), width)
        layer = nn.TransformerEncoderLayer(width, heads, ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def encode(self, batch: dict[str, Tensor]) -> tuple[Tensor, int]:
        """トークンごとの出力（B × トークンの数 × 幅）と、候補の数（候補は、並びの最後にある）。"""
        parts, masks = [], []
        for i, k in enumerate(KINDS):
            x = self.proj[i](batch[k]) + self.type_emb.weight[i]
            parts.append(x)
            masks.append(batch[k + "_mask"])
        x = torch.cat(parts, dim=1)
        pad = ~torch.cat(masks, dim=1)
        return self.encoder(x, src_key_padding_mask=pad), batch["cands"].shape[1]


class ZanNet(_Trunk):
    def __init__(self, dims: list[int], width: int = 128, layers: int = 3, heads: int = 4, ff: int = 512):
        super().__init__(dims, width, layers, heads, ff)
        self.policy = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """方策の値（B × 候補の数。選べない所は -inf）と、価値（B × 2：祝儀・飛び賞、精算）。"""
        h, n_c = self.encode(batch)
        logits = self.policy(h[:, -n_c:]).squeeze(-1)
        logits = logits.masked_fill(~batch["cands_mask"], float("-inf"))
        values = self.value(h[:, 0])
        return logits, values


def _is(kind: Tensor, kinds: tuple[int, ...]) -> Tensor:
    return torch.isin(kind, torch.tensor(kinds, device=kind.device))


def compose(
    direct: Tensor, gap: Tensor, kind: Tensor, base: Tensor, valid: Tensor, measured: Tensor | None = None
) -> Tensor:
    """候補ごとの数を、「直接の数」と「差」から組み立てる（設計書 4.2）。どれも B × 候補の数。

    `kind` は候補の種類、`base` は数のもとになる候補の番号（なければ -1）、`valid` は候補がある所。選べない所は
    -inf を返す。学習のときは `measured`（値を測った候補）を渡す。もとになる候補（同じ牌を切るだけの候補、最も高い
    数の候補）が測った候補に入っていなければ、もとの数は動かさない数として扱う（勾配を流さない）。
    """
    zero = torch.zeros_like(direct)
    s = torch.where(_is(kind, DIRECT) & valid, direct, zero)
    # リーチして打牌・オープンリーチして打牌：同じ牌を切るだけの候補の数 + 差。もとになる候補がなければ、差そのもの。
    on_base = _is(kind, ON_BASE) & valid
    has_base = on_base & (base >= 0)
    at = base.clamp(min=0)
    base_value = direct.gather(1, at)
    if measured is not None:
        base_value = torch.where(measured.gather(1, at), base_value, base_value.detach())
    s = torch.where(has_base, base_value + gap, s)
    s = torch.where(on_base & ~has_base, gap, s)
    # 暗槓・加槓・ツモ・華牌を抜く：打牌・リーチして打牌・オープンリーチして打牌の中で最も高い数 + 差。
    pool = _is(kind, POOL) & valid
    any_pool = pool.any(dim=1, keepdim=True)
    top, arg = torch.where(pool, s, torch.full_like(s, float("-inf"))).max(dim=1, keepdim=True)
    top = torch.where(any_pool, top, torch.zeros_like(top))
    if measured is not None:
        top = torch.where(measured.gather(1, arg) & any_pool, top, top.detach())
    s = torch.where(_is(kind, ON_BEST) & valid, top + gap, s)
    # ロン・ポンして打牌・大明槓・続ける：差そのもの。見送り・終えるは 0 のまま。
    s = torch.where(_is(kind, GAP_ONLY) & valid, gap, s)
    return s.masked_fill(~valid, float("-inf"))


class ZanValueNet(_Trunk):
    """候補ごとの数（その候補を打った場合に、その席が半荘の終わりまでに得るチップの見込み ÷ 30）を出す
    （設計書 4章）。"""

    def __init__(self, dims: list[int], width: int = 128, layers: int = 3, heads: int = 4, ff: int = 512):
        super().__init__(dims, width, layers, heads, ff)
        self.direct = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.gap = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        # 学習中だけの補助出力（設計書 5.9。打つときは使わない）。
        self.aux_opp = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 39))
        self.aux_outcome = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 13))
        # 最後の層を0で始める（学習前のネットは、全ての候補に0を出す）。
        for head in (self.direct, self.gap):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, batch: dict[str, Tensor], measured: Tensor | None = None) -> Tensor:
        """候補ごとの数（B × 候補の数。選べない所は -inf）。学習のときは、値を測った候補 `measured` を渡す
        （`compose`）。"""
        h, n_c = self.encode(batch)
        out = h[:, -n_c:]
        direct, gap = self.direct(out).squeeze(-1), self.gap(out).squeeze(-1)
        return compose(direct, gap, batch["cand_kind"], batch["cand_base"], batch["cands_mask"], measured)

    def forward_with_aux(
        self, batch: dict[str, Tensor], measured: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """学習用：候補ごとの数に加えて、相手2人の手の読み（B × 2 × 39）と候補ごとの結果（B × 候補数 × 13）を返す。"""
        h, n_c = self.encode(batch)
        out = h[:, -n_c:]
        direct, gap = self.direct(out).squeeze(-1), self.gap(out).squeeze(-1)
        s = compose(direct, gap, batch["cand_kind"], batch["cand_base"], batch["cands_mask"], measured)
        # 各者トークンは先頭の局トークン（0）の直後に自分（1）・下家（2）・上家（3）の順で並ぶ。
        return s, self.aux_opp(h[:, 2:4]), self.aux_outcome(out)


def best(s: Tensor, tie: Tensor) -> Tensor:
    """数が最も高い候補の番号（B）。数が同じ候補は、同点のときの順位 `tie`（小さいほど上。設計書 4.3）で選ぶ。"""
    top = s.max(dim=1, keepdim=True).values
    rank = torch.where(s == top, tie, torch.full_like(tie, torch.iinfo(tie.dtype).max))
    return rank.argmin(dim=1)


# トークンの数が、どの判断でも同じ種類（その数）と、判断ごとに違う種類（その数が入っている所）。
FIXED = {"round": 1, "players": 3, "kinds": 35, "hand": 1}
VARYING = {"discards": "n_discards", "melds": "n_melds", "cands": "n_cands"}
# 候補ごとの、種類・数のもとになる候補の番号（なければ -1）・同点のときの順位。入っている形と、候補がない所に置く値。
CAND_META = {"cand_kind": ("u1", -1), "cand_base": ("<i2", -1), "cand_tie": ("<u2", 0)}


def collate(items: list[dict], dims: list[int], device: torch.device) -> dict[str, Tensor]:
    """`zan_inputs` の dict の並びを、長さをそろえた tensor にする。

    トークンの数が判断ごとに違う種類は、いちばん多い判断に合わせ、少ない判断の後ろに値が0のトークンを足す
    （`<種類>_mask` が、本当のトークンがある所）。判断を1件ずつ書き込まず、全件のデータをつなげて1回で書き込む。
    """
    b = len(items)
    out: dict[str, Tensor] = {}
    for k, d in zip(KINDS, dims):
        flat = np.frombuffer(bytearray().join([it[k] for it in items]), dtype="<f4").reshape(-1, d)
        if k in FIXED:
            arr = flat.reshape(b, FIXED[k], d)
            mask = np.ones((b, FIXED[k]), dtype=bool)
        else:
            counts = np.fromiter((it[VARYING[k]] for it in items), dtype=np.int64, count=b)
            n = max(1, int(counts.max(initial=0)))
            mask = np.arange(n) < counts[:, None]
            arr = np.zeros((b, n, d), dtype=np.float32)
            arr[mask] = flat  # 判断の順、トークンの順に入る（つなげた順と同じ）
            if k == "cands":
                cands_mask = mask
            else:
                # 空の種類（捨て牌・副露がない）は、1つ目を見える所にして、注意が空にならないようにする。
                mask = mask.copy()
                mask[:, 0] |= counts == 0
        out[k] = torch.from_numpy(arr).to(device)
        out[k + "_mask"] = torch.from_numpy(mask).to(device)
    if items and "cand_kind" in items[0]:
        # `ZanValueNet` と `best` が使う。
        for key, (dtype, fill) in CAND_META.items():
            arr = np.full(cands_mask.shape, fill, dtype=np.int64)
            arr[cands_mask] = np.frombuffer(b"".join([it[key] for it in items]), dtype=dtype)
            out[key] = torch.from_numpy(arr).to(device)
    return out


# 取り除いた入力の列（トークンの種類 → 保存した重みの入力の幅 → [(列, ふだんの局面での値)]）。
# 2026-12-12：流局時のテンパイの宣言を取り除いた。局は場面の「宣言」（列57）、各者は宣言の3つ（列18〜20。ふだんは
# 「まだ」の列20が1）、候補は種類の「テンパイの宣言」「ノーテン」（列11・12）。各者の幅81は、河の枚数を足す前の重み
# （過去の世代）。docs/sanma_zan_ai_design.md 9章。
REMOVED_COLUMNS: dict[int, dict[int, list[tuple[int, float]]]] = {
    0: {59: [(57, 0.0)]},
    1: {81: [(18, 0.0), (19, 0.0), (20, 1.0)], 89: [(18, 0.0), (19, 0.0), (20, 1.0)]},
    6: {1341: [(11, 0.0), (12, 0.0)]},
}


def _drop_removed(state: dict, own: dict) -> tuple[dict, bool]:
    """取り除いた入力の列を、保存した重みから消す。ふだんの値が0でない列は、その重みに値を掛けて偏りに足してから
    消す（残った局面の出力は変わらない）。幅がいまのモデルと同じ重みには、何もしない。"""
    out, changed = dict(state), False
    for i, table in REMOVED_COLUMNS.items():
        wk, bk = f"proj.{i}.weight", f"proj.{i}.bias"
        w = out.get(wk)
        if w is None or w.shape[1] == own[wk].shape[1] or w.shape[1] not in table:
            continue
        cols = table[w.shape[1]]
        bias = out[bk].clone()
        for c, v in cols:
            bias += w[:, c] * v
        gone = {c for c, _ in cols}
        out[wk] = w[:, [j for j in range(w.shape[1]) if j not in gone]]
        out[bk] = bias
        changed = True
    return out, changed


def adapt_state(state: dict, net: nn.Module) -> tuple[dict, bool]:
    """保存した重みを、入力の幅が変わったモデルに合わせる。まず取り除いた入力の列を消し（`REMOVED_COLUMNS`）、
    次に入力の写し（Linear）の重みの列が足りなければ、足りない列を末尾に0で足す（増えた入力は、トークンの末尾に
    置く決まり）。合わせたかどうかも返す。"""
    own = net.state_dict()
    state, changed = _drop_removed(state, own)
    out = {}
    for k, saved in state.items():
        want = own.get(k)
        value = saved
        if want is not None and saved.shape != want.shape:
            if saved.dim() == 2 and saved.shape[0] == want.shape[0] and saved.shape[1] < want.shape[1]:
                extra = want.shape[1] - saved.shape[1]
                pad = torch.zeros(saved.shape[0], extra, dtype=saved.dtype, device=saved.device)
                value = torch.cat([saved, pad], dim=1)
                changed = True
            else:
                raise ValueError(f"{k}: 形が合わない {tuple(saved.shape)} → {tuple(want.shape)}")
        out[k] = value
    return out, changed
