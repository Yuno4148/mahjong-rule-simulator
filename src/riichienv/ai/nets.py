"""本番のモデルの網：相手の読み、手の進行の読み、押し引き、行動、価値。

どの網も、同じ形のトークンの並び（`Encoder`）を Transformer に通す。トークンは、入力の組み立て（`inputs.py`）の
局・各者・捨て牌・副露・牌の種類・候補と、結果ごとの表のまとまり（17個。`outcome_tokens`）。種類ごとに全結合で
同じ幅に直し、種類の印を足す。数が変わるもの（捨て牌・副露・候補）は、詰め物を見ない印を使う。

- `OpponentNet`（相手の読み）：相手3人ごとに、テンパイまでの遠さ（3つの分類）、待ち（牌の種類34ごとの確率）、
  ロンされたときの点数の段（牌の種類ごと）、ツモられたときの点数の段、手の中の濃淡、押し引きの様子（2つ）。
  濃淡は、見えていない枚数を4つの行き先（相手3人の手、それ以外）に配る割合に、行と列の合計を交互にそろえる
  計算（`balance`）をかけたもの。山読みの逆算（`wall_estimate`）は「それ以外」の列。
- `ProgressNet`（手の進行の読み）：候補ごとに、テンパイまでの進み、鳴く回数、リーチするか、テンパイしたときの形、
  局の終わり方、途中で降りたか、アガった巡目、アガったときの点数の段と役。
- `PushNet`（押し引き）：取りに行くもの（アガリ・テンパイ・失点しないこと）、相手ごとの放銃の許容、高打点の
  下限。許容と下限は、段の並びの上の1つの山（中心と幅）として出す（`peak_logits`）。
- `ActionNet`（行動）：候補ごとの点数。点数状況（局の situation、各者の conditions、候補の riichi_conditions、
  結果ごとの表）は見ない。押し引きの決定は、候補と突き合わせた値（`compare`）にして候補に足す。
- `ValueNet`（価値）：局の成績の見込み（1つの数）。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .inputs import BLOCK_DIM, DIMS

# Transformer の「推論の近道」（評価の状態で、勾配を取らないときに使う、まとめて計算する別の手順）を使わない。
# GPU では、近道の結果が、詰め物の入れ方（同じ場面を、ほかのどの場面と一緒に通すか）で変わり、対局のときと
# 学習のときで確率が食い違う（Colab の試し回しで、最初の更新の前の KL が約 7.8 になった）。
if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
    torch.backends.mha.set_fastpath_enabled(False)

TIERS = 24  # 点数の段の数（条件計算機の1つの「誰が、誰から」の段は22。余裕を持たせる）
TOL = TIERS + 1  # 放銃の許容 L：段 L 以上を打たない（0＝絶対に打たない、TIERS＝何点でもよい）
FLOOR = TIERS  # 高打点の下限：0＝何点でもよい、f＝段 f 以上
GOALS = 3  # 取りに行くもの：0＝アガリ、1＝テンパイ、2＝失点しないこと
GROUP_ROWS = 24  # 結果ごとの表の1つのまとまりの行の数（詰め物を含む）
ROW_DIM = 7  # 1行の値：自分の最終順位の確率4、成績の見込み、確定か、自分の点数の動き
GROUP_DIM = GROUP_ROWS * ROW_DIM + 1
N_GROUPS = 17
YAKU = 64  # 役の番号の数（本体の役の番号は、これより小さい）
TURN_BINS = 8  # 巡目の区切り：0、1、2、3、4〜5、6〜8、9以上、たどり着かない
END_KINDS = 8  # 局の終わり方：ツモ、ロン、テンパイで流局、ノーテンで流局、放銃、ツモられ、横移動、途中流局
OPP_EXTRA = 5  # 各者のトークンに足す相手の読み：テンパイまでの遠さ3、押し引きの様子2
CAND_EXTRA = 3  # 候補のトークンに足す相手の読み：切る牌がロンされる確率（相手3人）
COMPARE_DIM = 3 + 3 + 1  # 決定と候補の比べ：取りに行くもの3、許容を超える見込み3、下限を満たす見込み1
PROGRESS_SUMMARY = 7  # 行動の網に渡す手の進行の読み：リーチ、好形、降りる、ツモ・ロン・放銃で終わる、アガリの段の平均

# 入力の中の位置（inputs.py の LAYOUT と同じ並び。本体の inputs.rs を参照）
KIND_UNSEEN = 36  # 牌の種類のトークンの、見えていない枚数（÷4）
PLAYER_MELDS = 13  # 各者のトークンの、副露の数（÷4）
CAND_POINTS = 172  # 候補のトークンの、点数（34種 × 5）
CAND_WAITS = 122  # 候補のトークンの、待ち・受け入れの残り枚数（34種、÷4）
CAND_TENPAI = 116  # 候補のトークンの、テンパイか
CAND_KIND = 0  # 候補のトークンの、行動の種類（9）
CAND_DISCARD = 9  # 候補のトークンの、切る牌の種類（34）


def turn_bin(n: int | None) -> int:
    """自分のツモの回数を、巡目の区切りにする（None はたどり着かない）。"""
    if n is None:
        return TURN_BINS - 1
    return [0, 1, 2, 3, 4, 4, 5, 5, 5][n] if n < 9 else 6


class Encoder(nn.Module):
    """トークンの種類ごとに全結合で幅をそろえ、種類の印を足して Transformer に通す。"""

    def __init__(self, extra: dict[str, int] | None = None, width: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        extra = extra or {}
        dims = dict(DIMS)
        dims["blocks"] = BLOCK_DIM
        dims["groups"] = GROUP_DIM
        self.kinds = ["round", "players", "discards", "melds", "kinds", "cand", "groups"]
        self.proj = nn.ModuleDict({k: nn.Linear(dims[k] + extra.get(k, 0), width) for k in self.kinds})
        self.block_proj = nn.Linear(BLOCK_DIM, width)
        self.type_emb = nn.Embedding(len(self.kinds) + 4, width)
        self.seat_emb = nn.Embedding(4, width)
        self.kind_emb = nn.Embedding(34, width)
        # 列を先にする：中の線形の層に連続した並びを渡す（MPS は連続でない入力のとき、形ごとに計算グラフを作る）
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.0, batch_first=False)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.width = width

    def forward(self, x: dict[str, Tensor], use: tuple[str, ...]) -> dict[str, Tensor]:
        """`use` に挙げた種類のトークンを1つの並びにして通し、種類ごとの出力を返す。"""
        parts, masks, spans = [], [], {}
        at = 0
        for i, k in enumerate(self.kinds):
            if k not in use:
                continue
            v = x[k]
            if k == "round":
                v = v.unsqueeze(1)
            h = self.proj[k](v) + self.type_emb.weight[i]
            if k == "players":
                h = h + self.seat_emb.weight
            elif k == "kinds":
                h = h + self.kind_emb.weight
            elif k == "cand" and "blocks" in x:
                h = h + self.block_proj(x["blocks"])
            n = h.shape[1]
            mask = x.get(f"{k}_mask")
            if mask is None:
                mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
            parts.append(h)
            masks.append(mask)
            spans[k] = (at, at + n)
            at += n
        seq = torch.cat(parts, 1).transpose(0, 1).contiguous()  # (列, 束, 幅)
        mask = torch.cat(masks, 1)
        out = self.tf(seq, src_key_padding_mask=~mask)
        return {k: out[a:b].transpose(0, 1).contiguous() for k, (a, b) in spans.items()}


def balance(logits: Tensor, rows: Tensor, cols: Tensor, iters: int = 10) -> Tensor:
    """配る割合の対数 `logits`（B, 34, 4）を、行の合計 `rows`（B, 34）と列の合計 `cols`（B, 4）に合わせた枚数に
    する。対数のまま、列 → 行の順に交互にそろえ、最後は行（種類ごとの合計）をそろえて終える。行の合計が0の種類は0。"""
    eps = 1e-6
    lr = torch.log(rows.clamp_min(eps)).unsqueeze(-1)
    lc = torch.log(cols.clamp_min(eps)).unsqueeze(-2)
    live = (rows > 0).unsqueeze(-1)
    z = logits.masked_fill(~live, -1e4)
    z = z - torch.logsumexp(z, -1, keepdim=True) + lr
    for _ in range(iters):
        z = z - torch.logsumexp(z.masked_fill(~live, -1e4), -2, keepdim=True) + lc
        z = z - torch.logsumexp(z, -1, keepdim=True) + lr
    return torch.exp(z) * live


def opponent_hand_sizes(players: Tensor) -> Tensor:
    """各者のトークンから、相手3人の手牌の枚数（13 − 3 × 副露の数）。(B, 3)"""
    melds = torch.round(players[:, 1:, PLAYER_MELDS] * 4.0)
    return 13.0 - 3.0 * melds


class OpponentNet(nn.Module):
    """相手の読みのモデル。"""

    USE = ("round", "players", "discards", "melds", "kinds")

    def __init__(self, width: int = 128, layers: int = 3, iters: int = 10):
        super().__init__()
        self.enc = Encoder(width=width, layers=layers)
        self.iters = iters
        w = width
        self.tenpai = nn.Linear(w, 3)
        self.push = nn.Linear(w, 2)
        self.tsumo = nn.Linear(w, TIERS)
        self.opp_to_kind = nn.Linear(w, w)
        self.kind_head = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1 + TIERS + 1))
        self.other = nn.Linear(w, 1)

    def forward(self, x: dict[str, Tensor]) -> dict[str, Tensor]:
        h = self.enc(x, self.USE)
        opp = h["players"][:, 1:].contiguous()  # (B, 3, W)
        kinds = h["kinds"]  # (B, 34, W)
        z = self.kind_head(kinds.unsqueeze(1) + self.opp_to_kind(opp).unsqueeze(2))  # (B, 3, 34, 2+T)
        alloc = torch.cat([z[..., -1].transpose(1, 2), self.other(kinds)], -1)  # (B, 34, 4)
        unseen = x["kinds"][..., KIND_UNSEEN] * 4.0
        hands = opponent_hand_sizes(x["players"])
        cols = torch.cat([hands, (unseen.sum(-1, keepdim=True) - hands.sum(-1, keepdim=True)).clamp_min(0)], -1)
        counts = balance(alloc, unseen, cols, self.iters)
        return {
            "tenpai": self.tenpai(opp),  # (B, 3, 3)
            "push": self.push(opp),  # (B, 3, 2)
            "tsumo": self.tsumo(opp),  # (B, 3, T)
            "wait": z[..., 0],  # (B, 3, 34)
            "ron": z[..., 1 : 1 + TIERS],  # (B, 3, 34, T)
            "alloc": alloc,  # (B, 34, 4) そろえる前
            "density": counts,  # (B, 34, 4) そろえた後の枚数
        }


def wall_estimate(out: dict[str, Tensor]) -> Tensor:
    """山読みの逆算：山にありそうな枚数（B, 34）。"""
    return out["density"][..., 3]


def opponent_extras(out: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """相手の読みから、各者のトークンに足す値（B, 4, 5）と、牌の種類ごとのロンされる確率（B, 34, 3）。"""
    t = torch.softmax(out["tenpai"], -1)
    p = torch.sigmoid(out["push"])
    opp = torch.cat([t, p], -1)
    players = torch.cat([torch.zeros_like(opp[:, :1]), opp], 1)
    return players, torch.sigmoid(out["wait"]).transpose(1, 2)


def cand_wait_read(x: dict[str, Tensor], kind_wait: Tensor) -> Tensor:
    """候補が切る牌の、相手3人それぞれにロンされる確率（B, C, 3）。切らない候補は0。"""
    disc = x["cand"][..., CAND_DISCARD : CAND_DISCARD + 34]  # (B, C, 34) one-hot
    return torch.einsum("bck,bko->bco", disc, kind_wait)


class ProgressNet(nn.Module):
    """手の進行を読むモデル（候補ごと）。"""

    USE = ("round", "players", "discards", "melds", "kinds", "cand")

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.enc = Encoder({"players": OPP_EXTRA, "cand": CAND_EXTRA}, width, layers)
        w = width
        self.heads = nn.ModuleDict(
            {
                "tenpai_turn": nn.Linear(w, TURN_BINS),
                "calls": nn.Linear(w, 4),
                "riichi": nn.Linear(w, 1),
                "good": nn.Linear(w, 1),
                "wait_kinds": nn.Linear(w, 3),
                "end": nn.Linear(w, END_KINDS),
                "folded": nn.Linear(w, 1),
                "win_turn": nn.Linear(w, TURN_BINS),
                "win_tier": nn.Linear(w, TIERS),
                "yaku": nn.Linear(w, YAKU),
            }
        )

    def forward(self, x: dict[str, Tensor]) -> dict[str, Tensor]:
        h = self.enc(x, self.USE)["cand"]
        out = {k: head(h) for k, head in self.heads.items()}
        for k in ("riichi", "good", "folded"):
            out[k] = out[k].squeeze(-1)
        return out


def peak_logits(center: Tensor, width: Tensor, n: int) -> Tensor:
    """段の並び（0〜n−1）の上の1つの山：段 j の点数 −（j − 中心）² ÷ 幅。中心と幅は網の出力（制限なし）から作る。"""
    c = torch.sigmoid(center) * (n - 1)
    w = (nn.functional.softplus(width) + 0.5) * (n / 4.0)  # 幅は段の数に比例させる（初めは広い山）
    j = torch.arange(n, device=center.device, dtype=center.dtype)
    return -((j - c.unsqueeze(-1)) ** 2) / w.unsqueeze(-1)


class PushNet(nn.Module):
    """押し引きの網：すべての入力を見て、決定を出す。"""

    USE = ("round", "players", "discards", "melds", "kinds", "cand", "groups")

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.enc = Encoder({"players": OPP_EXTRA, "cand": CAND_EXTRA}, width, layers)
        self.goal = nn.Linear(width, GOALS)
        self.tol = nn.Linear(width, 2)
        self.floor = nn.Linear(width, 2)

    def forward(self, x: dict[str, Tensor]) -> dict[str, Tensor]:
        h = self.enc(x, self.USE)
        r = h["round"][:, 0]
        t = self.tol(h["players"][:, 1:].contiguous())  # (B, 3, 2)
        f = self.floor(r)
        return {
            "goal": self.goal(r),  # (B, 3)
            "tol": peak_logits(t[..., 0], t[..., 1], TOL),  # (B, 3, TOL)
            "floor": peak_logits(f[..., 0], f[..., 1], FLOOR),  # (B, FLOOR)
        }


def compare(x: dict[str, Tensor], opp: dict[str, Tensor], progress: dict[str, Tensor], goal, tol, floor) -> Tensor:
    """決定と候補の比べ（B, C, COMPARE_DIM）。`goal`（B,）、`tol`（B, 3）、`floor`（B,）は選んだ段の番号。

    - 取りに行くもの：3つの印。
    - 放銃の許容（相手ごと）：その候補が切る牌で、許容を超える点数をロンされる見込み
      ＝ ロンされる確率の読み × 点数の段の読みのうち、許容の段以上の確率の合計。
    - 高打点の下限：テンパイの候補は、下限以上のロン（リーチして切る候補はリーチしたロン）になる待ちの枚数の割合。
      テンパイでない候補は、手の進行の読み「アガったときの点数の段」のうち、下限以上の確率の合計。
    """
    b, c = x["cand"].shape[:2]
    dev = x["cand"].device
    g = nn.functional.one_hot(goal, GOALS).float().unsqueeze(1).expand(b, c, GOALS)
    disc = x["cand"][..., CAND_DISCARD : CAND_DISCARD + 34]  # (B, C, 34)
    ron = torch.softmax(opp["ron"], -1)  # (B, 3, 34, T)
    j = torch.arange(TIERS, device=dev)
    over = (j.view(1, 1, -1) >= tol.unsqueeze(-1)).float()  # (B, 3, T) 許容を超える段
    p_over = (ron * over.unsqueeze(2)).sum(-1) * torch.sigmoid(opp["wait"])  # (B, 3, 34)
    exceed = torch.einsum("bck,bok->bco", disc, p_over)
    # 高打点の下限
    pts = x["cand"][..., CAND_POINTS : CAND_POINTS + 170].view(b, c, 34, 5)
    riichi = x["cand"][..., CAND_KIND + 1] > 0.5
    tier_ron = torch.round(torch.where(riichi.unsqueeze(-1), pts[..., 1], pts[..., 0]) * 22.0) - 1.0  # 段（なしは −1）
    waits = x["cand"][..., CAND_WAITS : CAND_WAITS + 34] * 4.0
    meet = ((tier_ron >= floor.view(-1, 1, 1).float()) & (tier_ron >= 0)).float()
    tenpai_meet = (meet * waits).sum(-1) / waits.sum(-1).clamp_min(1e-6)
    win = torch.softmax(progress["win_tier"], -1)  # (B, C, T)
    read_meet = (win * (j.view(1, 1, -1) >= floor.view(-1, 1, 1)).float()).sum(-1)
    tenpai = x["cand"][..., CAND_TENPAI] > 0.5
    floor_meet = torch.where(tenpai, tenpai_meet, read_meet).unsqueeze(-1)
    return torch.cat([g, exceed, floor_meet], -1)


class ActionNet(nn.Module):
    """行動の網：候補ごとに点数を付ける。点数状況は見ない（入力の側で外す）。"""

    USE = ("round", "players", "discards", "melds", "kinds", "cand")

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.enc = Encoder({"players": OPP_EXTRA, "cand": CAND_EXTRA + COMPARE_DIM + PROGRESS_SUMMARY}, width, layers)
        self.score = nn.Linear(width, 1)

    def forward(self, x: dict[str, Tensor]) -> Tensor:
        h = self.enc(x, self.USE)["cand"]
        return self.score(h).squeeze(-1).masked_fill(~x["cand_mask"], -1e9)


class ValueNet(nn.Module):
    """価値の網：局の成績の見込み。"""

    USE = ("round", "players", "discards", "melds", "kinds", "groups")

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.enc = Encoder({"players": OPP_EXTRA}, width, layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x: dict[str, Tensor]) -> Tensor:
        return self.head(self.enc(x, self.USE)["round"][:, 0]).squeeze(-1)


def progress_summary(progress: dict[str, Tensor]) -> Tensor:
    """手の進行の読みから、行動の網に渡す値（B, C, PROGRESS_SUMMARY）。"""
    end = torch.softmax(progress["end"], -1)
    tier = torch.softmax(progress["win_tier"], -1)
    j = torch.arange(TIERS, device=tier.device, dtype=tier.dtype)
    return torch.stack(
        [
            torch.sigmoid(progress["riichi"]),
            torch.sigmoid(progress["good"]),
            torch.sigmoid(progress["folded"]),
            end[..., 0],
            end[..., 1],
            end[..., 4],
            (tier * j).sum(-1) / 22.0,
        ],
        -1,
    )
