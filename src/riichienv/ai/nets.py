"""本番のモデルの網（設計書9章「本番のモデルの再設計・第2版」）：相手の読み、押し引き、打牌選択。

考える順番は、局面を見る → 相手を読む → 自分の手を測る → どこまで押すかを決める → 打牌を選ぶ。

相手の読みと押し引きの網は、同じ形のトークンの並び（`Encoder`）を Transformer に通す。トークンは、入力の
組み立て（`inputs.py`）の局・各者・捨て牌・副露・牌の種類・候補と、結果ごとの表のまとまり（17個。agent.py の
`outcome_tokens`）。種類ごとに全結合で同じ幅に直し、種類の印を足す。数が変わるもの（捨て牌・副露・候補）は、
詰め物を見ない印を使う。濃淡は、見えていない枚数を4つの行き先（相手3人の手、それ以外）に配る割合に、行と列の
合計を交互にそろえる計算（`balance`）をかけたもの。山読みの逆算（`wall_estimate`）は「それ以外」の列。

- `OpponentNet`（相手の読み）：相手3人ごとに、テンパイまでの遠さ（3つの分類）、待ち（牌の種類34ごとの確率）、
  当たったときの点数の区分（牌の種類ごと）、ツモられたときの点数の区分、手の中の濃淡、牌の種類ごとの「2枚以上
  持っている」「3枚以上持っている」。点数は、5つの区分（solo.py の `point_class`）。2026-11-13 の「次の打牌で
  起きたこと」は、ない。局の結末の見込み（`ends`）として、相手ごとの、局の終わりまでに和了する確率と、和了した
  ときの区分の確率と、局が流局で終わる確率も出す（打牌選択モデルの報酬関数の B に使う）。
- `opp_summary`：相手がテンパイする前の「高そうかどうか」の材料を、読みから規則で計算する（別の出力として
  学ばせない）。
- 自分の手を測る段は、手牌価値モデル（速度評価モデルと打点評価モデル。solo_nets.py の `SoloBrain`。学習の済んだ
  ものを固定で使う）。候補ごとに、狙い（速度、3900以上、7700以上、跳満以上）ごとの、狙いを満たして和了する確率と、
  流局したときにテンパイしている確率の、5つの数になる（`ODDS_DIM`）。
- `PushNet`（押し引き）：押しの度合い（自分の手をどれくらい押し進めるか。0〜1）と、相手ごとの引く度合い。毎巡、
  局面に加えて、配牌から前の巡までに自分が出した押し引き（`history_row`）を受け取る。打牌選択だけを学ばせる段階では、
  使わない（学習させる側がお題として渡す）。
- `DiscardNet`（打牌選択）：候補ごとの点数の材料（agent.py の `score_parts`）と、押し引きの決定（押しの度合いと、
  相手ごとの引く度合い）だけを受け取り、候補ごとの選びやすさ（ロジット）を出す。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from . import solo
from .inputs import BLOCK_DIM, DIMS, LAYOUT, N_CAND_KINDS

# Transformer の「推論の近道」（評価の状態で、勾配を取らないときに使う、まとめて計算する別の手順）を使わない。
# GPU では、近道の結果が、詰め物の入れ方（同じ場面を、ほかのどの場面と一緒に通すか）で変わり、対局のときと
# 学習のときで確率が食い違う（Colab の試し回しで、最初の更新の前の KL が約 7.8 になった）。
if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
    torch.backends.mha.set_fastpath_enabled(False)

TIERS = 24  # 点数の段の数（条件計算機の1つの「誰が、誰から」の段は22。余裕を持たせる）
GROUP_ROWS = 24  # 結果ごとの表の1つのまとまりの行の数（詰め物を含む）
ROW_DIM = 7  # 1行の値：自分の最終順位の確率4、成績の見込み、確定か、自分の点数の動き
GROUP_DIM = GROUP_ROWS * ROW_DIM + 1
N_GROUPS = 17
CLASSES = solo.N_CLASSES  # 点数の区分の数（5）
WIN_DIM = 3 + CLASSES  # 和了の候補の、だれから（自分から見た相手3人。ツモは、どれも0）と、点数の区分

OPPONENTS = 3  # 自分から見た相手（下家・対面・上家の順。各者のトークンの1〜3番）
AIMS = len(solo.AIMS)  # 手牌価値モデルの狙い（速度、3900以上、7700以上、跳満以上）
ODDS_DIM = AIMS + 1  # 手牌価値モデルの、候補ごとの確率：狙いごとの和了の確率と、流局したときにテンパイしている確率
ORDERS = 1 + OPPONENTS  # 押し引きの決定：押しの度合い、相手ごとの引く度合いの順
ORDER_PULL = 1  # 押し引きの決定の中の、相手ごとの引く度合いの始まり
# 加工した局情報（agent.py の `Task`）。点数が動く終わり方ごとに、そのあとの自分の最終成績。
# 終わり方の並び：自分の和了（ツモ、下家・対面・上家からのロン × 区分）、自分の放銃（相手3人 × 区分）、相手のツモ
# （相手3人 × 区分）、相手どうしのロン（和了る相手3人 × 放銃するほかの2人 × 区分）、牌山が尽きた流局（自分がテンパイ、
# ノーテン）。
SOURCES = 4
E_WIN = 0
E_DEAL = E_WIN + SOURCES * CLASSES
E_TSUMO = E_DEAL + OPPONENTS * CLASSES
E_RON = E_TSUMO + OPPONENTS * CLASSES
E_DRAW = E_RON + OPPONENTS * 2 * CLASSES
N_EVENTS = E_DRAW + 2
# 打牌選択の網が受け取る、加工した局情報：終わり方ごとの、最終成績の変わり方（N_EVENTS）、点数が動かなかったときの
# 最終成績、局の割引、この局より後に続く局の数（÷8）。成績は、成績の式の1着とラスの差で割る
VIEW_DIM = N_EVENTS + 2


class Outcomes:
    """局情報（`agent.Task.view` を束ねたもの。B, VIEW_DIM 以上）から、終わり方ごとの最終成績の変わり方を、名前で
    取り出す。値は、成績の式の1着とラスの差で割った最終成績の変わり方（上がれば正、下がれば負）。"""

    def __init__(self, view: Tensor):
        self.v = view.float()[:, :N_EVENTS]
        self.b = self.v.shape[0]

    def wins(self) -> Tensor:
        """自分の和了（B, だれから 4, 区分）。だれからは、ツモ、下家・対面・上家からのロンの順。"""
        return self.v[:, E_WIN:E_DEAL].reshape(self.b, SOURCES, CLASSES)

    def win_mean(self) -> Tensor:
        """自分の和了の、ツモと相手3人からのロンの4通りの平均（B, 区分）。だれから和了るかが分からないときに使う。"""
        return self.wins().mean(1)

    def deal_in(self) -> Tensor:
        """自分の放銃（B, 相手, 区分）。"""
        return self.v[:, E_DEAL:E_TSUMO].reshape(self.b, OPPONENTS, CLASSES)

    def tsumo(self) -> Tensor:
        """相手のツモ（B, 相手, 区分）。"""
        return self.v[:, E_TSUMO:E_RON].reshape(self.b, OPPONENTS, CLASSES)

    def ron(self) -> Tensor:
        """相手どうしのロン（B, 和了る相手, 放銃するほかの2人, 区分）。"""
        return self.v[:, E_RON:E_DRAW].reshape(self.b, OPPONENTS, 2, CLASSES)

    def draw(self) -> tuple[Tensor, Tensor]:
        """牌山が尽きた流局の、自分がテンパイだったときと、ノーテンだったとき（どちらも B）。"""
        return self.v[:, E_DRAW], self.v[:, E_DRAW + 1]


def _at(kind: str, name: str) -> int:
    """入力のまとまりの始まりの位置（inputs.py の LAYOUT。本体の inputs.rs を参照）。"""
    return next(s for n, s, _ in LAYOUT[kind]["groups"] if n == name)


# 入力の中の位置
KIND_UNSEEN = 36  # 牌の種類のトークンの、見えていない枚数（÷4）
RIICHI = 10  # 各者のトークンの、リーチしているかの印（inputs.rs）
PLAYER_MELDS = 13  # 各者のトークンの、副露の数（÷4）
CAND_KIND = _at("cand", "action")  # 候補のトークンの、行動の種類（N_CAND_KINDS。ツモ・ロンのアガリを含む）
CAND_DISCARD = CAND_KIND + N_CAND_KINDS  # 候補のトークンの、切る牌の種類（34）
CAND_WAITS = _at("cand", "waits")  # 候補のトークンの、待ち・受け入れの残り枚数（34種、÷4）
CAND_DRAW_TILES = _at("cand", "draw_tiles")  # 候補のトークンの、引く牌ごとの印（34種 × 進む・良くなる・役ありテンパイ）
KIND_DANGER = _at("kinds", "danger")  # 牌の種類のトークンの、相手3人ごとの、当たりうる形の数（3 × 5）
KIND_DORA = _at("kinds", "dora")  # 牌の種類のトークンの、ドラの枚数（0〜3の one-hot）


OPP_READ = 3 + CLASSES  # 各者に足す読み：テンパイまでの遠さ3、ツモられたときの点数の区分
OPP_SUMMARY = 9  # 各者に足す、規則で計算した材料（`opp_summary`）
# 牌の種類に足す読み：待ち3、当たったときの区分（3人）、濃淡4、2枚以上3、3枚以上3
KIND_READ = 3 + 3 * CLASSES + 4 + 3 + 3
CAND_READ = 3 + 3 * CLASSES  # 候補に足す読み：切る牌が当たる確率（相手3人）と、当たったときの区分（相手3人）
CAND_WALL = 4  # 候補の、山にありそうな枚数の合計（`cand_wall_read`）
READ_EXTRA = {
    "players": OPP_READ + OPP_SUMMARY,
    "kinds": KIND_READ,
    "cand": CAND_READ + CAND_WALL + ODDS_DIM,
}  # 押し引きの網
# 押し引きの網が受け取る、配牌から前の巡までの自分の押し引き（`history_row`）：巡ごとに、押しの度合いと相手ごとの
# 引く度合いと、その巡があるかの印。1局の自分の打牌は、鳴きで増えても24巡に収まる（それより多ければ、新しい
# 24巡だけを渡す）
HISTORY_TURNS = 24
HISTORY_STEP = 1 + OPPONENTS + 1
HISTORY_DIM = HISTORY_TURNS * HISTORY_STEP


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
    """相手の読みのモデル。正解は、どれも、その時点の相手の本当の手から作る（learn2.py の `truth_targets`）。"""

    USE = ("round", "players", "discards", "melds", "kinds")

    def __init__(self, width: int = 128, layers: int = 3, iters: int = 10):
        super().__init__()
        self.enc = Encoder(width=width, layers=layers)
        self.iters = iters
        w = width
        self.tenpai = nn.Linear(w, 3)
        self.tsumo = nn.Linear(w, CLASSES)
        self.opp_to_kind = nn.Linear(w, w)
        # 牌の種類ごと・相手ごと：待ち1、当たったときの区分、2枚以上1、3枚以上1、濃淡の配り方1
        self.kind_head = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1 + CLASSES + 2 + 1))
        self.other = nn.Linear(w, 1)
        self.end = nn.Linear(w, 1 + CLASSES)  # 相手ごとの、局の終わりまでに和了するか1と、和了したときの区分
        self.draw = nn.Linear(w, 1)  # 局が流局で終わるか（局のトークンから）

    def ends(self, x: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """局の結末の見込みのロジット：相手ごとの、局の終わりまでに和了するか1と、和了したときの区分
        （B, 3, 1 + 区分）と、局が流局で終わるか（B）。網の胴体には勾配を流さない（学ばせるのは、この2つの出力の
        重みだけ）。"""
        with torch.no_grad():
            h = self.enc(x, self.USE)
        return self.end(h["players"][:, 1:]), self.draw(h["round"][:, 0]).squeeze(-1)

    def forward(self, x: dict[str, Tensor]) -> dict[str, Tensor]:
        h = self.enc(x, self.USE)
        opp = h["players"][:, 1:].contiguous()  # (B, 3, W)
        kinds = h["kinds"]  # (B, 34, W)
        z = self.kind_head(kinds.unsqueeze(1) + self.opp_to_kind(opp).unsqueeze(2))  # (B, 3, 34, …)
        alloc = torch.cat([z[..., -1].transpose(1, 2), self.other(kinds)], -1)  # (B, 34, 4)
        unseen = x["kinds"][..., KIND_UNSEEN] * 4.0
        hands = opponent_hand_sizes(x["players"])
        cols = torch.cat([hands, (unseen.sum(-1, keepdim=True) - hands.sum(-1, keepdim=True)).clamp_min(0)], -1)
        return {
            "tenpai": self.tenpai(opp),  # (B, 3, 3)
            "tsumo": self.tsumo(opp),  # (B, 3, 区分)
            "wait": z[..., 0],  # (B, 3, 34)
            "ron": z[..., 1 : 1 + CLASSES],  # (B, 3, 34, 区分)
            "hold2": z[..., 1 + CLASSES],  # (B, 3, 34)
            "hold3": z[..., 2 + CLASSES],  # (B, 3, 34)
            "alloc": alloc,  # (B, 34, 4) そろえる前
            "density": balance(alloc, unseen, cols, self.iters),  # (B, 34, 4) そろえた後の枚数
            "end": self.end(opp),  # (B, 3, 1 + 区分) 局の終わりまでに和了するか、和了したときの区分
            "draw": self.draw(h["round"][:, 0]).squeeze(-1),  # (B,) 局が流局で終わるか
        }


def wall_estimate(out: dict[str, Tensor]) -> Tensor:
    """山読みの逆算：山にありそうな枚数（B, 34）。"""
    return out["density"][..., 3]


def cand_wait_read(x: dict[str, Tensor], kind_wait: Tensor) -> Tensor:
    """候補が切る牌の、相手3人それぞれにロンされる確率（B, C, 3）。切らない候補は0。"""
    disc = x["cand"][..., CAND_DISCARD : CAND_DISCARD + 34]  # (B, C, 34) one-hot
    return torch.einsum("bck,bko->bco", disc, kind_wait)


def cand_wall_read(x: dict[str, Tensor], wall: Tensor) -> Tensor:
    """候補ごとの、山にありそうな枚数（山読みの逆算）の合計（B, C, CAND_WALL。÷16）：待ち・受け入れの牌、
    引くと進む牌、引くと良くなる牌、引くと役ありのテンパイになる牌。"""
    b, c = x["cand"].shape[:2]
    waits = (x["cand"][..., CAND_WAITS : CAND_WAITS + 34] > 0).float()  # (B, C, 34)
    draw = (x["cand"][..., CAND_DRAW_TILES : CAND_DRAW_TILES + 102].view(b, c, 34, 3) > 0.5).float()
    masks = torch.cat([waits.unsqueeze(-1), draw], -1)  # (B, C, 34, 4)
    return torch.einsum("bckm,bk->bcm", masks, wall) / 16.0


def opp_summary(x: dict[str, Tensor], out: dict[str, Tensor]) -> Tensor:
    """相手ごとの、「高そうかどうか」の材料（B, 3, OPP_SUMMARY）。読み（濃淡、2枚以上、3枚以上）から、規則で計算する。

    ドラの枚数の見込み（÷4。赤は数えない）、字牌の対子の数の見込み（÷4）、字牌の暗刻の数の見込み（÷4）、色の寄り
    （萬子・筒子・索子・字牌の、手の中の割合）、対子の数の見込み（÷7）、暗刻の数の見込み（÷4）。
    役牌かどうか（場風・自風・三元牌）は分けず、字牌をまとめて数える。"""
    dens = out["density"][..., :3].transpose(1, 2)  # (B, 3, 34) 枚数の見込み
    dora = (x["kinds"][..., KIND_DORA : KIND_DORA + 4] * torch.arange(4, device=dens.device)).sum(-1)  # (B, 34)
    h2, h3 = torch.sigmoid(out["hold2"]), torch.sigmoid(out["hold3"])
    size = dens.sum(-1, keepdim=True).clamp_min(1.0)
    suits = torch.stack([dens[..., a:b].sum(-1) for a, b in ((0, 9), (9, 18), (18, 27), (27, 34))], -1) / size
    one = lambda v: v.unsqueeze(-1)  # noqa: E731
    return torch.cat(
        [
            one((dens * dora.unsqueeze(1)).sum(-1) / 4.0),
            one(h2[..., 27:].sum(-1) / 4.0),
            one(h3[..., 27:].sum(-1) / 4.0),
            suits,
            one(h2.sum(-1) / 7.0),
            one(h3.sum(-1) / 4.0),
        ],
        -1,
    )


def safe_kinds(x: dict[str, Tensor]) -> Tensor:
    """牌の種類ごと・相手3人ごとの、当たりうる形が1つも残っていない印（B, 34, 3）。本体が数えたコンボ数（待ちの種類
    5つ）が全部0の牌：現物・フリテン（リーチ後・同巡内の見逃し）と、形を作る牌が見えきった牌。"""
    b = x["kinds"].shape[0]
    return x["kinds"][..., KIND_DANGER : KIND_DANGER + 15].reshape(b, 34, 3, 5).sum(-1) == 0


def wait_prob(x: dict[str, Tensor], out: dict[str, Tensor]) -> Tensor:
    """牌の種類ごと・相手3人ごとの、ロンされる確率（B, 34, 3）。相手の読みのモデルの出力に、当たりうる形が1つも残って
    いない牌（`safe_kinds`）は0とする（網の出力はぴったり0にならないので、現物を確かに安全な牌として渡すため）。"""
    return torch.sigmoid(out["wait"]).transpose(1, 2).masked_fill(safe_kinds(x), 0.0)


def cand_ron_read(x: dict[str, Tensor], out: dict[str, Tensor]) -> Tensor:
    """候補が切る牌の、相手3人それぞれに当たる確率と、当たったときの点数の区分の確率（B, C, CAND_READ）。
    切らない候補は0。"""
    b, c = x["cand"].shape[:2]
    disc = x["cand"][..., CAND_DISCARD : CAND_DISCARD + 34]  # (B, C, 34) one-hot
    wait = wait_prob(x, out)  # (B, 34, 3)
    ron = torch.softmax(out["ron"], -1)  # (B, 3, 34, 区分)
    klass = torch.einsum("bck,bokt->bcot", disc, ron).reshape(b, c, 3 * CLASSES)
    return torch.cat([cand_wait_read(x, wait), klass], -1)


def read_inputs(x: dict[str, Tensor], out: dict[str, Tensor], odds: Tensor) -> dict[str, Tensor]:
    """相手の読みの出力すべてと、手牌価値モデルの確率 `odds`（B, C, ODDS_DIM）を足した写し（押し引きの網が
    受け取る）。足す幅は `READ_EXTRA`。"""
    b = x["kinds"].shape[0]
    opp = torch.cat([torch.softmax(out["tenpai"], -1), torch.softmax(out["tsumo"], -1), opp_summary(x, out)], -1)
    players = torch.cat([torch.zeros_like(opp[:, :1]), opp], 1)  # 自分の行は0
    wait = wait_prob(x, out)  # (B, 34, 3)
    ron = torch.softmax(out["ron"], -1).transpose(1, 2).reshape(b, 34, 3 * CLASSES)
    hold = [torch.sigmoid(out[k]).transpose(1, 2) for k in ("hold2", "hold3")]
    kinds = torch.cat([wait, ron, out["density"] / 4.0, *hold], -1)
    cand = torch.cat([cand_ron_read(x, out), cand_wall_read(x, wall_estimate(out)), odds], -1)
    xr = dict(x)
    xr["players"] = torch.cat([x["players"], players], -1)
    xr["kinds"] = torch.cat([x["kinds"], kinds], -1)
    xr["cand"] = torch.cat([x["cand"], cand], -1)
    return xr


def history_row(turns: list) -> np.ndarray:
    """配牌から前の巡までの自分の押し引き `turns`（巡ごとに、押しの度合いと相手ごとの引く度合い。古い順）を、押し引きの
    網が受け取る形（`HISTORY_DIM`）にする。巡 i は i 番目の行（その巡があるかの印を1にする）。まだない巡の行は0。"""
    out = np.zeros((HISTORY_TURNS, HISTORY_STEP), np.float32)
    recent = turns[-HISTORY_TURNS:]
    if recent:
        out[: len(recent), :-1] = np.asarray(recent, np.float32)
        out[: len(recent), -1] = 1.0
    return out.reshape(-1)


class PushNet(nn.Module):
    """押し引きの網：局の情報・相手の情報・自分の情報と、配牌から前の巡までに自分が出した押し引き（`history_row`。
    局のトークンに足す）を見て、2つを出す（どれもロジット。シグモイドで0〜1の度合いになる）。

    - 押しの度合い（B）：自分の手を和了に向けてどれくらい押し進めるか。押しは相手に向けてするものではないので、
      自分の手について1つ。局のトークンから出す。
    - 相手ごとの引く度合い（B, 3）：その相手への放銃をどれくらい避けるか。各者のトークン（相手3人）から出す。
    前の巡までの押し引きを受け取るので、この手をここまでどう押し引きしてきたかを見て、この巡の続きを決められる。
    正解は、同じ配牌からの打ち比べで作る（push_learn.py）。"""

    USE = ("round", "players", "discards", "melds", "kinds", "cand", "groups")

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        extra = {**READ_EXTRA, "round": READ_EXTRA.get("round", 0) + HISTORY_DIM}
        self.enc = Encoder(extra, width, layers)
        self.policy = nn.Linear(width, 1)
        self.pull = nn.Linear(width, 1)

    def forward(self, x: dict[str, Tensor], history: Tensor) -> tuple[Tensor, Tensor]:
        """押しの度合い（B）・相手ごとの引く度合い（B, 3）のロジット。`x` は `read_inputs` の写し、`history` は前の
        巡までの押し引き（B, HISTORY_DIM）。"""
        x = dict(x)
        x["round"] = torch.cat([x["round"], history.to(x["round"].dtype)], -1)
        h = self.enc(x, self.USE)
        r = h["round"][:, 0]
        pull = self.pull(h["players"][:, 1:]).squeeze(-1)
        return self.policy(r).squeeze(-1), pull


PARTS = AIMS + AIMS + OPPONENTS + OPPONENTS  # 候補ごとの点数の材料（agent.py の `score_parts`）


class DiscardNet(nn.Module):
    """打牌選択の網：押し引きの決定と、候補ごとの点数の材料だけを見て、候補の中から1つを選ぶ。打牌・鳴き・リーチ・
    和了を扱う。

    受け取るもの：候補ごとの点数の材料（agent.py の `score_parts`。狙いごとの和了の確率、和了したときとしなかった
    ときの最終成績の差、相手ごとの当たる確率、当たったときの最終成績の変わり方）と、押し引きの決定（押しの度合いと、
    相手ごとの引く度合い）。点数の材料を組み立てた後の点数は受け取らない（受け取ると、押し引きの決定を使わなくても
    点数を読めてしまう）。候補ごとに同じ全結合の網を通して、候補ごとの選びやすさ（ロジット。B, C。詰め物の候補は
    −1e9）を出す。"""

    def __init__(self, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(PARTS + ORDERS, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)
        )

    def forward(self, parts: Tensor, orders: Tensor, mask: Tensor) -> Tensor:
        """`parts`（B, C, PARTS）、`orders`（B, ORDERS）、`mask`（B, C。本物の候補）。"""
        wide = orders.to(parts.dtype).unsqueeze(1).expand(-1, parts.shape[1], -1)
        return self.net(torch.cat([parts, wide], -1)).squeeze(-1).masked_fill(~mask, -1e9)
