"""本番のモデルの打ち手：判断の場面ごとに、設計書9章「本番のモデルの再設計・第2版」の順番で決める。

1. 局面を見る：結果ごとの表（`outcome_tokens`。条件計算機の行に、局の分析モデルの値を付けたもの）。
2. 相手を読む：相手の読みの網（`nets.OpponentNet`）。
3. 自分の手を測る：手牌価値モデル（速度評価モデルと打点評価モデル。solo_nets.py の `SoloBrain`。学習の済んだものを
   固定で使う）が、候補ごとに、狙いごとの和了の確率と、流局したときにテンパイしている確率を出す（`solo_odds`）。
4. どこまで押すかを決める：押しの度合い（自分の手をどれくらい押し進めるか。0〜1）と、相手ごとの引く度合い（設計書
   9章「4. 押し引き」）。打牌選択だけを学ばせる段階では、押し引きの網を使わない。押し引きの決定は、学習させる側が、
   お題として外から渡す（`choose` の `orders`。作り手は reward.py の `PushOrders`）。モデルの中では作らない。
5. 打牌を選ぶ：打牌選択の網（`nets.DiscardNet`）が、候補ごとの点数の材料（`score_parts`）と、押し引きの決定を
   受け取って、候補ごとの選びやすさを出し、その中から1つを選ぶ。評価では、いちばん選びやすいもの。学習の対局では、
   その確率で選び、ときどきわざと選ぶ（`Explore`。選ぶ候補の割合は `call_start`）。場面ごとに引き直した
   乱数（`Dice`）で決める。

場面に付けるもの（`prepare`。対局を進める側が、場面を作るときに呼ぶ）：打点評価モデルに渡す、候補ごとの届く区分
（`Scene.reach`）と、和了の候補の、だれからの和了かと点数の区分（`Scene.win`）。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn

from riichienv import Conditions, GameRule, HandEvaluator
from riichienv import _riichienv as core

from . import nets, solo
from .inputs import CHI, DAIMINKAN, PASS, PON, RON, TSUMO, Scene, batch, fill
from .solo_nets import SoloBrain, reach_of

CALLS = (CHI, PON, DAIMINKAN)


@dataclass(frozen=True)
class Explore:
    """打牌をわざと選ぶ決まり（学習させる側が渡す。設定の `learn_explore_action`・`learn_call_chances`・
    `learn_no_call_share`）：わざと選ぶ割合（rate）と、鳴ける場面の候補の重み（`call_start`）の決め方。鳴ける場面の
    重みは、わざと選ぶ打牌だけで見て、1局（鳴ける場面が平均 call_chances 回）を通して1回も鳴かない局の割合が
    no_call_share になるように置く。call_chances の既定 3.2 は、学習の対局で測った、1局に来る鳴ける場面の数の平均。"""

    rate: float = 0.0
    call_chances: float = 3.2
    no_call_share: float = 0.5


NO_EXPLORE = Explore()  # わざと選ばない（評価の対局など）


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
class Task:
    """加工した局情報（席1つから見たもの）。学習の1局勝負でも評価の対局でも、実際の点数状況の表から作る（`table_task`）。

    `base` は、点数が動かなかったときの自分の最終成績、`final`（N_EVENTS）は、点数が動く終わり方ごとの、そのあとの
    自分の最終成績（成績の式の値。残りの局を織り込んだ見込みなので、局の割引はこの中に入っている）。`remaining` は、
    この局より後に続く局の数、`scale` は、成績の式の1着とラスの差（打牌選択の網に渡すときに割る）。"""

    base: float
    final: np.ndarray
    remaining: int
    scale: float

    def view(self) -> np.ndarray:
        """打牌選択の網が受け取る形（VIEW_DIM）。"""
        tail = [self.base / self.scale, min(self.remaining, 8) / 8.0]
        return np.concatenate([(self.final - self.base) / self.scale, tail]).astype(np.float32)


@lru_cache(maxsize=4)
def tier_classes(rule: str) -> np.ndarray:
    """点数の段（条件計算機の段）から、点数の区分への表（ロンかツモか, 子か親か, 段）。"""
    c = core.ai_conditions([25000] * 4, 0, 0, 0, 0, 2, GameRule.preset(rule))
    col = {name: i for i, name in enumerate(c["columns"])}
    t = np.frombuffer(c["table"], "<i4").reshape(c["rows"], len(col))
    out = np.full((2, 2, nets.TIERS), -1, np.int64)
    for kind in (0, 1):  # 0＝ロン、1＝ツモ
        for dealer, winner in ((1, 0), (0, 1)):  # 親は席0
            for r in t[(t[:, col["kind"]] == kind) & (t[:, col["winner"]] == winner)]:
                out[kind, dealer, r[col["tier"]]] = solo.point_class(int(r[col[f"delta{winner}"]]), bool(dealer))
    for part in out.reshape(-1, nets.TIERS):  # 一覧にない上の段は、いちばん上の区分
        part[part < 0] = nets.CLASSES - 1
    return out


def hand_class(hora: dict, oya: int, honba_paid: int) -> int:
    """和了の記録 `hora` の、手の大きさの区分。払われた点数の合計から、本場の分（`honba_paid`。その局の本場 × ルールの
    本場の点数）を除いた、手の点数で決める（供託は、払われた点数に入らない）。"""
    paid = -sum(d for d in hora["deltas"] if d < 0) - honba_paid
    return solo.point_class(paid, hora["actor"] == oya)


def score_parts(x: dict[str, Tensor], opp: dict[str, Tensor], odds: Tensor, win: Tensor) -> Tensor:
    """候補ごとの点数の材料（B, C, PARTS）。打牌選択モデルが受け取り、学習の処理が報酬関数（reward.py の
    `candidate_scores`）に使う。値の単位は、局情報と同じ、成績の式の1着とラスの差で割った最終成績の変わり方（上がれば
    正、下がれば負）。並びは次の4つ：

    - P_k(c)（狙いごとに4つ）：手牌価値モデルが出す、候補 c を切ったあと狙い k を守って打ったときに、狙い k を満たして
      和了する確率。和了の候補は、その和了が狙い k を満たせば1、満たさなければ0。
    - W_k − B(c)（狙いごとに4つ）：W_k は、局の分析モデルが出す、狙い k の下限の区分（`solo.AIM_CLASS`）で和了した
      ときの最終成績の変わり方（ツモと相手3人からのロンの平均）。B(c) は、このAIが和了しなかったときに、局の終わり
      までの相手の和了と流局で、最終成績がどれだけ変わるかの見込み：Σ 相手 o（Q_o × E_o）＋ Q_流局 × F(c)。Q_o は
      相手の読みのモデルが出す、相手 o が局の終わりまでに和了する確率。E_o ＝ Σ 区分 r_o(区分) × V_o(区分)。r_o は
      相手の読みのモデルが出す、相手 o が和了したときの区分の確率、V_o は局の分析モデルが出す、相手 o がその区分で
      和了したときの最終成績の変わり方（相手 o のツモと、相手 o の他の相手からのロンの、2通りの平均。他の相手からの
      ロンは、放銃する2人の平均）。Q_流局 は相手の読みのモデルが出す、局が流局で終わる確率。F(c) ＝ T(c) ×
      V_テンパイ ＋（1 − T(c)）× V_ノーテン。T(c) は速度評価モデルが出す、候補 c を切ったあと流局したときにテンパイ
      している確率、V_テンパイ・V_ノーテンは局の分析モデルが出す、流局のときにこのAIがテンパイ・ノーテンだった場合の
      最終成績の変わり方。
    - H_o(c)（相手ごとに3つ）：相手の読みのモデルが出す、候補 c の牌が相手 o に当たる確率。切らない候補は0。
    - L_o(c)（相手ごとに3つ）：候補 c の牌が相手 o に当たったときの最終成績の変わり方：Σ 区分 q_o(c, 区分) × D_o(区分)。
      q_o は相手の読みのモデルが出す、当たったときの区分の確率、D_o は局の分析モデルが出す、相手 o にその区分で放銃
      したときの最終成績の変わり方。

    詰め物の候補は0。"""
    c = nets.CLASSES
    out = nets.Outcomes(x["view"])
    b, width = x["cand"].shape[:2]
    odds = odds.float()
    chance, tenpai = odds[..., : nets.AIMS], odds[..., nets.AIMS]
    # 和了の候補は、狙いを満たすかどうかが決まっている
    won = win.float()[..., nets.OPPONENTS :]  # (B, C, 区分)
    klass = (won * torch.arange(c, device=won.device)).sum(-1, keepdim=True)
    meets = (klass >= torch.as_tensor(solo.AIM_CLASS, device=won.device)).float()  # (B, C, 狙い)
    chance = torch.where(won.sum(-1, keepdim=True) > 0, meets, chance)
    # W_k − B(c)
    w = out.win_mean()[:, list(solo.AIM_CLASS)]  # (B, 狙い)
    end = opp["end"].float()
    q = torch.sigmoid(end[..., 0])  # (B, 相手)
    r = torch.softmax(end[..., 1:], -1)  # (B, 相手, 区分)
    e = (r * (out.tsumo() + out.ron().mean(2)) / 2.0).sum(-1)  # (B, 相手)
    q_draw = torch.sigmoid(opp["draw"].float())  # (B,)
    ready, noten = out.draw()
    f = tenpai * ready[:, None] + (1.0 - tenpai) * noten[:, None]  # (B, C)
    base = (q * e).sum(-1, keepdim=True) + q_draw[:, None] * f  # (B, C)
    gap = w[:, None, :] - base[..., None]  # (B, C, 狙い)
    # H_o(c)、L_o(c)
    read = nets.cand_ron_read(x, opp).float()
    hit = read[..., : nets.OPPONENTS]  # (B, C, 相手)
    q_class = read[..., nets.OPPONENTS :].reshape(b, width, nets.OPPONENTS, c)  # (B, C, 相手, 区分)
    lose = (q_class * out.deal_in()[:, None]).sum(-1)  # (B, C, 相手)
    parts = torch.cat([chance, gap, hit, lose], -1)
    return parts * x["cand_mask"].float().unsqueeze(-1)


def ron_event(winner: int, loser: int) -> int:
    """相手どうしのロンの、終わり方の並びの始まり（区分を足して使う）。`winner`・`loser` は自分から見た相手の番号
    （0〜2：下家・対面・上家）。放銃するほかの2人は、自分から見た順で数える。"""
    others = [o for o in range(nets.OPPONENTS) if o != winner]
    return nets.E_RON + (winner * 2 + others.index(loser)) * nets.CLASSES


def table_task(table: dict, me: int, oya: int, rule: str, scale: float, remaining: int) -> Task:
    """実際の点数状況の表（条件計算機の行に、局の分析モデルの値を付けたもの）から作る加工した局情報（評価の対局）。
    最終成績は、表の行ごとの成績の見込み（対局が終わる行は、確定の値）。区分の中の行（点数の段）と、流局のテンパイの
    組み合わせは、平均する。その区分の行がなければ、近い区分の値を使う。"""
    cond = table["conditions"]
    rows = np.frombuffer(cond["table"], "<i4").reshape(cond["rows"], len(cond["columns"]))
    col = {name: i for i, name in enumerate(cond["columns"])}
    groups = np.frombuffer(cond["groups"], "<i4").reshape(17, 2)
    tiers = tier_classes(rule)  # （ロンかツモか, 子か親か, 段）→ 区分
    pay = np.asarray(table["payoff"][:, me], np.float64)

    def per_class(winner: int, loser: int) -> np.ndarray:
        start, n = groups[winner * 4 + loser]
        idx = np.arange(start, start + n)
        kind = (rows[idx, col["kind"]] == 1).astype(int)  # 0＝ロン、1＝ツモ
        klass = tiers[kind, int(winner == oya), np.minimum(rows[idx, col["tier"]], nets.TIERS - 1)]
        out, have = np.zeros(nets.CLASSES), np.zeros(nets.CLASSES, bool)
        for k in range(nets.CLASSES):
            if (klass == k).any():
                out[k], have[k] = pay[idx[klass == k]].mean(), True
        for k in range(nets.CLASSES):  # ない区分は、近い区分（下を先に）
            if not have[k]:
                out[k] = out[min(np.flatnonzero(have), key=lambda j: (abs(j - k), j))]
        return out

    seat = lambda o: (me + 1 + o) % 4  # noqa: E731  o＝0〜2：下家・対面・上家
    final = np.zeros(nets.N_EVENTS)
    final[nets.E_WIN : nets.E_DEAL] = np.concatenate(
        [per_class(me, me)] + [per_class(me, seat(o)) for o in range(nets.OPPONENTS)]
    )
    for o in range(nets.OPPONENTS):
        final[nets.E_DEAL + o * nets.CLASSES : nets.E_DEAL + (o + 1) * nets.CLASSES] = per_class(seat(o), me)
        final[nets.E_TSUMO + o * nets.CLASSES : nets.E_TSUMO + (o + 1) * nets.CLASSES] = per_class(seat(o), seat(o))
        for y in range(nets.OPPONENTS):
            if y != o:
                at = ron_event(o, y)
                final[at : at + nets.CLASSES] = per_class(seat(o), seat(y))
    draw = rows[:, col["kind"]] == 2
    mine = (rows[:, col["tenpai"]] >> me) & 1
    for j, flag in enumerate((1, 0)):  # 自分がテンパイ、ノーテン
        final[nets.E_DRAW + j] = pay[draw & (mine == flag)].mean()
    base = float(pay[np.flatnonzero(draw & (rows[:, col["tenpai"]] == 0))[0]])
    return Task(base, final, remaining, scale)


@dataclass
class Dice:
    """判断の場面1つの乱数（0〜1）：打牌をわざと選ぶか、わざと選ぶならどの候補か、網の確率で選ぶときの乱数。
    場面ごとに引き直す。"""

    action: float
    pick: float
    sample: float

    @classmethod
    def draw(cls, rng: np.random.Generator) -> Dice:
        v = rng.random(3)
        return cls(float(v[0]), float(v[1]), float(v[2]))


class Brain(nn.Module):
    """網をまとめたもの（1つの世代）：相手の読み、押し引き、打牌選択。"""

    def __init__(self, width: int = 128, layers: int = 3):
        super().__init__()
        self.opp = nets.OpponentNet(width, layers)
        self.push = nets.PushNet(width, layers)
        self.discard = nets.DiscardNet(width)
        self.width, self.layers = width, layers

    @torch.no_grad()
    def reads(self, x: dict[str, Tensor]) -> dict[str, Tensor]:
        """相手の読みの出力。勾配は流さない（局の結末の見込みの出力は、`OpponentNet.ends` で別に学ばせる）。"""
        return self.opp(x)

    def discard_out(self, parts: Tensor, orders: Tensor, mask: Tensor) -> Tensor:
        """打牌選択の網の、候補ごとの選びやすさ（B, C。詰め物の候補は −1e9）。`parts`（B, C, PARTS）は候補ごとの点数の
        材料（`nets.score_parts`）、`orders`（B, ORDERS）は押し引きの決定（押しの度合い、相手ごとの引く度合い）。"""
        return self.discard(parts, orders, mask)

    def load_saved(self, state: dict) -> None:
        """保存した重みを読む。押し引きの網は、保存したものと形が違う重み（前の巡までの押し引きを受け取る前の網など）
        と、保存したものにない重みを、今の網の重みのまま使い、今の網にない重み（前に出していた成績の見込み）は捨てる
        （押し引きの網は、押し引きの学習の前は学ばせていない）。"""
        state = dict(state)
        mine = self.state_dict()
        for k in list(state):
            if k.startswith("push.") and k not in mine:
                del state[k]
        for k, v in mine.items():
            if k.startswith("push.") and (k not in state or state[k].shape != v.shape):
                state[k] = v
        self.load_state_dict(state)


def to_batch(scenes: list[Scene], groups: list[np.ndarray], views: list[np.ndarray], device) -> dict[str, Tensor]:
    """場面と、結果ごとの表と、加工した局情報（`Task.view`）を、網に通すテンソルの辞書にする。"""
    x = batch(scenes, device)
    x["groups"] = torch.from_numpy(np.stack(groups)).to(device)
    x["view"] = torch.from_numpy(np.stack(views)).to(device)
    return x


def call_start(scenes: list[Scene], width: int, explore: Explore = NO_EXPLORE) -> np.ndarray:
    """鳴ける場面の、候補ごとの重み（対数）（B, width）。ほかは0。打牌をわざと選ぶときの、候補の割合に使う。

    鳴ける場面の候補は、「鳴かない」が1つ、「鳴いて切る」が鳴き方×切る牌の数だけ並ぶ。しかも1局に何度も来る。
    同じ割合で選ぶと、鳴かなかった局がほとんど集まらない。そこで、わざと選ぶ打牌だけで見て「1局を通して1回も
    鳴かない」が `explore.no_call_share` になるように、「鳴かない」と、鳴く側の全部の重みを置く（鳴く側の中は、
    同じ重み）。重みの合計は、候補の数のままにする（ロンの候補の取り分を変えない）。"""
    stay = explore.no_call_share ** (1.0 / explore.call_chances)  # 鳴ける場面1回で、鳴かない確率
    out = np.zeros((len(scenes), width), np.float32)
    for i, s in enumerate(scenes):
        calls = np.isin(s.cand_kinds, CALLS)
        passing = s.cand_kinds == PASS
        n = int(calls.sum())
        if n and passing.any():
            out[i, : len(calls)][passing] = math.log(stay * (n + 1))
            out[i, : len(calls)][calls] = math.log((1.0 - stay) * (n + 1) / n)
    return out


@torch.no_grad()
def solo_odds(evals: SoloBrain, scenes: list[Scene], x: dict[str, Tensor]) -> Tensor:
    """手牌価値モデルの、候補ごとの確率（B, C, ODDS_DIM）：狙い（速度、3900以上、7700以上、跳満以上）ごとの、候補を
    切ったあと狙いを守って打ったときに狙いを満たして和了する確率（速度は速度評価モデル、ほかは打点評価モデル）と、
    速度評価モデルが出す、流局したときにテンパイしている確率。詰め物の候補は0。

    `x` は、`scenes` を束ねた入力（`inputs.batch`）。手牌価値モデルは、相手の河と点数状況を見ない（solo_nets.py）。"""
    b, c = x["cand"].shape[:2]
    device = x["cand"].device
    speed = torch.sigmoid(evals.speed(x)[3].float())  # (B, C, 2)
    out = [speed[..., 0]]
    reach = reach_of(scenes, c, device)
    for aim in range(nets.AIMS - 1):
        out.append(torch.sigmoid(evals.points(x, torch.full((b,), aim, device=device), reach)[3][..., 0].float()))
    out.append(speed[..., 1])
    return torch.stack(out, -1) * x["cand_mask"].unsqueeze(-1)


def win_info(env, me: int, info: dict) -> np.ndarray:
    """候補ごとの、和了の中身（候補の数, WIN_DIM）：だれからのロンか（自分から見た下家・対面・上家。ツモは、どれも0）
    と、点数の区分（one-hot）。和了でない候補は、すべて0。

    点数は、いま見えているものだけで数える（裏ドラは数えない。一発・海底・河底・嶺上・槍槓の1翻も数えない）。
    それらの役しかない和了は、いちばん下の区分にする。槍槓は、だれからかを入れない。"""
    out = np.zeros((len(info["kinds"]), nets.WIN_DIM), np.float32)
    for i, kind in enumerate(info["kinds"]):
        if int(kind) not in (TSUMO, RON):
            continue
        tsumo = int(kind) == TSUMO
        tiles = list(env.hands[me])
        tile = env.drawn_tile if tsumo else info["first"][i].tile
        if tsumo:
            tiles.remove(tile)
        elif env.last_discard is not None and env.last_discard[1] == tile:
            out[i, (env.last_discard[0] - me) % 4 - 1] = 1.0
        dealer = me == env.oya
        cond = Conditions(
            tsumo=tsumo,
            riichi=bool(env.riichi_declared[me]),
            player_wind=(me - env.oya) % 4,
            round_wind=env.round_wind,
        )
        res = HandEvaluator(sorted(tiles), list(env.melds[me])).calc(
            tile, list(env.dora_indicators), cond, None, env.rule
        )
        total = 0
        if res.is_win:
            total = solo.tsumo_total(res, dealer) if tsumo else int(res.ron_agari)
        out[i, 3 + solo.point_class(total, dealer)] = 1.0
    return out


def prepare(env, me: int, obs, scene: Scene, info: dict) -> Scene:
    """場面に、候補ごとの届く区分（`reach`）と、和了の候補の中身（`win`）を付ける。"""
    scene.reach = solo.reach_marks(env, me, scene, info, int(obs.wall_remaining))
    scene.win = win_info(env, me, info)
    return scene


def win_batch(scenes: list[Scene], width: int, device) -> Tensor:
    """場面の並びの、和了の候補の中身（B, `width`, WIN_DIM）。"""
    out = np.zeros((len(scenes), width, nets.WIN_DIM), np.float32)
    for i, s in enumerate(scenes):
        out[i, : len(s.win)] = s.win
    return torch.from_numpy(out).to(device)


def half(s: Scene) -> Scene:
    """場面を、半分の細かさの数にした写し（学習まで持っておく間の、メモリを減らす）。`reach`・`win` は、そのまま。"""
    h = lambda a: a.astype(np.float16)  # noqa: E731
    out = Scene(h(s.round), h(s.players), h(s.discards), h(s.melds), h(s.kinds), h(s.cand), s.blocks, s.cand_kinds)
    out.reach, out.win = s.reach, s.win
    return out


def full(s: Scene) -> Scene:
    f = lambda a: a.astype(np.float32)  # noqa: E731
    out = Scene(f(s.round), f(s.players), f(s.discards), f(s.melds), f(s.kinds), f(s.cand), s.blocks, s.cand_kinds)
    out.reach, out.win = s.reach, s.win
    return out


@dataclass
class Choice:
    """1つの判断の場面で選んだもの。"""

    push: float  # 押しの度合い（0〜1。お題）
    action: int
    prob: float  # 選んだ候補の、打牌選択の網の確率
    odds: np.ndarray  # (候補の数, ODDS_DIM) 手牌価値モデルの確率（学習のときに、手牌価値モデルを通し直さないため）
    danger: np.ndarray | None = (
        None  # (候補の数, 3) 相手の読みのモデルが出した、候補が相手ごとに当たる確率（報告に使う）
    )
    chance: float = 0.0  # わざと選ぶときに、この候補が選ばれる確率（`call_start` の重みの割合）
    pull: np.ndarray | None = None  # (3,) 相手ごとの引く度合い（0〜1。お題）
    # (1 ＋ 3,) 押し引きの網がお題を出したとき、乱数を足した後のロジット（押し・引く。push_learn.py）
    raw: np.ndarray | None = None
    # (HISTORY_DIM,) この席が配牌から前の巡までに出した押し引き（`nets.history_row`。押し引きの網の入力。push_learn.py）
    history: np.ndarray | None = None

    def orders(self) -> np.ndarray:
        """打牌選択の網に渡した、押し引きの決定（ORDERS）：押しの度合い、相手ごとの引く度合い。"""
        pull = np.zeros(nets.OPPONENTS) if self.pull is None else self.pull
        return np.concatenate([[self.push], pull]).astype(np.float32)


def _pick(weights: np.ndarray, u: float) -> int:
    """重み `weights`（負でない）の割合で、0〜1の乱数 `u` から候補を1つ選ぶ。"""
    cum = np.cumsum(weights)
    return int(min(np.searchsorted(cum, u * cum[-1], side="right"), len(cum) - 1))


@torch.no_grad()
def choose(
    brain: Brain,
    evals: SoloBrain,
    scenes,
    groups,
    views,
    dice: list[Dice],
    device,
    greedy: bool,
    orders: Callable,
    explore: Explore = NO_EXPLORE,
    draws: list[np.ndarray] | None = None,
    history: list[np.ndarray] | None = None,
) -> list[Choice]:
    """場面の並びについて、行動を選ぶ。押し引きの決定は、お題として `orders` から受け取る（`orders(x, u, odds)` が、
    押しの度合い (B) と、相手ごとの引く度合い (B, 3) を返す。学習させる側が渡す）。`draws` は、場面ごとの、その席の
    乱数（卓が局の始まりに引き、1巡ごとに動かす。reward.py の `PushOrders.draws`・`walk`。`u` として渡す）。渡さな
    ければ、押しの度合いの乱数は1。`greedy` なら、打牌選択の網のいちばん選びやすい候補。そうでなければ、網の確率で
    選び、`explore`（`Explore`）の決まりでわざと選ぶ。
    `orders` には、キーワードで `brain`（この網）と `opp`（相手の読みの出力）も渡す（押し引きの網でお題を出す
    push_learn.py の `NetOrders` が使う）。3つ目を返せば、場面ごとのロジットとして `Choice.raw` に残す。
    `dice` は場面ごとの乱数（評価では使わない）。`history` は場面ごとの、その席が配牌から前の巡までに出した押し引き
    （`nets.history_row`。渡さなければ、まだない）。`orders` にキーワード `history`（B, HISTORY_DIM）で渡し、
    `Choice.history` に残す（押し引きの網が受け取り、学習で入力を作り直す）。"""
    n = len(scenes)  # MPS では束を段に詰める（inputs.fill）。足した行の答えは捨てる
    dice = dice[:n]
    scenes, groups, views = (fill(list(v), device) for v in (scenes, groups, views))
    x = to_batch(scenes, groups, views, device)
    odds = solo_odds(evals, scenes, x)
    opp = brain.reads(x)
    plain = np.ones(1, np.float32)  # 押しの度合いの乱数だけ
    u = fill(list(draws if draws is not None else [plain] * n), device)
    past = fill(list(history if history is not None else [np.zeros(nets.HISTORY_DIM, np.float32)] * n), device)
    past_t = torch.from_numpy(np.stack(past)).to(device)
    decided_by = orders(x, torch.from_numpy(np.stack(u)).to(device), odds, brain=brain, opp=opp, history=past_t)
    push, pull = decided_by[:2]  # (B,)、(B, 3)
    raw = decided_by[2] if len(decided_by) > 2 else None  # 押し引きの網のロジット（push_learn.py の `NetOrders`）
    danger = nets.cand_ron_read(x, opp)[..., : nets.OPPONENTS]
    win = win_batch(scenes, x["cand"].shape[1], device)
    parts = score_parts(x, opp, odds, win)
    decided = torch.cat([push[:, None], pull], -1)
    prob = torch.softmax(brain.discard_out(parts, decided, x["cand_mask"]).float(), -1)
    action = prob.argmax(-1).cpu().numpy()
    weights = np.exp(call_start(scenes, x["cand"].shape[1], explore)) * x["cand_mask"].cpu().numpy()
    cpu = lambda t: t[:n].float().cpu().numpy()  # noqa: E731
    probs, odds, push, pull, danger = cpu(prob), cpu(odds), cpu(push), cpu(pull), cpu(danger)
    raw = None if raw is None else cpu(raw)
    out, f2 = [], np.float16
    for i in range(n):
        a = int(action[i])
        k = scenes[i].n_cands
        if not greedy:
            explored = dice[i].action < explore.rate
            a = _pick(weights[i, :k], dice[i].pick) if explored else _pick(probs[i, :k], dice[i].sample)
        chance = float(weights[i, a] / weights[i, :k].sum())
        p = float(probs[i, a])
        out.append(
            Choice(
                float(push[i]),
                a,
                p,
                odds[i, :k].astype(f2),
                danger[i, :k].astype(f2),
                chance,
                pull[i],
                None if raw is None else raw[i],
                None if history is None else history[i],
            )
        )
    return out
