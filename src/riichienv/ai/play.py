"""本番のモデルの打ち手で、対局をいくつも同時に進める（学習のデータ集めと、評価で共通）。

`play(tables, brains, evals, analysis, ...)` は、卓（`TableSpec`）の並びを、同時に `n_envs` 卓ずつ最後まで打つ。
判断の場面は、卓をまたいで打ち手ごとにまとめ、1回で網に通す（agent.py の `choose`）。

- 和了れる場面も、和了るか見送るかを、打牌選択のモデルが決める（候補に「ツモで和了る」「ロンで和了る」が入る）。
  選べる行動が1つしかない場面は、モデルに通さない。
- 全ツッパの機械の席（`MACHINE`）は、本体の `zentsuppa_action` で打つ。
- 残した世代の席（世代の番号）は、`brains` のその番号の網で打つ（押し引きのお題も、最新の重みの席と同じく渡す）。
- 局の始まりに、局の分析モデルで、4人の成績の見込みを出す（`outlook`）。局の終わりの値（次の局の始まりの見込み。
  対局が終わったときは、成績の式の確定の値）との差が、局の成績。
- 結果ごとの表（`agent.outcome_tokens`）は、点数と供託が変わったとき（局の始まりとリーチの成立）だけ作り直す。
- 加工した局情報（`agent.Task`）：実際の点数状況の表（局の分析モデルの見込み）から作る（`agent.table_task`）。
  評価の対局では、表が変わるたび（リーチの成立）に作り直す。学習の1局勝負では、局の始まりに作ったものをお題として
  持ち続け、局の途中でリーチ棒が出たときだけ、席ごとに `TableSpec.task_redraw` の確率で、そのときの表から作り直す。
- 押し引きのお題の乱数：局の始まり（と、同じ局を打ち直すとき）に、卓が席ごとに引き（`push_draw`。reward.py の
  `PushOrders.draws`。学習させる側が渡した作り手 `orders` のもの）、その席が牌を1枚切るたび（1巡ごと）に動かして
  （`PushOrders.walk`）、その席の判断の場面に渡す（押し引きのお題が、押しの度合いと相手ごとの引く度合いに使う）。
- 1局勝負（`TableSpec.one_kyoku`。学習の対局）：局を配牌から打ち、その局が終わったら卓を終える。対局が続くなら、
  次の局の始まり（点数・親・場風・本場・供託）を `Result.next_start` に残す（学習は、それを次の卓の始まりにする）。
- 同じ配牌を何卓にも配る（`TableSpec.deal`。押し引きの学習）：同じ本体の山の種と同じ始まりで卓を作ると、配牌も山も
  同じになる。そのうえで、卓ごとに、学ぶ側の席の配牌はそのままに、ほかの3席の手牌と山を配り直して（solo.py の
  `reshuffle`）から打つ。卓は別々なので、同時に打てる。
- 前の巡までの押し引き：卓は、席ごとに、その席が判断の場面で出した押し引きの度合いを、巡（その席が牌を1枚切る
  まで）ごとに覚え（1つの巡に何度も判断したら、最後のもの。判断せずに切った巡は、前の巡のまま）、その席の判断の
  場面に渡す（`nets.history_row`。押し引きの網が受け取る）。
- 局の始まりから何度も打つ（`TableSpec.repeats`。学習の対局）：局の始まりを写しておき、局が終わるたびに、その写しに
  戻して、学ぶ側の席（`learner`）の配牌と点数状況はそのままに、ほかの3席の手牌と山を配り直して（solo.py の
  `reshuffle`）、同じ局をもう一度打つ。最後の回の続きで、対局を進める。どの回も、局ごとの `Segment` を返す。
- 最新の重み（`LATEST`）の席の判断の場面は、`keep` のとき局ごとの `Segment` にまとめて返す（学習のデータ）。その局の
  和了と流局の記録も、一緒に返す（打牌選択の採点に使う）。
- `recorder` を渡すと、対局の記録（record.py）を残す。判断の場面ごとに、選んだ候補と、相手ごとの押す度合いを
  付ける。
- 卓の結果（`Result`）に、学ぶ側の席の局ごとの結果（`KyokuEnd`。本体の記録のまま）を残す。集計はしない（記録を
  読む側がする）。
"""

from __future__ import annotations

import os
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from riichienv import ActionType, GameRule, HandEvaluator, RiichiEnv
from riichienv import _riichienv as core

from . import agent as ag
from . import reward, solo
from .analysis import GAME_MODES, AnalysisModel, Situation
from .inputs import Scene, scene_of
from .nets import OPPONENTS, history_row
from .payoff import TENHOU_NAME, game_length, payoff, payoff_from_values, payoff_name
from .record import RecordWriter
from .round_table import outcome_table, outlook

LATEST = "latest"  # 最新の重みで打つ席（判断は、学習のデータになる）
MACHINE = "machine"  # 全ツッパの機械の席（本体の `zentsuppa_action`）
SeatKind = str | int  # LATEST・MACHINE・残した世代の番号


class Timing:
    """対局を進める時間の内訳（秒）と、網に通した回数・場面の数。速さの見極めに使う。"""

    PARTS = ("inputs", "tables", "nets", "env", "kyoku")

    def __init__(self):
        self.sec = dict.fromkeys(self.PARTS, 0.0)
        self.calls = 0  # 網に通した回数
        self.scenes = 0  # 網に通した場面の数

    def add(self, part: str, t0: float) -> float:
        now = time.perf_counter()
        self.sec[part] += now - t0
        return now

    def row(self) -> dict:
        out = {f"t_{k}": round(v, 2) for k, v in self.sec.items()}
        out["net_calls"] = self.calls
        out["net_batch"] = round(self.scenes / max(self.calls, 1), 1)
        return out


@dataclass
class TableSpec:
    """1つの卓：卓の番号、対局の長さ（`4p-east` か `4p-half`）、学ぶ側の席、局ごとの4席の打ち手。"""

    seed: int  # 卓の番号（記録と集計のための番号。山は、この番号からは決まらない）
    game_mode: str
    learner: int
    seats: Callable[[int], tuple[SeatKind, ...]]  # 局の通し番号 → 4席の打ち手
    start: dict | None = None  # 始まりの点数状況（本体の reset の引数。None なら対局の最初から）
    repeats: int = 1  # 局ごとに、同じ局の始まりから打つ回数（学ぶ側の席の配牌と点数状況はそのまま）
    one_kyoku: bool = False  # 1局勝負：始まりの局が終わったら、その卓を終える（成績・着順は付けない）
    task_redraw: float = 0.1  # 1局勝負で、局の途中にリーチ棒が出たとき、席ごとにお題を作り直す確率
    # 同じ配牌を打つ卓の、本体の山の種（None なら、卓ごとにその場で引く）。渡すと、配ったあと、学ぶ側の席のほかの
    # 3席の手牌と山を配り直してから打つ（押し引きの学習）
    deal: int | None = None


@dataclass
class Step:
    """最新の重みの席の、判断の場面1つ（学習のデータ）。"""

    scene: Scene
    groups: np.ndarray
    view: np.ndarray  # 加工した局情報（`agent.Task.view`）
    choice: ag.Choice


class KyokuEnd(NamedTuple):
    """1つの席から見た、局1つの結果（本体の記録のまま。集計は、記録を読む側がする）。"""

    seat: int
    oya: int  # その局の親の席
    honba_paid: int  # その局の和了で払われる本場の点数（本場 × ルールの本場の点数）
    riichi: bool  # この席がリーチしたか
    called: bool  # この席が1回でも鳴いた（チー・ポン・大明槓）か
    tenpai: bool  # 牌山が尽きた流局で、この席がテンパイしていたか
    events: list  # その局の和了と流局の記録（本体の mjai の記録のまま）


@dataclass
class Segment:
    """最新の重みの席の、局1つぶんの判断の場面と、局の成績。"""

    steps: list[Step]
    reward: float  # 局の成績（局の終わりの値 − 局の始まりの見込み）
    seat: int
    seed: int
    events: list = field(default_factory=list)  # その局の、和了と流局の記録（本体の mjai の記録のまま）
    oya: int = 0  # その局の親の席
    tenpai: bool = False  # 牌山が尽きた流局で、この席がテンパイしていたか
    start_rank: int = 0  # 局の始まりの、この席の着順（1〜4）
    reached: frozenset = frozenset()  # その局でリーチした席
    called: frozenset = frozenset()  # その局で1回でも鳴いた（チー・ポン・大明槓）席
    honba_paid: int = 0  # その局の和了で払われる本場の点数（本場 × ルールの本場の点数）
    deal: int | None = None  # 同じ配牌を打った卓の、本体の山の種（`TableSpec.deal`）

    def end(self) -> KyokuEnd:
        """この席から見た、この局の結果。"""
        s = self.seat
        return KyokuEnd(s, self.oya, self.honba_paid, s in self.reached, s in self.called, self.tenpai, self.events)


@dataclass
class Result:
    """卓1つの結果。"""

    seed: int
    game_mode: str
    learner: int
    payoff: list[float]
    ranks: list[int]
    scores: list[int]
    kyoku_log: list[KyokuEnd] = field(default_factory=list)  # 学ぶ側の席の、局ごとの結果
    next_start: dict | None = None  # 1局勝負で対局が続くとき、次の局の始まり（本体の reset の引数）
    high_start: bool = False  # 始まりの点数状況を指定した卓か
    # 局の始まりごとの点数状況（analysis.py の `Situation.to_row`。局の分析モデルの学習に使う）
    starts: list[list[int]] = field(default_factory=list)


def tenpai_after(obs: dict, actions: dict, me: int) -> bool | None:
    """この手番の行動の後に、`me` の席がテンパイしているか（待ちがあるか）。この手番に観測のない席は None。"""
    o = obs.get(me)
    if o is None:
        return None
    hand = list(o.hand)
    act = actions.get(me)
    if len(hand) % 3 == 2 and act is not None and act.action_type == ActionType.DISCARD and act.tile in hand:
        hand.remove(act.tile)  # 最後の牌を自分が切る手番：切った後の形で見る
    elif len(hand) % 3 == 2:
        return False
    return len(HandEvaluator(hand, list(o.melds[me])).get_waits()) > 0


class _Table:
    def __init__(
        self,
        spec: TableSpec,
        rule: str,
        recorder: RecordWriter | None,
        seed_rng: int,
        orders: reward.PushOrders | None = None,
    ):
        self.spec = spec
        self.orders = orders or reward.PushOrders()  # 押し引きのお題の乱数の引き方と動かし方
        self.rule = rule
        # 山の種は、対局ごとに、その場で引いた乱数にする（学習・牌譜・評価のどの対局も、回すたびに違う山。
        # 利用者の指示「完全ランダムにしろ」）。卓の番号は本体に渡さない：本体は「seed ＋ 局の通し番号」で山を
        # 作るので、番号が続く卓は、同じ山を1局ずつずれて共有してしまう。
        # 記録には、再生に使う本体の seed と、卓の番号の両方を残す
        env_seed = secrets.randbits(62) if spec.deal is None else spec.deal
        self.env = RiichiEnv(game_mode=spec.game_mode, seed=env_seed, rule=rule)
        self.obs = self.env.reset(**(spec.start or {}))
        self.rec = recorder.open_game(env_seed, spec.game_mode, rule) if recorder else None
        if self.rec:
            self.rec.rec["table"] = spec.seed
        if self.rec and spec.start:
            self.rec.rec["start"] = spec.start
        self.rng = np.random.default_rng([seed_rng, env_seed, spec.seed])  # 同じ配牌の卓でも、卓ごとに違う乱数
        if spec.deal is not None:
            self.redeal(list(self.obs.keys()))
        self.length = game_length(spec.game_mode)
        self.kyoku_no = -1
        self.pending: dict[int, tuple[int, int]] = {}  # 席 → (2歩目に切る牌, 選んだ歩の番号)
        self.tick = 0  # 進めた歩の数
        self.log_pos = 0
        self.result = Result(spec.seed, spec.game_mode, spec.learner, [], [], [], high_start=spec.start is not None)
        if recorder and (spec.repeats > 1 or spec.deal is not None):
            raise ValueError("同じ局を何度も打つ卓と、配り直した卓は、記録を残せない")

    def key(self):
        e = self.env
        return (e.kyoku_idx, e.round_wind, e.oya, e.honba)

    def start_kyoku(self, analysis, device):
        e = self.env
        self.kyoku_no += 1
        self.kinds = self.spec.seats(self.kyoku_no)
        if self.rec:
            self.rec.kyoku(self.kinds)
        self._key = self.key()
        self.honba_paid = e.honba * GameRule.preset(self.rule).honba_points  # この局の和了で払われる本場の点数
        self.result.starts.append(Situation.from_env(e, self.spec.game_mode).to_row())
        _, self.start_value = outlook(
            analysis, list(e.scores()), e.oya, e.round_wind, e.honba, e.riichi_sticks, self.length, self.rule, device
        )
        self.table_key = None
        self.groups: dict[int, np.ndarray] = {}
        self.real: dict[int, ag.Task] = {}  # 実際の点数状況の表から作った加工した局情報（評価の対局）
        self.tasks: dict[int, ag.Task] = {}  # 1局勝負のお題（局の始まりの表から作り、持ち続ける）
        self.left = self.spec.repeats - 1  # この局の始まりから、あと何回打つか
        if self.left:
            self.snapshot = (e.clone(), list(self.obs.keys()), self.log_pos)
        scores = list(e.scores())
        # 局の始まりの着順（点数が同じなら、席の番号の小さいほうを上にする）
        above = lambda s, o: scores[o] > scores[s] or (scores[o] == scores[s] and o < s)  # noqa: E731
        self.start_ranks = [1 + sum(above(s, o) for o in range(4)) for s in range(4)]
        self.oya = e.oya
        self.end_tenpai: dict[int, bool] = {}  # 牌山が尽きた後の手番で控えた、席ごとのテンパイ
        self.steps: dict[int, list[Step]] = {s: [] for s in range(4) if self.kinds[s] == LATEST}
        self.push_draw = self.orders.draws(self.rng)  # 席ごとの、押し引きのお題の乱数
        self.push_sets = [0] * 4  # 席ごとの、お題の乱数を動かした回数（その席が切った牌の数に合わせる）
        self.forget_turns()

    def redeal(self, seats: list[int]) -> None:
        """学ぶ側の席のほかの3席の手牌と山を配り直し、`seats` の席の観測を作り直す。"""
        e, me = self.env, self.spec.learner
        solo.reshuffle(e, me, int(self.rng.integers(2**62)))
        if e.oya != me:  # 親の手は14枚：配り直した手のうち1枚を、最初のツモの牌にする
            e.drawn_tile = e.hands[e.oya][-1]
        self.obs = e.get_observations(seats)

    def again(self) -> None:
        """局の始まりの写しに戻し、学ぶ側の席のほかの3席の手牌と山を配り直す（同じ局をもう一度打つ）。"""
        env, seats, log_pos = self.snapshot
        self.env = env.clone()
        self.redeal(seats)
        self.log_pos = log_pos
        self.pending = {}
        self.end_tenpai = {}
        self.steps = {s: [] for s in self.steps}
        self.push_draw = self.orders.draws(self.rng)
        self.push_sets = [0] * 4
        self.forget_turns()
        self.table_key, self.groups, self.real, self.tasks = None, {}, {}, {}
        self.left -= 1

    def forget_turns(self) -> None:
        """席ごとの、前の巡までの押し引きを空にする（局の始まり）。"""
        self.turns: list[list[np.ndarray]] = [[] for _ in range(4)]  # 席ごとの、巡ごとの押し引き
        self.last_orders: list[np.ndarray | None] = [None] * 4  # 席ごとの、最後の判断で出した押し引き

    def history_for(self, seat: int) -> np.ndarray:
        """席 `seat` が配牌から前の巡までに出した押し引き（`nets.history_row`）。その席が前に聞かれたときより牌を多く
        切っていれば、切った巡の押し引き（その巡の最後の判断のもの）を足す。"""
        cut = len(self.env.discards[seat])
        turns = self.turns[seat]
        while len(turns) < cut and self.last_orders[seat] is not None:
            turns.append(self.last_orders[seat])
        return history_row(turns)

    def push_for(self, seat: int) -> np.ndarray:
        """席 `seat` の、いまの押し引きのお題の乱数。その席が前に聞かれたときより牌を多く切っていれば、切った枚数だけ
        1セットずつ動かす。"""
        cut = len(self.env.discards[seat])
        while self.push_sets[seat] < cut:
            self.push_draw[seat] = self.orders.walk(self.push_draw[seat], self.rng)
            self.push_sets[seat] += 1
        return self.push_draw[seat]

    def groups_table(self, analysis, device) -> dict:
        """いまの点数と供託の、結果ごとの表（変わったときだけ作り直す）。"""
        e = self.env
        key = (tuple(e.scores()), e.riichi_sticks)
        if key != self.table_key:
            if self.table_key is not None:  # 局の途中でリーチ棒が出た：1局勝負のお題を、席ごとに作り直すか決める
                for s in list(self.tasks):
                    if self.rng.random() < self.spec.task_redraw:
                        del self.tasks[s]  # 次に聞かれたときに、新しい表から作る
            self.table_key = key
            self.table = outcome_table(
                analysis,
                list(e.scores()),
                e.oya,
                e.round_wind,
                e.honba,
                e.riichi_sticks,
                self.length,
                self.rule,
                device,
            )
            self.groups, self.real = {}, {}
        return self.table

    def groups_for(self, seat: int, analysis, device) -> np.ndarray:
        self.groups_table(analysis, device)
        if seat not in self.groups:
            self.groups[seat] = ag.outcome_tokens(self.table, seat)
        return self.groups[seat]

    def task_for(self, seat: int) -> ag.Task:
        """席 `seat` の加工した局情報（`groups_for` の後に呼ぶ）。1局勝負なら、持ち続けているお題。評価の対局なら、
        いまの表から作ったもの。"""
        held = self.tasks if self.spec.one_kyoku else self.real
        if seat not in held:
            _, wind, oya, _ = self._key  # この局の場風と親（局が終わった後に呼ばれても、この局のもの）
            plan = core.ai_round_schedule(GAME_MODES[self.length], wind, oya, GameRule.preset(self.rule))
            pay = rank_payoff(self.rule, self.spec.game_mode)
            held[seat] = ag.table_task(self.table, seat, oya, self.rule, pay[0] - pay[-1], plan["remaining"])
        return held[seat]

    def end_kyoku(self, analysis, device, keep: bool) -> list[Segment]:
        e = self.env
        if e.done():
            end_value = np.array(payoff(e, self.rule, self.spec.game_mode))
        else:
            _, end_value = outlook(
                analysis,
                list(e.scores()),
                e.oya,
                e.round_wind,
                e.honba,
                e.riichi_sticks,
                self.length,
                self.rule,
                device,
            )
        gain = end_value - self.start_value
        log = e.mjai_log
        events = log[self.log_pos :]
        self.log_pos = len(log)
        ends = [ev for ev in events if ev["type"] in ("hora", "ryukyoku")]
        me = self.spec.learner
        r = self.result
        reached = frozenset(ev["actor"] for ev in events if ev["type"] == "reach_accepted")
        callers = frozenset(ev["actor"] for ev in events if ev["type"] in ("chi", "pon", "daiminkan"))
        r.kyoku_log.append(
            KyokuEnd(me, self.oya, self.honba_paid, me in reached, me in callers, drawn_tenpai(ends, me, self), ends)
        )
        out = []
        if keep:
            for s, steps in self.steps.items():
                if steps:
                    out.append(
                        Segment(
                            steps,
                            float(gain[s]),
                            s,
                            self.spec.seed,
                            ends,
                            self.oya,
                            drawn_tenpai(ends, s, self),
                            self.start_ranks[s],
                            reached,
                            called=callers,
                            honba_paid=self.honba_paid,
                            deal=self.spec.deal,
                        )
                    )
        return out


def rank_payoff(rule: str, game_mode: str) -> np.ndarray:
    """着順ごとの成績（1〜4着）。成績の式が着順だけで決まるルール（天鳳）だけを扱う。"""
    if payoff_name(rule) != TENHOU_NAME:
        raise ValueError(f"成績の式が着順だけで決まるルールだけを扱う（{rule}）")
    return np.asarray(payoff_from_values([1, 2, 3, 4], (), rule, game_mode), np.float64)


def drawn_tenpai(ends: list, me: int, table) -> bool:
    """牌山が尽きた流局で、`me` の席がテンパイしていたか。ノーテン罰符の受け渡しがあれば、それで決まる。全員テンパイ・
    全員ノーテンのときは受け渡しがなく、牌山が尽きた後の手番で控えたテンパイで見る。"""
    for ev in ends:
        if ev["type"] == "ryukyoku" and ev.get("reason") == "exhaustive_draw":
            if any(ev["deltas"]):
                return ev["deltas"][me] > 0
            return bool(table.end_tenpai.get(me))
    return False


def _close(t: _Table, rule: str) -> Result:
    """卓を終える（対局が終わったか、1局勝負の局が終わった）。対局が終わっていれば、成績・着順・点数を付ける。"""
    r = t.result
    e = t.env
    if t.spec.one_kyoku and not e.done():
        r.next_start = {
            "oya": int(e.oya),
            "round_wind": int(e.round_wind),
            "scores": [int(v) for v in e.scores()],
            "honba": int(e.honba),
            "kyotaku": int(e.riichi_sticks),
        }
    if t.env.done():
        r.payoff = payoff(t.env, rule, t.spec.game_mode)
        r.ranks = [int(x) for x in t.env.ranks()]
        r.scores = list(t.env.scores())
        if t.rec:
            t.rec.finish(t.env, rule)
    return r


@dataclass
class _Lane:
    """卓の組1つ。GPU が片方の組の判断を計算している間に、CPU がもう片方の組を進めて入力を組み立てる。"""

    tables: list[_Table] = field(default_factory=list)
    actions: dict[int, dict[int, object]] = field(default_factory=dict)  # id(卓) → 席 → 行動
    asks: dict[SeatKind, list] = field(default_factory=dict)
    future: object = None  # GPU の計算（網に通す）の結果


def _fixed_action(t: _Table, pid: int, o):
    """モデルに通さずに決まる行動（2歩目の打牌・選択肢が1つ・機械）。モデルに通すときは None。"""
    legal = o.legal_actions()
    # 鳴き・リーチの直後の打牌だけ、選んだ牌を切る（鳴きが成立しなかったときは、普通に判断する）
    if pid in t.pending and t.pending[pid][1] == t.tick - 1 and any(a.action_type == ActionType.DISCARD for a in legal):
        tile = t.pending.pop(pid)[0]
        return next(
            (a for a in legal if a.action_type == ActionType.DISCARD and a.tile == tile),
            next(a for a in legal if a.action_type == ActionType.DISCARD),
        )
    t.pending.pop(pid, None)
    if len(legal) == 1:
        return legal[0]
    if t.kinds[pid] == MACHINE:
        return t.env.zentsuppa_action(o)
    return None


def play(  # noqa: PLR0915  1つの歩の流れ（集める・選ぶ・進める）を1か所で読めるようにする
    specs: list[TableSpec],
    brains: dict[SeatKind, ag.Brain],
    evals,
    analysis: AnalysisModel,
    rule: str,
    device,
    n_envs: int,
    greedy: bool = False,
    keep: bool = True,
    recorder: RecordWriter | None = None,
    seed_rng: int = 0,
    on_segment: Callable[[Segment], None] | None = None,
    draw_max_shanten: int | None = None,
    timing: Timing | None = None,
    threads: int | None = None,
    explore: ag.Explore = ag.NO_EXPLORE,
    orders: reward.PushOrders | None = None,
    seat_orders: dict[SeatKind, Callable] | None = None,
) -> list[Result]:
    """卓 `specs` を最後まで打つ。結果を返す（最新の重みの席の局ごとのデータは `on_segment` に渡す）。

    卓を2つの組に分け、GPU が片方の組の判断を計算している間に、CPU がもう片方の組を進めて、次の判断の入力を
    組み立てる。入力の組み立ては、`threads` 本（既定は CPU の数）で並列に行う。`explore` は、打牌をわざと選ぶ決まり
    （agent.py の `choose`）。`orders` は、押し引きと許容度のお題の作り手（学習させる側が渡す。agent.py の `choose`）。
    `seat_orders` は、打ち手の種類ごとに、お題の作り手を `orders` から替えるもの（押し引きの学習で、最新の重みの席だけ
    押し引きの網にお題を出させる。push_learn.py の `NetOrders`。お題の乱数の引き方と動かし方は `orders` のまま）。
    （本体は、組み立ての間 Python の縛りを外す。）
    """
    tm = timing or Timing()
    clock = time.perf_counter
    todo = list(specs)
    results: list[Result] = []
    lanes = [_Lane(), _Lane()]
    cpu = ThreadPoolExecutor(max_workers=threads or os.cpu_count() or 1)
    gpu = ThreadPoolExecutor(max_workers=1)

    def nets(asks):
        out = {}
        for kind, items in asks.items():
            groups = [x[4] for x in items]
            views = [x[5].view() for x in items]
            dice = [ag.Dice.draw(x[0].rng) for x in items]
            scenes = [x[2] for x in items]
            draws = [x[0].push_for(x[1]) for x in items]
            history = [x[0].history_for(x[1]) for x in items]
            by = (seat_orders or {}).get(kind, orders)
            out[kind] = ag.choose(
                brains[kind], evals, scenes, groups, views, dice, device, greedy, by, explore, draws, history
            )
        return out

    def scene(job):
        """判断の場面と、候補の行動の辞書（入力の組み立て。並列に呼ばれる）。"""
        t, pid, o = job
        sc, info = scene_of(t.env, o, draw_max_shanten)
        ag.prepare(t.env, pid, o, sc, info)
        return sc, info

    def gather(lane: _Lane) -> None:
        """組の卓の、判断の場面を集め、入力を組み立てて、網の計算を GPU に頼む。"""
        lane.actions, lane.asks = {}, {}
        jobs = []
        for t in lane.tables:
            acts = lane.actions.setdefault(id(t), {})
            for pid in sorted(t.obs):
                o = t.obs[pid]
                if not o.legal_actions():
                    continue
                act = _fixed_action(t, pid, o)
                if act is not None:
                    acts[pid] = act
                else:
                    jobs.append((t, pid, o))
        t0 = clock()
        scenes = list(cpu.map(scene, jobs))
        t0 = tm.add("inputs", t0)
        for (t, pid, _), (sc, info) in zip(jobs, scenes):
            g = t.groups_for(pid, analysis, device)
            lane.asks.setdefault(t.kinds[pid], []).append((t, pid, sc, info, g, t.task_for(pid)))
        tm.add("tables", t0)
        lane.future = gpu.submit(nets, lane.asks) if lane.asks else None

    def finish(lane: _Lane) -> None:
        """組の、網の結果を受け取り、行動を決めて、卓を1歩進める。"""
        t0 = clock()
        choices = lane.future.result() if lane.future is not None else {}
        tm.add("nets", t0)
        for kind, items in lane.asks.items():
            tm.calls += 1
            tm.scenes += len(items)
            for (t, pid, sc, info, g, task), c in zip(items, choices[kind]):
                first, second = info["first"][c.action], info["second"][c.action]
                legal = {
                    (int(a.action_type), a.tile, tuple(sorted(a.consume_tiles))): a for a in t.obs[pid].legal_actions()
                }
                lane.actions[id(t)][pid] = legal[
                    (int(first.action_type), first.tile, tuple(sorted(first.consume_tiles)))
                ]
                if second is not None:
                    t.pending[pid] = (second, t.tick)
                t.last_orders[pid] = c.orders()[: 1 + OPPONENTS]
                if kind == LATEST and keep:
                    t.steps[pid].append(Step(sc, g, task.view(), c))
                if t.rec:
                    rounded = lambda v: [round(float(u), 3) for u in v]  # noqa: E731
                    extra = {"cand": c.action, "push": round(float(c.push), 3), "pull": rounded(c.pull)}
                    t.rec.extra(pid, extra)
        nxt = []
        for t in lane.tables:
            acts = lane.actions[id(t)]
            if t.rec:
                t.rec.step(acts, t.env.rule.aka_dora)
            if any(o.wall_remaining == 0 for o in t.obs.values()):
                # 牌山が尽きた後の手番：この後の流局で、全員テンパイ・全員ノーテンも見分けられるよう、テンパイを控える
                for s in t.obs:
                    t.end_tenpai[s] = bool(tenpai_after(t.obs, acts, s))
            t0 = clock()
            t.obs = t.env.step(acts)
            tm.add("env", t0)
            t.tick += 1
            if t.env.done() or t.key() != t._key:
                t0 = clock()
                for seg in t.end_kyoku(analysis, device, keep):
                    if on_segment:
                        on_segment(seg)
                if t.left:
                    t.again()
                    tm.add("kyoku", t0)
                    nxt.append(t)
                    continue
                if t.env.done() or t.spec.one_kyoku:
                    results.append(_close(t, rule))
                    tm.add("kyoku", t0)
                    continue
                t.start_kyoku(analysis, device)
                tm.add("kyoku", t0)
            nxt.append(t)
        lane.tables = nxt
        lane.future, lane.asks, lane.actions = None, {}, {}

    def refill(lane: _Lane) -> None:
        per_lane = max(1, (min(n_envs, len(specs)) + 1) // 2)
        while todo and len(lane.tables) < per_lane:
            t = _Table(todo.pop(0), rule, recorder, seed_rng, orders)
            t0 = clock()
            t.start_kyoku(analysis, device)
            tm.add("kyoku", t0)
            lane.tables.append(t)

    for b in brains.values():
        b.eval()
    started = [False, False]
    try:
        while todo or any(lane.tables for lane in lanes):
            for k, lane in enumerate(lanes):
                if started[k]:
                    finish(lane)
                refill(lane)
                started[k] = bool(lane.tables)
                if lane.tables:
                    gather(lane)
    finally:
        cpu.shutdown(wait=True)
        gpu.shutdown(wait=True)
    return results


def seated(learner: int, others: tuple[SeatKind, SeatKind, SeatKind]) -> Callable[[int], tuple[SeatKind, ...]]:
    """学ぶ側の席 `learner` に最新の重み、ほかの3席に、席の番号の順に `others` を座らせる（どの局も同じ）。"""
    rest = iter(others)
    kinds = tuple(LATEST if s == learner else next(rest) for s in range(4))
    return lambda _k: kinds


def against_machines(learner: int) -> Callable[[int], tuple[SeatKind, ...]]:
    """学ぶ側の席 `learner` に最新の重み、ほかの3席に全ツッパの機械を座らせる（どの局も同じ）。"""
    return seated(learner, (MACHINE, MACHINE, MACHINE))


def eval_tables(seed: int, games: int, game_mode: str, against: SeatKind = MACHINE) -> list[TableSpec]:
    """評価の卓：学ぶ側1人（席を回す）と、相手 `against`（全ツッパの機械か、残した世代の番号）3人。"""
    return [TableSpec(seed + i, game_mode, i % 4, seated(i % 4, (against,) * 3)) for i in range(games)]
