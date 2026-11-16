"""本番のモデルの打ち手で、対局をいくつも同時に進める（学習のデータ集め・評価・牌譜を作る対局で共通）。

`play(tables, brains, analysis, ...)` は、卓（`TableSpec`）の並びを、同時に `n_envs` 卓ずつ最後まで打つ。
判断の場面は、卓をまたいで世代ごとにまとめ、1回で網に通す。

- アガれる場面も、アガるか見送るかを、行動を選ぶモデルが決める（候補に「ツモでアガる」「ロンでアガる」が
  入る）。選べる行動が1つしかない場面は、モデルに通さない。
- 全ツッパの機械の席（`MACHINE`）は、本体の `zentsuppa_action` で打つ。
- 局の始まりに、局の分析モデルで、4人の成績の見込みを出す（`outlook`）。局の終わりの値（次の局の始まりの見込み。
  対局が終わったときは、成績の式の確定の値）との差が、局の成績（`round_gain`）。
- 結果ごとの表（`agent.outcome_tokens`）は、点数と供託が変わったとき（局の始まりとリーチの成立）だけ作り直す。
- 最新の重み（`LATEST`）の席の判断の場面は、`keep` のとき局ごとの `Segment` にまとめて返す（学習のデータ）。
- `recorder` を渡すと、対局の記録（record.py）を残す。判断の場面ごとに、押し引きの決定と選んだ確率を
  `extra` に付ける。
"""

from __future__ import annotations

import os
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from riichienv import ActionType, RiichiEnv

from . import agent as ag
from . import nets
from .analysis import AnalysisModel
from .inputs import Scene, scene_of
from .payoff import game_length, payoff
from .record import RecordWriter
from .round_table import outcome_table, outlook
from .seating import LATEST, MACHINE, SeatKind

WINS = (ActionType.TSUMO, ActionType.RON)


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


@dataclass
class Step:
    """最新の重みの席の、判断の場面1つ（学習のデータ）。"""

    scene: Scene
    groups: np.ndarray
    choice: ag.Choice


@dataclass
class Segment:
    """最新の重みの席の、局1つぶんの判断の場面と、局の成績。"""

    steps: list[Step]
    reward: float
    seat: int
    seed: int


@dataclass
class Result:
    """卓1つの結果。"""

    seed: int
    game_mode: str
    learner: int
    payoff: list[float]
    ranks: list[int]
    scores: list[int]
    kyokus: int
    win: int = 0  # learner がアガった局の数
    deal_in: int = 0  # learner が放銃した局の数
    riichi: int = 0  # learner がリーチした局の数
    calls: int = 0  # learner が鳴いた回数
    called: int = 0  # learner が1回でも鳴いた局の数（副露率の分子）
    draws: int = 0  # 流局（途中流局を含む）の局の数
    high_start: bool = False  # 始まりの点数状況を指定した卓か
    # learner が、放銃の許容0（絶対に打たない）を選んだ相手について（`tol0_counts`）：[その相手の数（牌を切った
    # 場面で）, そのうち、その相手に安全な牌が候補にあるのに、その相手に安全でない牌を切った数]
    tol0: list[int] = field(default_factory=lambda: [0, 0])
    # learner の押し引きの決定の合計：[判断の場面の数, 放銃の許容の段の合計（相手3人の平均）, 高打点の下限の段の合計]
    decided: list[float] = field(default_factory=lambda: [0, 0.0, 0.0])
    # 過去の世代が座った局だけの、局の成績（順位の価値の動き）の合計：[最新の重みの席の数, その成績の合計,
    # 過去の世代の席の数, その成績の合計]。席ごとの平均の差が、最新の重みと前の世代の成績差になる
    vs_gen: list[float] = field(default_factory=lambda: [0, 0.0, 0, 0.0])


DANGER = nets._at("cand", "danger")  # 候補の、切る牌の相手3人ごとの危険（3 × 5。すべて0なら、その相手に安全）


def tol0_counts(scene, c: ag.Choice) -> list[int]:
    """放銃の許容0（絶対に打たない）を選んだ相手の数と、そのうち、その相手に安全な牌が候補にあるのに、その相手に
    安全でない牌を切った数（`Result.tol0` の並び）。切る牌のない場面は数えない。"""
    cand = scene.cand.astype(np.float32)
    discards = cand[:, nets.CAND_DISCARD : nets.CAND_DISCARD + 34].sum(1) > 0.5
    out = [0, 0]
    if not discards[c.action]:
        return out
    danger = cand[:, DANGER : DANGER + 15].reshape(-1, 3, 5).sum(-1) > 0  # (C, 3) その相手に安全でない
    for o in range(3):
        if int(c.tol[o]) == 0:
            out[0] += 1
            safe_o = discards & ~danger[:, o]
            out[1] += int(safe_o.any() and danger[c.action, o])
    return out


class _Table:
    def __init__(self, spec: TableSpec, rule: str, recorder: RecordWriter | None, seed_rng: int):
        self.spec = spec
        self.rule = rule
        # 山の種は、対局ごとに、その場で引いた乱数にする（学習・牌譜・評価のどの対局も、回すたびに違う山。
        # 利用者の指示「完全ランダムにしろ」）。卓の番号は本体に渡さない：本体は「seed ＋ 局の通し番号」で山を
        # 作るので、番号が続く卓は、同じ山を1局ずつずれて共有してしまう。
        # 記録には、再生に使う本体の seed と、卓の番号の両方を残す
        env_seed = secrets.randbits(62)
        self.env = RiichiEnv(game_mode=spec.game_mode, seed=env_seed, rule=rule)
        self.obs = self.env.reset(**(spec.start or {}))
        self.rec = recorder.open_game(env_seed, spec.game_mode, rule) if recorder else None
        if self.rec:
            self.rec.rec["table"] = spec.seed
        if self.rec and spec.start:
            self.rec.rec["start"] = spec.start
        self.rng = np.random.default_rng([seed_rng, env_seed])
        self.length = game_length(spec.game_mode)
        self.kyoku_no = -1
        self.pending: dict[int, tuple[int, int]] = {}  # 席 → (2歩目に切る牌, 選んだ歩の番号)
        self.tick = 0  # 進めた歩の数
        self.log_pos = 0
        self.result = Result(spec.seed, spec.game_mode, spec.learner, [], [], [], 0, high_start=spec.start is not None)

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
        _, self.start_value = outlook(
            analysis, list(e.scores()), e.oya, e.round_wind, e.honba, e.riichi_sticks, self.length, self.rule, device
        )
        self.table_key = None
        self.groups: dict[int, np.ndarray] = {}
        self.noise = {s: ag.KyokuNoise.draw(self.rng) for s in range(4)}
        self.steps: dict[int, list[Step]] = {s: [] for s in range(4) if self.kinds[s] == LATEST}

    def groups_for(self, seat: int, analysis, device) -> np.ndarray:
        e = self.env
        key = (tuple(e.scores()), e.riichi_sticks)
        if key != self.table_key:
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
            self.groups = {}
        if seat not in self.groups:
            self.groups[seat] = ag.outcome_tokens(self.table, seat)
        return self.groups[seat]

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
        me = self.spec.learner
        r = self.result
        r.kyokus += 1
        calls_before = r.calls
        for ev in events:
            if ev["type"] == "hora":
                r.win += int(ev["actor"] == me)
                r.deal_in += int(ev["actor"] != me and ev["target"] == me)
            elif ev["type"] == "reach_accepted":
                r.riichi += int(ev["actor"] == me)
            elif ev["type"] in ("chi", "pon", "daiminkan"):
                r.calls += int(ev["actor"] == me)
            elif ev["type"] == "ryukyoku":
                r.draws += 1
        r.called += int(r.calls > calls_before)
        if any(isinstance(k, int) for k in self.kinds):
            for s, k in enumerate(self.kinds):
                if k == LATEST:
                    r.vs_gen[0] += 1
                    r.vs_gen[1] += float(gain[s])
                elif isinstance(k, int):
                    r.vs_gen[2] += 1
                    r.vs_gen[3] += float(gain[s])
        out = []
        if keep:
            for s, steps in self.steps.items():
                if steps:
                    out.append(Segment(steps, float(gain[s]), s, self.spec.seed))
        return out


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
) -> list[Result]:
    """卓 `specs` を最後まで打つ。結果を返す（最新の重みの席の局ごとのデータは `on_segment` に渡す）。

    卓を2つの組に分け、GPU が片方の組の判断を計算している間に、CPU がもう片方の組を進めて、次の判断の入力を
    組み立てる。入力の組み立ては、`threads` 本（既定は CPU の数）で並列に行う。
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
            groups = [g for _, _, _, _, g in items]
            noises = [t.noise[pid] for t, pid, _, _, _ in items]
            out[kind] = ag.choose(brains[kind], [x[2] for x in items], groups, noises, device, greedy)
        return out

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
        scenes = list(cpu.map(lambda j: scene_of(j[0].env, j[2], draw_max_shanten), jobs))
        t0 = tm.add("inputs", t0)
        for (t, pid, _), (scene, info) in zip(jobs, scenes):
            g = t.groups_for(pid, analysis, device)
            lane.asks.setdefault(t.kinds[pid], []).append((t, pid, scene, info, g))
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
            for (t, pid, scene, info, g), c in zip(items, choices[kind]):
                first, second = info["first"][c.action], info["second"][c.action]
                legal = {
                    (int(a.action_type), a.tile, tuple(sorted(a.consume_tiles))): a for a in t.obs[pid].legal_actions()
                }
                lane.actions[id(t)][pid] = legal[
                    (int(first.action_type), first.tile, tuple(sorted(first.consume_tiles)))
                ]
                if second is not None:
                    t.pending[pid] = (second, t.tick)
                if pid == t.spec.learner:
                    for j, v in enumerate(tol0_counts(scene, c)):
                        t.result.tol0[j] += v
                    for j, v in enumerate((1, float(np.mean(c.tol)), float(c.floor))):
                        t.result.decided[j] += v
                if kind == LATEST and keep:
                    t.steps[pid].append(Step(scene, g, c))
                if t.rec:
                    t.rec.extra(
                        pid,
                        {
                            "cand": c.action,
                            "tol": [int(v) for v in c.tol],
                            "floor": c.floor,
                            "p": float(np.exp(c.logp_action)),
                        },
                    )
        nxt = []
        for t in lane.tables:
            acts = lane.actions[id(t)]
            if t.rec:
                t.rec.step(acts, t.env.rule.aka_dora)
            t0 = clock()
            t.obs = t.env.step(acts)
            tm.add("env", t0)
            t.tick += 1
            if t.env.done() or t.key() != t._key:
                t0 = clock()
                for seg in t.end_kyoku(analysis, device, keep):
                    if on_segment:
                        on_segment(seg)
                if t.env.done():
                    r = t.result
                    r.payoff = payoff(t.env, rule, t.spec.game_mode)
                    r.ranks = [int(x) for x in t.env.ranks()]
                    r.scores = list(t.env.scores())
                    if t.rec:
                        t.rec.finish(t.env, rule)
                    results.append(r)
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
            t = _Table(todo.pop(0), rule, recorder, seed_rng)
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


def eval_tables(seed: int, games: int, game_mode: str) -> list[TableSpec]:
    """評価と目標の判定の卓：学ぶ側1人（席を回す）と、全ツッパの機械3人。"""

    def seats_of(learner: int):
        kinds = tuple(LATEST if s == learner else MACHINE for s in range(4))
        return lambda _k: kinds

    return [TableSpec(seed + i, game_mode, i % 4, seats_of(i % 4)) for i in range(games)]
