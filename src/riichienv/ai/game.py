"""学ぶ側が1席で、残りの3席が全ツッパの機械の対局を、1つ進める。

PyTorch には依存しない。学ぶ側の判断が要るところで、対局は「お願い」（`PushReq`・`ChoiceReq`）を
出して止まり（Python のジェネレーター）、モデルの答えを受け取って続きを進める。多くの対局のお願いを
まとめてモデルに通すのは `runner.py` の役目である。

判断の流れ（設計メモ 10章）：

- 自分の手番（14枚）：アガれるなら必ずアガる → 押し度を出す → 第一ツモで九種九牌なら宣言（九種九牌）
  → 暗槓・加槓ができるなら宣言（カン。した場合は嶺上牌を引いて最初に戻る）→ リーチできるなら
  宣言（リーチ）→ 切る牌を決める。押し度は1つの手番で1回だけ出し、同じ値をすべての判断で使う。
  リーチを宣言した後の打牌も、同じ手番として同じ押し度を使う。
- 他家の捨て牌：ロンできるなら必ずロンする → チー・ポン・大明槓ができるなら押し度を出し、鳴きの
  モデルが「この形で鳴いて、この牌を切る」と見送りから1つ選ぶ。鳴いた後の打牌は、選んだ組み合わせの
  牌を自動で切る（判断ではないので記録しない）。
- 選択肢が1つしかないときは、どのモデルも呼ばず、記録にも入れない。押し度も、その手番に
  モデルを呼ぶ判断が1つもなければ出さない。

段階2（東風戦・半荘戦）：対局は終わりまで続くが、学習のデータは終わった局の単位（`Segment`）で渡す。
局の結果は、その局の始まりと次の局の始まりの、学ぶ側の最終的なポイントの予測の差（`OutcomeReq` で
予測のモデルに答えてもらう）。最後の局は、次の予測の代わりに、実際の最終的なポイントを使う。
相手の席に過去の自分を座らせるときは、その席に「影」の Game を置き、同じ判断の流れを使う
（お願いは `PastReq` に包んで、過去の重みで答える。判断は記録しない）。
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field

import numpy as np

from riichienv import ActionType, RiichiEnv

from .features import (
    DANGER,
    DISCARD_RIICHI_POSSIBLE,
    KyokuStart,
    Normalizer,
    ObsRec,
    outcome_features,
    remaining_kyokus,
)

CALLS = {ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN}
KANS = {ActionType.ANKAN, ActionType.KAKAN}


@dataclass
class PushReq:
    """押し度と価値の見積もりをください。`cand` は候補の種類（"discard" か "call"）。"""

    rec: ObsRec
    cand: str


@dataclass
class ChoiceReq:
    """判断をください。`kind` は discard / call / riichi / kyushu / kan。

    - discard：`rec.discard[sub]` から1つ選ぶ。call：`rec.call[sub]` から1つ選ぶ（見送りを含む）。
    - riichi：`rec.discard[sub]`（リーチできる切り方）を渡して、する（1）・しない（0）を選ぶ。
    - kyushu：`rec.discard`（今の14枚の切り方すべて）を渡して、する・しないを選ぶ。
    - kan：`rec.discard` すべてと `rec.kan[sub]` を渡して、0（カンしない）か、i+1（i 番目のカン）を選ぶ。
    """

    kind: str
    rec: ObsRec
    sub: np.ndarray | None
    push: float


@dataclass
class OutcomeReq:
    """局の始まりの、4人の最終的なポイントの予測をください。`features` は学ぶ側から見た入力。"""

    features: np.ndarray


@dataclass
class PastReq:
    """過去の自分（相手の席）のお願い。中身（`req`）を、過去の重みで答えてもらう。"""

    req: PushReq | ChoiceReq


@dataclass
class Decision:
    kind: str
    rec: ObsRec
    sub: np.ndarray | None
    choice: int
    logp: float


@dataclass
class Turn:
    """押し度を1回出す単位。同じ押し度で、複数の判断（九種九牌・カン・リーチ・打牌）が続く。"""

    rec: ObsRec
    cand: str
    push: float
    value: float
    decisions: list[Decision] = field(default_factory=list)
    adv: float = 0.0  # 有利さ（advantage）
    ret: float = 0.0  # 価値の目標


@dataclass
class GameResult:
    seed: int
    learner: int
    delta: float  # 学ぶ側の素点の増減÷1000
    win: bool
    deal_in: bool
    tenpai: bool  # 局の終わりにテンパイしていた（アガった場合も含む）
    riichi: bool  # 学ぶ側がリーチした
    calls: int  # 学ぶ側が鳴いた回数（チー・ポン・大明槓）
    # 押し度を使った打牌・鳴きの判断ごとの記録：(判断の種類, 押し度, 切った牌の危険度, 他家のリーチがあるか)
    samples: list[tuple[str, float, float, bool]] = field(default_factory=list)
    # 段階2：実際の最終的なポイント（1局だけの対局では 0）と、局ごとの (和了, 放銃, テンパイ, リーチ, 鳴いた回数)。
    final_points: float = 0.0
    kyokus: list[tuple[bool, bool, bool, bool, int]] = field(default_factory=list)


@dataclass
class Segment:
    """終わった局1つ分の学習のデータ。`reward` は、その局の前後の最終的なポイントの予測の差。"""

    seed: int
    learner: int
    turns: list[Turn]
    reward: float

    def n_decisions(self) -> int:
        return sum(len(t.decisions) for t in self.turns)

    def scale(self, cfg) -> float:
        return cfg.final_reward_scale


def _through_past(gen):
    """影の Game の判断の流れのお願いを、`PastReq` に包んで外へ渡す。"""
    try:
        req = next(gen)
        while True:
            answer = yield PastReq(req)
            req = gen.send(answer)
    except StopIteration as e:
        return e.value


def _key(action) -> tuple:
    return (int(action.action_type), action.tile, tuple(sorted(action.consume_tiles)))


class Game:
    """1つの対局。`play()` はジェネレーターで、お願いを出し、終わると `GameResult` を返す。

    - 1局だけの対局（"4p-single"）：Game 1つが学習のデータ1つ（`turns`・`reward()`）になる。
    - 東風戦・半荘戦（`multi`）：終わった局ごとの `Segment` を `outbox` に入れる（`need_outcome` のとき）。
      Game 自身は学習のデータにならず、終わった後に `Runner.ended` に集まる。
    - `keep_turns` を False にすると、手番の記録（トークンを含み、重い）を残さない（評価・データ集めで使う）。
    """

    def __init__(
        self,
        seed: int,
        learner: int,
        normalizer: Normalizer,
        game_mode: str = "4p-single",
        rule="tenhou",
        need_outcome: bool = False,
        past_seats: tuple[int, ...] = (),
        keep_turns: bool = True,
        keep_samples: bool = True,
    ):
        self.seed = seed
        self.learner = learner
        self.normalizer = normalizer
        self.game_mode = game_mode
        self.rule = rule
        self.multi = "east" in game_mode or "half" in game_mode
        self.need_outcome = need_outcome and self.multi
        self.keep_turns = keep_turns
        self.keep_samples = keep_samples
        self.turns: list[Turn] = []
        self.result: GameResult | None = None
        self._turn: Turn | None = None  # 押し度が出ていて、まだ終わっていない手番
        self._riichi_step = False  # リーチを宣言した直後（次の打牌は同じ手番）
        self._pending_discard: int | None = None  # 鳴いた後に自動で切る牌
        self._riichi = False
        self._calls = 0
        self._samples: list[tuple[str, float, float, bool]] = []
        # 相手の席の過去の自分（影）。判断の流れは同じで、記録は残さない。
        self.shadows = {
            seat: Game(seed, seat, normalizer, game_mode, rule, keep_turns=False, keep_samples=False)
            for seat in past_seats
            if seat != learner
        }
        # 東風戦・半荘戦
        self.outbox: list[Segment] = []  # 終わった局のうち、まだ `Runner` が受け取っていないもの
        self.segments: list[Segment] = []  # 終わった局すべて（`need_outcome` のとき）
        self.starts: list[KyokuStart] = []  # 各局の始まりの場の状況
        self.final_abs: list[float] = []  # 4人の実際の最終的なポイント（絶対の席の順）。終わった後に入る
        self.predictions: list[float] = []  # 各局の始まりの、学ぶ側の最終的なポイントの予測
        self._pred = 0.0
        self._key: tuple = ()
        self._seg_start = 0
        self._log_pos = 0
        self._kyokus: list[tuple[bool, bool, bool, bool, int]] = []
        self._kyoku_calls = 0

    def n_decisions(self) -> int:
        return sum(len(t.decisions) for t in self.turns)

    @property
    def reward(self) -> float:
        """1局だけの対局での、学ぶ側の素点の増減÷1000。"""
        assert self.result is not None
        return self.result.delta

    def scale(self, cfg) -> float:
        return cfg.reward_scale

    def play(self) -> Generator[PushReq | ChoiceReq | OutcomeReq | PastReq, tuple, GameResult]:
        env = RiichiEnv(game_mode=self.game_mode, seed=self.seed, rule=self.rule)
        obs = env.reset()
        start = env.scores()[self.learner]
        if self.multi:
            yield from self._begin_kyoku(env)
        for _ in range(100000):
            if env.done():
                break
            actions = {}
            for pid, o in obs.items():
                legal = o.legal_actions()
                if not legal:
                    continue
                if pid == self.learner:
                    actions[pid] = yield from self._act(env, o, legal)
                elif pid in self.shadows:
                    actions[pid] = yield from _through_past(self.shadows[pid]._act(env, o, legal))
                else:
                    actions[pid] = env.zentsuppa_action(o)
            obs = env.step(actions)
            if self.multi and (env.done() or self._kyoku_key(env) != self._key):
                yield from self._end_kyoku(env)
        if not env.done():
            raise RuntimeError("対局が終わらなかった")
        self.result = self._finish_multi(env, start) if self.multi else self._finish(env, start)
        return self.result

    # ---- 東風戦・半荘戦：局の区切り ----

    @staticmethod
    def _kyoku_key(env: RiichiEnv) -> tuple:
        return (env.kyoku_idx, env.round_wind, env.oya, env.honba)

    def _begin_kyoku(self, env: RiichiEnv):
        """局の始まりを記録し、必要なら最終的なポイントの予測をもらう。"""
        self._key = self._kyoku_key(env)
        base = env.rule.starting_score
        start = KyokuStart(
            remaining_kyokus(self.game_mode, env.round_wind, env.oya),
            env.round_wind,
            env.honba,
            env.riichi_sticks,
            [s - base for s in env.scores()],
            env.oya,
        )
        self.starts.append(start)
        self._riichi = False
        self._kyoku_calls = 0
        if self.need_outcome:
            predicted = yield OutcomeReq(outcome_features(start, self.learner, self.normalizer))
            self._pred = float(predicted[0])
        self.predictions.append(self._pred)

    def _end_kyoku(self, env: RiichiEnv):
        """終わった局の結果を決めて、`Segment` にする。次の局があれば、その始まりを記録する。"""
        done = env.done()
        me = self.learner
        log = env.mjai_log
        end = len(log) if done else max(i for i, e in enumerate(log) if e["type"] == "start_kyoku")
        events = log[self._log_pos : end]
        self._log_pos = end
        horas = [e for e in events if e["type"] == "hora"]
        win = any(e["actor"] == me for e in horas)
        deal_in = any(e["actor"] != me and e["target"] == me for e in horas)
        # 流局のテンパイは、ノーテン罰符の受け取りで分かる（全員テンパイ・全員ノーテンは見分けられず、なしにする）。
        drawn = any(e["type"] == "ryukyoku" and e["deltas"][me] > 0 for e in events)
        self._kyokus.append((win, deal_in, win or drawn, self._riichi, self._kyoku_calls))
        old = self._pred
        if done:
            target = float(env.points()[me])
            self.final_abs = [float(p) for p in env.points()]
        else:
            yield from self._begin_kyoku(env)
            target = self._pred
        if self.need_outcome:
            segment = Segment(self.seed, me, self.turns[self._seg_start :], target - old)
            self.segments.append(segment)
            self.outbox.append(segment)
        self._seg_start = len(self.turns)
        # 手番の途中の状態は、局をまたがない。
        self._turn, self._riichi_step, self._pending_discard = None, False, None
        for shadow in self.shadows.values():
            shadow._turn, shadow._riichi_step, shadow._pending_discard = None, False, None

    def _finish_multi(self, env: RiichiEnv, start: int) -> GameResult:
        me = self.learner
        k = self._kyokus
        return GameResult(
            seed=self.seed,
            learner=me,
            delta=(env.scores()[me] - start) / 1000.0,
            win=any(x[0] for x in k),
            deal_in=any(x[1] for x in k),
            tenpai=any(x[2] for x in k),
            riichi=any(x[3] for x in k),
            calls=sum(x[4] for x in k),
            samples=self._samples,
            final_points=float(env.points()[me]),
            kyokus=k,
        )

    # ---- 1局だけの対局の結果 ----

    def _finish(self, env: RiichiEnv, start: int) -> GameResult:
        me = self.learner
        log = env.mjai_log
        first = max(i for i, e in enumerate(log) if e["type"] == "start_kyoku")
        horas = [e for e in log[first:] if e["type"] == "hora"]
        win = any(e["actor"] == me for e in horas)
        deal_in = any(e["actor"] != me and e["target"] == me for e in horas)
        waits = env.get_observations([me])[me].waits
        return GameResult(
            seed=self.seed,
            learner=me,
            delta=(env.scores()[me] - start) / 1000.0,
            win=win,
            deal_in=deal_in,
            tenpai=win or len(waits) > 0,
            riichi=self._riichi,
            calls=self._calls,
            samples=self._samples,
            kyokus=[(win, deal_in, win or len(waits) > 0, self._riichi, self._calls)],
        )

    # ---- 判断の流れ ----

    def _act(self, env: RiichiEnv, obs, legal) -> Generator[PushReq | ChoiceReq, tuple, object]:
        types = {a.action_type for a in legal}
        # アガれるなら必ずアガる。
        for kind in (ActionType.TSUMO, ActionType.RON):
            if kind in types:
                return next(a for a in legal if a.action_type == kind)
        if self._pending_discard is not None and ActionType.DISCARD in types:
            return self._forced_discard(legal)
        if len(legal) == 1:
            # 選択肢が1つだけ：モデルを呼ばず、記録にも入れない（リーチ後のツモ切りなど）。
            self._turn = None
            self._riichi_step = False
            return legal[0]
        if types & CALLS:
            return (yield from self._call(env, obs, legal))
        if types & ({ActionType.DISCARD, ActionType.RIICHI, ActionType.KYUSHU_KYUHAI} | KANS):
            return (yield from self._own_turn(env, obs, legal))
        return legal[0]

    def _forced_discard(self, legal):
        """鳴いた後に、選んだ組み合わせの牌を切る。判断ではない。"""
        tile = self._pending_discard
        self._pending_discard = None
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        for a in discards:
            if a.tile == tile:
                return a
        raise RuntimeError(f"鳴いた後に切る牌 {tile} が打牌の合法手にない")

    def _ensure_turn(self, rec: ObsRec, cand: str):
        """この手番の押し度がまだなら出してもらう。"""
        if self._turn is None:
            push, value = yield PushReq(rec, cand)
            self._turn = Turn(rec, cand, push, value)
            if self.keep_turns:
                self.turns.append(self._turn)
        return self._turn

    def _decide(self, turn: Turn, kind: str, rec: ObsRec, sub: np.ndarray | None):
        choice, logp = yield ChoiceReq(kind, rec, sub, turn.push)
        turn.decisions.append(Decision(kind, rec, sub, choice, logp))
        return choice

    def _own_turn(self, env: RiichiEnv, obs, legal):
        types = {a.action_type for a in legal}
        if not self._riichi_step:
            self._turn = None
        self._riichi_step = False
        tokens = env.ai_tokens(obs)
        rec = ObsRec.from_tokens(tokens, self.normalizer)
        legal_keys = {_key(a): a for a in legal}

        # 九種九牌
        if ActionType.KYUSHU_KYUHAI in types:
            turn = yield from self._ensure_turn(rec, "discard")
            if (yield from self._decide(turn, "kyushu", rec, None)):
                self._turn = None
                return next(a for a in legal if a.action_type == ActionType.KYUSHU_KYUHAI)

        # カン（暗槓・加槓）
        kan_sub = [i for i, a in enumerate(tokens["kan_actions"]) if _key(a) in legal_keys]
        if kan_sub:
            turn = yield from self._ensure_turn(rec, "discard")
            choice = yield from self._decide(turn, "kan", rec, np.array(kan_sub, dtype=np.int64))
            if choice > 0:
                self._turn = None
                return legal_keys[_key(tokens["kan_actions"][kan_sub[choice - 1]])]

        # リーチ
        if ActionType.RIICHI in types:
            flagged = np.nonzero(rec.discard[:, DISCARD_RIICHI_POSSIBLE] > 0.5)[0]
            if len(flagged) > 0:
                turn = yield from self._ensure_turn(rec, "discard")
                if (yield from self._decide(turn, "riichi", rec, flagged.astype(np.int64))):
                    self._riichi_step = True
                    self._riichi = True
                    return next(a for a in legal if a.action_type == ActionType.RIICHI)

        # 打牌
        discard_sub = [i for i, a in enumerate(tokens["discard_actions"]) if _key(a) in legal_keys]
        if not discard_sub:
            raise RuntimeError("打牌の候補が合法手にない")
        if len(discard_sub) == 1:
            self._turn = None
            return legal_keys[_key(tokens["discard_actions"][discard_sub[0]])]
        turn = yield from self._ensure_turn(rec, "discard")
        sub = np.array(discard_sub, dtype=np.int64)
        choice = yield from self._decide(turn, "discard", rec, sub)
        index = discard_sub[choice]
        danger = float(rec.discard[index, DANGER].sum())
        if self.keep_samples:
            self._samples.append(("discard", turn.push, danger, rec.opponent_riichi()))
        self._turn = None
        return legal_keys[_key(tokens["discard_actions"][index])]

    def _call(self, env: RiichiEnv, obs, legal):
        tokens = env.ai_tokens(obs)
        rec = ObsRec.from_tokens(tokens, self.normalizer)
        legal_keys = {_key(a): a for a in legal}
        sub = [i for i, a in enumerate(tokens["call_actions"]) if _key(a) in legal_keys]
        if len(sub) <= 1:
            # 見送りしか残らないときは、鳴かずに見送る（合法手の先頭が鳴きのこともあるので、見送りを選ぶ）。
            return next((a for a in legal if a.action_type == ActionType.PASS), legal[0])
        self._turn = None
        turn = yield from self._ensure_turn(rec, "call")
        choice = yield from self._decide(turn, "call", rec, np.array(sub, dtype=np.int64))
        index = sub[choice]
        action = tokens["call_actions"][index]
        discard = tokens["call_discards"][index]
        danger = float(rec.call[index, DANGER].sum())
        if self.keep_samples:
            self._samples.append(("call", turn.push, danger, rec.opponent_riichi()))
        self._turn = None
        if action.action_type != ActionType.PASS:
            self._calls += 1
            self._kyoku_calls += 1
            self._pending_discard = discard
        return legal_keys[_key(action)]
