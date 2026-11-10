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

from array import array
from collections.abc import Generator
from dataclasses import dataclass, field

import numpy as np

from riichienv import ActionType, HandEvaluator, RiichiEnv

from .features import (
    DANGER,
    DISCARD_RIICHI_POSSIBLE,
    ROUND_REMAINING,
    KyokuStart,
    Normalizer,
    ObsRec,
    outcome_features,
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


class Samples:
    """押し度を使った打牌・鳴きの判断ごとの記録（押し度・切った牌の危険度・他家のリーチがあるか）。

    判断の数だけ Python のタプルを貯めないよう、小さな配列（array）に詰める。
    """

    __slots__ = ("push", "danger", "riichi")

    def __init__(self) -> None:
        self.push = array("f")
        self.danger = array("f")
        self.riichi = array("b")

    def add(self, push: float, danger: float, riichi: bool) -> None:
        self.push.append(push)
        self.danger.append(danger)
        self.riichi.append(1 if riichi else 0)

    def __len__(self) -> int:
        return len(self.push)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(押し度, 危険度, リーチがあるか) の numpy の配列（写し）。"""
        return (
            np.array(self.push, dtype=np.float32),
            np.array(self.danger, dtype=np.float32),
            np.array(self.riichi, dtype=bool),
        )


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
    # 押し度を使った打牌・鳴きの判断ごとの記録（押し度・切った牌の危険度・他家のリーチがあるか）
    samples: Samples = field(default_factory=Samples)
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
    score_delta: float = 0.0  # その局の、学ぶ側の素点の増減÷1000（記録のため。学習には使わない）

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
      Game 自身は学習のデータにならない。局を `outbox` に出したら、その局の手番の記録（トークンを含み、重い）は
      Game の側から外す（`turns` に残さない）。終わった後は `release()` で、要る結果（`result`・`starts` など）
      だけを残し、手番の記録への参照を切る。
    - `keep_turns` を False にすると、手番の記録を最初から残さない（評価・データ集めで使う）。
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
        # 鳴きを選んだ直後の (鳴いた後に切る牌, そのときの自分の副露の数)。次に呼ばれたときに、副露が増えて
        # いれば鳴きが成立している（他家のポン・大明槓が優先されて、成立しないことがある）。
        self._pending_call: tuple[int | None, int] | None = None
        self._pending_discard: int | None = None  # 鳴きが成立した後に自動で切る牌
        self._riichi = False
        self._calls = 0
        self._samples = Samples()
        # 相手の席の過去の自分（影）。判断の流れは同じで、記録は残さない。
        self.shadows = {
            seat: Game(seed, seat, normalizer, game_mode, rule, keep_turns=False, keep_samples=False)
            for seat in past_seats
            if seat != learner
        }
        # 東風戦・半荘戦
        self.outbox: list[Segment] = []  # 終わった局のうち、まだ `Runner` が受け取っていないもの
        self.rewards: list[float] = []  # 各局の結果（`need_outcome` のとき。手番の記録は持たない）
        self.starts: list[KyokuStart] = []  # 各局の始まりの場の状況
        self.final_abs: list[float] = []  # 4人の実際の最終的なポイント（絶対の席の順）。終わった後に入る
        self.predictions: list[float] = []  # 各局の始まりの、学ぶ側の最終的なポイントの予測
        self._pred = 0.0
        self._key: tuple = ()
        self._seg_start = 0
        self._log_pos = 0
        self._kyokus: list[tuple[bool, bool, bool, bool, int]] = []
        self._kyoku_calls = 0
        self._kyoku_start_score = 0
        self._end_tenpai: bool | None = None  # 牌山が尽きたときの、学ぶ側のテンパイ（流局の判定に使う）

    def n_decisions(self) -> int:
        return sum(len(t.decisions) for t in self.turns)

    def release(self) -> None:
        """終わった対局から、手番の記録・影・未受け取りの局への参照を切る（要る結果だけ残す）。"""
        self.turns = []
        self.outbox = []
        self.shadows = {}
        self._turn = None
        self._pending_call = None

    @property
    def score_delta(self) -> float:
        """1局だけの対局での、学ぶ側の素点の増減÷1000（`reward` と同じ）。"""
        return self.reward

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
            if self.multi and any(o.wall_remaining == 0 for o in obs.values()):
                # 牌山が尽きた後の手番：この後の流局で、全員テンパイ・全員ノーテンも見分けられるよう、テンパイを控える。
                self._end_tenpai = self._tenpai_after(env, obs, actions)
            obs = env.step(actions)
            if self.multi and (env.done() or self._kyoku_key(env) != self._key):
                yield from self._end_kyoku(env)
        if not env.done():
            raise RuntimeError("対局が終わらなかった")
        self.result = self._finish_multi(env, start) if self.multi else self._finish(env, start)
        return self.result

    def _tenpai_after(self, env: RiichiEnv, obs: dict, actions: dict) -> bool:
        """この手番の行動の後に、学ぶ側がテンパイしているか（待ちがあるか。1局だけの対局の判定と同じ）。"""
        me = self.learner
        o = obs.get(me)
        if o is None:
            return len(env.get_observations([me])[me].waits) > 0
        hand = list(o.hand)
        act = actions.get(me)
        if len(hand) % 3 == 2 and act is not None and act.action_type == ActionType.DISCARD and act.tile in hand:
            hand.remove(act.tile)  # 最後の牌を自分が切る手番：切った後の形で見る
        elif len(hand) % 3 == 2:
            return False
        return len(HandEvaluator(hand, list(o.melds[me])).get_waits()) > 0

    # ---- 東風戦・半荘戦：局の区切り ----

    @staticmethod
    def _kyoku_key(env: RiichiEnv) -> tuple:
        return (env.kyoku_idx, env.round_wind, env.oya, env.honba)

    def _begin_kyoku(self, env: RiichiEnv):
        """局の始まりを記録し、必要なら最終的なポイントの予測をもらう。"""
        self._key = self._kyoku_key(env)
        base = env.rule.starting_score
        # 残りの局数は、本体の局のトークンの値から読む（Python の側で数え直さない）。
        round_token = np.frombuffer(env.ai_tokens(env.get_observations([self.learner])[self.learner])["round"], "<f4")
        start = KyokuStart(
            int(round_token[ROUND_REMAINING].argmax()),
            env.round_wind,
            env.honba,
            env.riichi_sticks,
            [s - base for s in env.scores()],
            env.oya,
        )
        self.starts.append(start)
        self._riichi = False
        self._kyoku_calls = 0
        self._end_tenpai = None
        self._kyoku_start_score = env.scores()[self.learner]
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
        # 流局のテンパイ：牌山が尽きたときに控えた、学ぶ側のテンパイ（全員テンパイ・全員ノーテンも数える）。
        # 途中流局（九種九牌など）は、ノーテン罰符の受け取りがないのでテンパイにしない。
        drawn = any(e["type"] == "ryukyoku" and e["reason"] in ("exhaustive_draw", "nagashimangan") for e in events)
        tenpai = win or (drawn and self._drawn_tenpai(events, me))
        self._kyokus.append((win, deal_in, tenpai, self._riichi, self._kyoku_calls))
        score_delta = (env.scores()[me] - self._kyoku_start_score) / 1000.0
        old = self._pred
        if done:
            target = float(env.points()[me])
            self.final_abs = [float(p) for p in env.points()]
        else:
            yield from self._begin_kyoku(env)
            target = self._pred
        if self.need_outcome:
            self.outbox.append(Segment(self.seed, me, self.turns[self._seg_start :], target - old, score_delta))
            self.rewards.append(target - old)
        # 局を出したら、その局の手番の記録は Game の側から外す（全手番を残さない）。
        self.turns = []
        self._seg_start = 0
        # 手番の途中の状態は、局をまたがない。
        self._turn, self._riichi_step, self._pending_discard, self._pending_call = None, False, None, None
        for shadow in self.shadows.values():
            shadow._turn, shadow._riichi_step, shadow._pending_discard = None, False, None
            shadow._pending_call = None

    def _drawn_tenpai(self, events: list, me: int) -> bool:
        """牌山が尽きた流局で、学ぶ側がテンパイだったか。ノーテン罰符の受け渡しがあれば、それで決まる。

        全員テンパイ・全員ノーテンのときは受け渡しがなく、牌山が尽きたときに控えた待ちで見る。
        """
        for e in events:
            if e["type"] == "ryukyoku" and e["reason"] == "exhaustive_draw" and any(e["deltas"]):
                return e["deltas"][me] > 0
        return bool(self._end_tenpai)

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
        if self._pending_call is not None:
            self._settle_call(obs)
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

    def _settle_call(self, obs) -> None:
        """鳴きを選んだ後、次に呼ばれたときに、鳴きが成立したかを自分の副露の数で確かめる。

        他家のポン・大明槓が優先されると、選んだチーなどは成立しない。そのときは覚えた牌を捨てて、
        普通に判断する（古い牌を切らない）。鳴いた回数も、成立したときだけ数える。
        """
        assert self._pending_call is not None
        discard, melds_before = self._pending_call
        self._pending_call = None
        if len(obs.melds[self.learner]) > melds_before:
            self._pending_discard = discard
            self._calls += 1
            self._kyoku_calls += 1
        else:
            self._pending_discard = None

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
            self._samples.add(turn.push, danger, rec.opponent_riichi())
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
            self._samples.add(turn.push, danger, rec.opponent_riichi())
        self._turn = None
        self._pending_discard = None
        if action.action_type != ActionType.PASS:
            self._pending_call = (discard, len(obs.melds[self.learner]))
        return legal_keys[_key(action)]
