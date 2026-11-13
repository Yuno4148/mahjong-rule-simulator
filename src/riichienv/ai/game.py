"""卓（`Game`）と席（`Seat`）。席ごとに最新の重みか過去の世代の重みで打ち、機械の席は全ツッパで打つ対局を、1つ進める。

PyTorch には依存しない。モデルの判断が要るところで、対局は「お願い」（`PushReq`・`ChoiceReq`）を出して止まり
（Python のジェネレーター）、答えを受け取って続きを進める。多くの対局のお願いをまとめてモデルに通すのは
`runner.py` の役目である。

作り（設計メモ版160）：

- **卓**（`Game`）：本体を進める、局の区切り、席の決め方（`seating.py` の `decide_seats`）、局の結果の集計。
  機械の席には `Seat` を置かず、本体の `env.zentsuppa_action` を呼ぶ。
- **席**（`Seat`）：判断の流れ、手番の途中の状態、手番の記録、局ごとの集計（リーチ・鳴いた回数）。席は局の始まり
  ごとに作り直す（局をまたぐ状態がない）。最新の重みで打つ席の判断は `Segment`（学習のデータ）になる。過去の世代の
  重みで打つ席は、同じ判断の流れを使うが、記録は残さない（お願いに重みの名前を付けて、その重みで答えてもらう）。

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

学習のデータは、局と席ごとの `Segment` だけ（1局だけの対局も、東風戦・半荘戦も同じ）。1局だけの対局の結果は、
その席の素点の増減÷1000。東風戦・半荘戦（段階2）の結果は、その局の始まりと次の局の始まりの、その席から見た
最終的なポイントの予測の差（`OutcomeReq` で予測のモデルに答えてもらう。局の始まりごとに4席ぶんを1回で頼む）。
最後の局は、次の予測の代わりに、実際の最終的なポイントを使う。
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Generator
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
from .payoff import payoff
from .record import RecordWriter
from .seating import LATEST, MACHINE, SeatKind, decide_seats

CALLS = {ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN}
KANS = {ActionType.ANKAN, ActionType.KAKAN}


@dataclass
class PushReq:
    """押し度と価値の見積もりをください。`cand` は候補の種類（"discard" か "call"）。

    `weights` は、どの重みで答えるか（`LATEST` か、世代の番号）。
    """

    rec: ObsRec
    cand: str
    weights: SeatKind = LATEST


@dataclass
class ChoiceReq:
    """判断をください。`kind` は discard / call / riichi / kyushu / kan。

    - discard：`rec.discard[sub]` から1つ選ぶ。call：`rec.call[sub]` から1つ選ぶ（見送りを含む）。
    - riichi：`rec.discard[sub]`（リーチできる切り方）を渡して、する（1）・しない（0）を選ぶ。
    - kyushu：`rec.discard`（今の14枚の切り方すべて）を渡して、する・しないを選ぶ。
    - kan：`rec.discard` すべてと `rec.kan[sub]` を渡して、0（カンしない）か、i+1（i 番目のカン）を選ぶ。

    `weights` は、どの重みで答えるか（`LATEST` か、世代の番号）。
    """

    kind: str
    rec: ObsRec
    sub: np.ndarray | None
    push: float
    weights: SeatKind = LATEST


@dataclass
class OutcomeReq:
    """局の始まりの、最終的なポイントの予測をください。

    `features` は (席の数, 入力の幅)：各席から見た入力（局の始まりごとに4席ぶんを1回で頼む）。答えは、席ごとの
    「自分の最終的なポイント」の予測のリスト。
    """

    features: np.ndarray


@dataclass
class KyokuReq:
    """東風戦・半荘戦の、局の区切り（席を決める前）。答えは要らない（`None`）。

    席（最新か、どの世代か）は、この区切りを過ぎた後に決める。`Runner` は、学習の打ち終える段階で、ここで止まっている
    対局を止めて（`parked`）、次の更新の始めに戻す。そのため、止めていた局の席は、その局を打つ更新の世代で決まる
    （前の更新の世代の席が、次の更新に持ち越されない）。
    """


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
    """学ぶ側（`learner` の席。必ず最新の重み）の、対局1つぶんの結果。評価・目標の判定が使う。"""

    seed: int
    learner: int
    delta: float  # 学ぶ側の素点の増減÷1000
    calls: int  # 学ぶ側が鳴いた回数（チー・ポン・大明槓）
    # 押し度を使った打牌・鳴きの判断ごとの記録（押し度・切った牌の危険度・他家のリーチがあるか）
    samples: Samples = field(default_factory=Samples)
    # 段階2：実際の最終的なポイント（1局だけの対局では 0）と、局ごとの (和了, 放銃, テンパイ, リーチ, 鳴いた回数)。
    final_points: float = 0.0
    rank: int = 0  # 東風戦・半荘戦の学ぶ側の着順（1〜4。本体の ranks()。1局だけの対局では 0）
    kyokus: list[tuple[bool, bool, bool, bool, int]] = field(default_factory=list)


@dataclass
class Segment:
    """終わった局の、最新の重みで打った席1つぶんの学習のデータ。

    `reward` は、1局だけの対局ではその席の素点の増減÷1000、東風戦・半荘戦ではその席から見た、その局の前後の
    最終的なポイントの予測の差。`scale_key` は、結果を割る大きさの設定の名前（`scale(cfg)`）。
    `score_delta` 以降は、見張りのための記録（学習には使わない）。
    """

    seed: int
    seat: int
    turns: list[Turn]
    reward: float
    scale_key: str = "reward_scale"
    score_delta: float = 0.0  # その局の、その席の素点の増減÷1000
    kyoku: int = 0  # 対局の中の局の通し番号（0から）
    win: bool = False
    deal_in: bool = False
    tenpai: bool = False
    riichi: bool = False
    calls: int = 0
    drawn: bool = False  # 流局した（途中流局を含む）
    mixed: bool = False  # この局の卓に、過去の世代の席があった
    # この局の過去の世代の席の素点の増減÷1000。数え直さないよう、同じ局の最初の Segment だけが持つ。
    others: tuple[float, ...] = ()
    # 対局の最初の局の予測と実際の最終的なポイントの差の二乗。学ぶ側（learner）の、最後の局の Segment だけが持つ。
    outcome_err2: float | None = None

    def n_decisions(self) -> int:
        return sum(len(t.decisions) for t in self.turns)

    def scale(self, cfg) -> float:
        return getattr(cfg, self.scale_key)


def _key(action) -> tuple:
    return (int(action.action_type), action.tile, tuple(sorted(action.consume_tiles)))


class Seat:
    """席1つの判断の流れ。局の始まりごとに作り直す。

    `weights` は、お願いに付ける重みの名前（`LATEST` か、世代の番号）。`LATEST` の席の判断だけが記録される
    （`keep_turns` が True のとき、手番が `turns` に入る）。世代の席は、同じ判断の流れを使い、記録を残さない。
    `samples` を渡すと、押し度を使った判断ごとの記録を足す（評価で使う）。
    """

    def __init__(
        self,
        index: int,
        normalizer: Normalizer,
        weights: SeatKind = LATEST,
        keep_turns: bool = True,
        samples: Samples | None = None,
    ):
        self.index = index
        self.normalizer = normalizer
        self.weights = weights
        self.tracked = weights == LATEST  # 最新の重みの席：結果を集計する
        self.keep_turns = keep_turns and self.tracked
        self.samples = samples
        self.turns: list[Turn] = []
        self.riichi = False  # この局でリーチした
        self.calls = 0  # この局で鳴いた回数（チー・ポン・大明槓）
        self.end_tenpai: bool | None = None  # 牌山が尽きたときのテンパイ（流局の判定に使う）
        self._turn: Turn | None = None  # 押し度が出ていて、まだ終わっていない手番
        self._riichi_step = False  # リーチを宣言した直後（次の打牌は同じ手番）
        # 鳴きを選んだ直後の (鳴いた後に切る牌, そのときの自分の副露の数)。次に呼ばれたときに、副露が増えて
        # いれば鳴きが成立している（他家のポン・大明槓が優先されて、成立しないことがある）。
        self._pending_call: tuple[int | None, int] | None = None
        self._pending_discard: int | None = None  # 鳴きが成立した後に自動で切る牌

    def n_decisions(self) -> int:
        return sum(len(t.decisions) for t in self.turns)

    def act(self, env: RiichiEnv, obs, legal) -> Generator[PushReq | ChoiceReq, tuple, object]:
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
        if len(obs.melds[self.index]) > melds_before:
            self._pending_discard = discard
            self.calls += 1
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
            push, value = yield PushReq(rec, cand, self.weights)
            self._turn = Turn(rec, cand, push, value)
            if self.keep_turns:
                self.turns.append(self._turn)
        return self._turn

    def _decide(self, turn: Turn, kind: str, rec: ObsRec, sub: np.ndarray | None):
        choice, logp = yield ChoiceReq(kind, rec, sub, turn.push, self.weights)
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
                    self.riichi = True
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
        if self.samples is not None:
            self.samples.add(turn.push, float(rec.discard[index, DANGER].sum()), rec.opponent_riichi())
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
        if self.samples is not None:
            self.samples.add(turn.push, float(rec.call[index, DANGER].sum()), rec.opponent_riichi())
        self._turn = None
        self._pending_discard = None
        if action.action_type != ActionType.PASS:
            self._pending_call = (discard, len(obs.melds[self.index]))
        return legal_keys[_key(action)]


class Game:
    """卓：1つの対局を進める。`play()` はジェネレーターで、お願いを出し、終わると `GameResult` を返す。

    - 局の始まりごとに、`seating(局の通し番号)` で4席の決め方（`LATEST`・世代の番号・`MACHINE`）を決め、機械でない席に
      `Seat` を置く。`learner` の席は必ず `LATEST`（`result` と評価の集計は、この席のもの）。`seating` を省くと、
      `seating.decide_seats` の `mixed=False`。
    - 終わった局ごとに、最新の重みの席の `Segment` を `outbox` に入れる（`keep_turns` のとき。東風戦・半荘戦は
      `need_outcome` も要る）。手番の記録（トークンを含み、重い）は `Segment` が持ち、Game は持たない。終わった後は
      `release()` で、要る結果（`result`・`starts` など）だけを残す。
    - `keep_turns` を False にすると、手番の記録を最初から残さない（評価・データ集めで使う）。
    - `keep_samples` は、押し度の記録（`result.samples`。評価で使う）を `learner` の席について残すか。
    - `recorder`（`record.RecordWriter`）を渡すと、終わった対局を1件ずつ記録のファイルに足す（None なら残さない）。
    - 東風戦・半荘戦の最終的なポイントは、成績の式（`payoff.payoff`）の値。
    """

    def __init__(
        self,
        seed: int,
        learner: int,
        normalizer: Normalizer,
        game_mode: str = "4p-single",
        rule="tenhou",
        need_outcome: bool = False,
        seating: Callable[[int], tuple[SeatKind, ...]] | None = None,
        keep_turns: bool = True,
        keep_samples: bool = True,
        recorder: RecordWriter | None = None,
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
        self._rec = recorder.open_game(seed, game_mode, rule) if recorder else None
        self.seating = seating or (lambda kyoku_no: decide_seats(None, learner, 0, kyoku_no, mixed=False))
        self.result: GameResult | None = None
        self.seats: dict[int, Seat] = {}  # 今の局の、機械でない席
        self.kinds: tuple[SeatKind, ...] = (MACHINE,) * 4  # 今の局の、4席の決め方
        self.outbox: list[Segment] = []  # 終わった局のうち、まだ `Runner` が受け取っていないもの
        self.starts: list[KyokuStart] = []  # 各局の始まりの場の状況
        self.final_abs: list[float] = []  # 4人の実際の最終的なポイント（絶対の席の順）。終わった後に入る
        self.predictions: list[float] = []  # `learner` の各局の始まりの、最終的なポイントの予測
        self._preds = [0.0] * 4  # 今の局の始まりの、4席の最終的なポイントの予測
        self._key: tuple = ()
        self._kyoku_no = 0  # 次の局の通し番号（今の局の通し番号 + 1）
        self._log_pos = 0
        self._kyokus: list[tuple[bool, bool, bool, bool, int]] = []  # learner の局ごとの結果
        self._kyoku_start_scores: list[int] = []
        self._samples = Samples()

    def release(self) -> None:
        """終わった対局から、席・未受け取りの局への参照を切る（要る結果だけ残す）。"""
        self.seats = {}
        self.outbox = []

    def play(self) -> Generator[PushReq | ChoiceReq | OutcomeReq | KyokuReq, tuple, GameResult]:
        env = RiichiEnv(game_mode=self.game_mode, seed=self.seed, rule=self.rule)
        obs = env.reset()
        start = env.scores()[self.learner]
        yield from self._observe_kyoku(env)
        yield from self._seat_kyoku(env)
        for _ in range(100000):
            if env.done():
                break
            actions = {}
            # 同じ手番に複数の席が答える（鳴きなど）ときは、席の順に答える。本体が返す辞書の順は、プロセスごとに
            # 変わりうるので、そのままだと、確率で選ぶときの乱数の使い方の順が変わり、同じ設定でも結果が変わる。
            for pid in sorted(obs):
                o = obs[pid]
                legal = o.legal_actions()
                if not legal:
                    continue
                seat = self.seats.get(pid)
                if seat is not None:
                    actions[pid] = yield from seat.act(env, o, legal)
                else:
                    actions[pid] = env.zentsuppa_action(o)
            if self.multi and any(o.wall_remaining == 0 for o in obs.values()):
                # 牌山が尽きた後の手番：この後の流局で、全員テンパイ・全員ノーテンも見分けられるよう、テンパイを控える。
                for seat in self.seats.values():
                    if seat.tracked:
                        seat.end_tenpai = self._tenpai_after(env, obs, actions, seat.index)
            if self._rec:
                self._rec.step(actions, env.rule.aka_dora)
            obs = env.step(actions)
            if env.done() or (self.multi and self._kyoku_key(env) != self._key):
                yield from self._end_kyoku(env)
        if not env.done():
            raise RuntimeError("対局が終わらなかった")
        self.result = self._finish(env, start)
        return self.result

    @staticmethod
    def _tenpai_after(env: RiichiEnv, obs: dict, actions: dict, me: int) -> bool:
        """この手番の行動の後に、`me` の席がテンパイしているか（待ちがあるか。1局だけの対局の判定と同じ）。"""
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

    # ---- 局の区切り ----

    @staticmethod
    def _kyoku_key(env: RiichiEnv) -> tuple:
        return (env.kyoku_idx, env.round_wind, env.oya, env.honba)

    def _observe_kyoku(self, env: RiichiEnv):
        """局の始まりを記録する。東風戦・半荘戦は、場の状況を記録し、必要なら最終的なポイントの予測（4席ぶん）をもらう。

        予測は席の決め方によらない（4席ぶん出す）ので、席を決める前にもらう。
        """
        self._key = self._kyoku_key(env)
        self._kyoku_start_scores = list(env.scores())
        self._kyoku_no += 1
        if self.multi:
            base = env.rule.starting_score
            # 残りの局数は、本体の局のトークンの値から読む（Python の側で数え直さない）。
            obs = env.get_observations([self.learner])[self.learner]
            round_token = np.frombuffer(env.ai_tokens(obs)["round"], "<f4")
            start = KyokuStart(
                int(round_token[ROUND_REMAINING].argmax()),
                env.round_wind,
                env.honba,
                env.riichi_sticks,
                [s - base for s in env.scores()],
                env.oya,
            )
            self.starts.append(start)
            if self.need_outcome:
                features = np.stack([outcome_features(start, s, self.normalizer) for s in range(4)])
                predicted = yield OutcomeReq(features)
                self._preds = [float(p) for p in predicted]
            self.predictions.append(self._preds[self.learner])

    def _seat_kyoku(self, env: RiichiEnv):
        """席を決めて置く（局を打つ直前）。東風戦・半荘戦は、先に局の区切り（`KyokuReq`）で止まれるようにする。"""
        if self.multi:
            yield KyokuReq()
        self.kinds = self.seating(self._kyoku_no - 1)
        if self.kinds[self.learner] != LATEST:
            raise RuntimeError("学ぶ側（learner）の席は、最新の重みでなければならない")
        if self._rec:
            self._rec.kyoku(self.kinds)
        samples = self._samples if self.keep_samples else None
        self.seats = {
            s: Seat(s, self.normalizer, kind, self.keep_turns, samples if s == self.learner else None)
            for s, kind in enumerate(self.kinds)
            if kind != MACHINE
        }

    def _end_kyoku(self, env: RiichiEnv):
        """終わった局の結果を決めて、最新の重みの席ごとに `Segment` にする。次の局があれば、その始まりを記録する。"""
        done = env.done()
        log = env.mjai_log
        end = len(log) if done else max(i for i, e in enumerate(log) if e["type"] == "start_kyoku")
        events = log[self._log_pos : end]
        self._log_pos = end
        horas = [e for e in events if e["type"] == "hora"]
        # 流局のテンパイ：牌山が尽きたときに控えたテンパイ（全員テンパイ・全員ノーテンも数える）。
        # 途中流局（九種九牌など）は、ノーテン罰符の受け取りがないのでテンパイにしない。
        drawn = any(e["type"] == "ryukyoku" for e in events)
        exhausted = any(e["type"] == "ryukyoku" and e["reason"] in ("exhaustive_draw", "nagashimangan") for e in events)
        scores = env.scores()
        deltas = [(scores[s] - self._kyoku_start_scores[s]) / 1000.0 for s in range(4)]
        seats, kinds, kyoku_no, old = self.seats, self.kinds, self._kyoku_no - 1, list(self._preds)
        stats: dict[int, tuple[bool, bool, bool, bool, int]] = {}
        for s, seat in seats.items():
            if not seat.tracked:
                continue
            win = any(e["actor"] == s for e in horas)
            deal_in = any(e["actor"] != s and e["target"] == s for e in horas)
            if self.multi:
                tenpai = win or (exhausted and self._drawn_tenpai(events, s, seat.end_tenpai))
            else:
                tenpai = win or len(env.get_observations([s])[s].waits) > 0
            stats[s] = (win, deal_in, tenpai, seat.riichi, seat.calls)
        self._kyokus.append(stats[self.learner])
        self.seats = {}
        if done:
            target = payoff(env, self.rule, self.game_mode) if self.multi else [0.0] * 4
            self.final_abs = list(target)
        else:
            yield from self._observe_kyoku(env)  # 次の局の始まりを記録し、その予測をもらう（席はまだ決めない）
            target = list(self._preds)
        self._emit(seats, kinds, kyoku_no, stats, deltas, old, target, done, drawn)
        del seats  # この局の席（手番の記録を含む）への参照を、止まる前に切る
        if not done:
            yield from self._seat_kyoku(env)  # 次の局の席を決める（局の区切りで止めた対局は、次の更新の世代で決まる）

    def _emit(self, seats, kinds, kyoku_no, stats, deltas, old, target, done, drawn) -> None:
        """最新の重みの席ごとに、終わった局の `Segment` を `outbox` に入れる。"""
        if not self.keep_turns or (self.multi and not self.need_outcome):
            return
        gen_deltas = tuple(deltas[s] for s, kind in enumerate(kinds) if kind not in (LATEST, MACHINE))
        first = True
        for s in sorted(seats):
            seat = seats[s]
            if not seat.tracked:
                continue
            win, deal_in, tenpai, riichi, calls = stats[s]
            reward = target[s] - old[s] if self.multi else deltas[s]
            err2 = None
            if done and self.multi and s == self.learner:
                err2 = (self.predictions[0] - target[s]) ** 2
            self.outbox.append(
                Segment(
                    self.seed,
                    s,
                    seat.turns,
                    reward,
                    "final_reward_scale" if self.multi else "reward_scale",
                    deltas[s],
                    kyoku_no,
                    win,
                    deal_in,
                    tenpai,
                    riichi,
                    calls,
                    drawn,
                    bool(gen_deltas),
                    gen_deltas if first else (),
                    err2,
                )
            )
            first = False

    @staticmethod
    def _drawn_tenpai(events: list, me: int, end_tenpai: bool | None) -> bool:
        """牌山が尽きた流局で、`me` の席がテンパイだったか。ノーテン罰符の受け渡しがあれば、それで決まる。

        全員テンパイ・全員ノーテンのときは受け渡しがなく、牌山が尽きたときに控えた待ちで見る。
        """
        for e in events:
            if e["type"] == "ryukyoku" and e["reason"] == "exhaustive_draw" and any(e["deltas"]):
                return e["deltas"][me] > 0
        return bool(end_tenpai)

    def _finish(self, env: RiichiEnv, start: int) -> GameResult:
        me = self.learner
        k = self._kyokus
        if self._rec:
            self._rec.finish(env, self.rule)
        return GameResult(
            seed=self.seed,
            learner=me,
            delta=(env.scores()[me] - start) / 1000.0,
            calls=sum(x[4] for x in k),
            samples=self._samples,
            final_points=self.final_abs[me] if self.multi else 0.0,
            rank=int(env.ranks()[me]) if self.multi else 0,
            kyokus=k,
        )
