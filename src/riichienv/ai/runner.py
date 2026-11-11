"""多くの対局を同時に進め、学ぶ側の判断を待つ対局をまとめてモデルに通す。"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch

from .batching import choose, collate_choice, collate_push, decision_scores
from .features import Normalizer
from .game import ChoiceReq, Game, OutcomeReq, PastReq, PushReq
from .models import AiModels


class Actor:
    """お願い（`PushReq`・`ChoiceReq`・`OutcomeReq`・`PastReq`）をまとめて、モデルで答える。

    `outcome` は最終的なポイントの予測のモデル（東風戦・半荘戦で学ぶときに要る）、`past` は相手の席に
    座る過去の自分の重み（`PastReq` に答える）。
    """

    def __init__(
        self,
        models: AiModels,
        device,
        generator: torch.Generator | None,
        greedy: bool,
        outcome=None,
        past: AiModels | None = None,
    ):
        self.models = models
        self.device = device
        self.generator = generator
        self.greedy = greedy
        self.outcome = outcome
        self.past = past

    @torch.no_grad()
    def answer(self, requests: list) -> list[tuple]:
        answers: list[tuple | None] = [None] * len(requests)
        groups: dict[tuple, list[int]] = defaultdict(list)
        inner = []
        for i, r in enumerate(requests):
            use_past = isinstance(r, PastReq)
            req = r.req if use_past else r
            inner.append(req)
            if isinstance(req, OutcomeReq):
                key = (False, "outcome", "")
            else:
                key = (use_past, "push", req.cand) if isinstance(req, PushReq) else (use_past, "choice", req.kind)
            groups[key].append(i)
        for (use_past, what, kind), indices in groups.items():
            models = self.past if use_past else self.models
            if what == "outcome":
                if self.outcome is None:
                    raise RuntimeError("最終的なポイントの予測のモデルがない")
                x = torch.from_numpy(np.stack([inner[i].features for i in indices])).to(self.device)
                for i, row in zip(indices, self.outcome.predict(x).cpu().tolist()):
                    answers[i] = row
            elif what == "push":
                inp = collate_push([inner[i].rec for i in indices], kind, self.device)
                args = (inp.round, inp.players, kind, inp.cand, inp.cand_mask)
                push = models.push.push(*args).cpu().tolist()
                value = models.push.value(*args).cpu().tolist()
                for i, p, v in zip(indices, push, value):
                    answers[i] = (p, v)
            else:
                items = [(inner[i].rec, inner[i].sub) for i in indices]
                inp = collate_choice(kind, items, self.device)
                push = torch.tensor([inner[i].push for i in indices], dtype=torch.float32, device=self.device)
                scores = decision_scores(models, kind, inp, push)
                choice, logp = choose(kind, scores, self.generator, self.greedy)
                for i, c, lp in zip(indices, choice.tolist(), logp.tolist()):
                    answers[i] = (c, lp)
        return answers  # type: ignore[return-value]


class Runner:
    """`n_envs` 個の対局を同時に進める。終わった対局の代わりに、次の対局を始める。

    `next_game(index)` は、index 番目の対局（seed と学ぶ側の席が決まったもの）を返す。None を返すと、
    もう対局を始めない（評価で、決まった数だけ打つとき）。

    `pump` が返す「終わったもの」は、1局だけの対局では終わった Game、東風戦・半荘戦では終わった局
    （`Segment`）である。

    メモリ（長く回しても増えないように）：
    - 終わった東風戦・半荘戦の Game は、`release()` で手番の記録などへの参照を切り、要る結果だけを残す。
    - `keep_ended` が True なら、終わった東風戦・半荘戦の Game を `ended` に集める。学習では貯め続けないよう
      False にする。評価などで1対局ずつ集計するときは、`on_game` に関数を渡す（終わった対局ごとに呼ばれ、
      この関数が受け取るので、`ended` にも `pump` の返り値にも入らない）。`on_game` があるとき `keep_ended`
      の既定は False。

    学習の集め方（`pump(learn_decisions=…)`。設計メモ版158）：
    - この回に学ぶ側が答えた判断（`ChoiceReq`）の数が目安に届いたら、新しい局を始めず、打ちかけの局を打ち終える。
      1回の更新で使う局は、すべて同じ重みで、最初から最後まで打たれる。
    - 東風戦・半荘戦の対局は、局の区切り（今の局でまだ1つも答えていない状態。`OutcomeReq` に答えた直後）に
      来たら、枠から外して `parked`（止めた対局）に移し、次の `pump` の始めに枠へ戻す。
    """

    def __init__(
        self,
        actor: Actor,
        n_envs: int,
        next_game: Callable[[int], Game | None],
        start_index: int = 0,
        keep_ended: bool | None = None,
        on_game: Callable[[Game], None] | None = None,
    ):
        self.actor = actor
        self.n_envs = n_envs
        self.next_game = next_game
        self.index = start_index  # 次に始める対局の番号
        self.on_game = on_game
        self.keep_ended = (on_game is None) if keep_ended is None else keep_ended
        # (対局, ジェネレーター, 待っているお願い, 今の局でまだ答えていないか)。最後の印は、直前に答えたお願いが
        # `OutcomeReq`（局の始まり）なら True、ほかのお願いに答えたら False。
        self.slots: list[tuple[Game, object, object, bool]] = []
        self.parked: list[tuple[Game, object, object, bool]] = []  # 局の区切りで止めた東風戦・半荘戦の対局
        self.last_pump: dict = {"finish_sec": 0.0, "parked": 0, "chosen": 0}  # 直前の学習の pump の記録
        self.ended: list[Game] = []  # 終わった東風戦・半荘戦の Game（1局だけの対局は pump の返り値に入る）
        self.stats = {"decisions": 0, "turns": 0, "games": 0, "seconds": 0.0}

    def _start(self, done: list) -> None:
        while len(self.slots) < self.n_envs:
            game = self.next_game(self.index)
            if game is None:
                return
            self.index += 1
            gen = game.play()
            ended = self._advance(game, gen, None, done, first=True, fresh=True)
            if ended is not None:  # 学ぶ側の判断がないまま終わった対局
                self._finished(ended, done)

    def _advance(self, game: Game, gen, answer, done: list, first: bool = False, fresh: bool = False) -> Game | None:
        """対局を次のお願いまで進める。終わったら対局を返し、続くなら slots に戻す。"""
        try:
            request = next(gen) if first else gen.send(answer)
        except StopIteration:
            self._drain(game, done)
            return game
        self._drain(game, done)
        self.slots.append((game, gen, request, fresh))
        return None

    def _drain(self, game: Game, done: list) -> None:
        """東風戦・半荘戦で、終わった局を受け取る。"""
        for segment in game.outbox:
            done.append(segment)
            self.stats["decisions"] += segment.n_decisions()
            self.stats["turns"] += len(segment.turns)
        game.outbox.clear()

    def _finished(self, game: Game, done: list) -> None:
        if self.on_game is not None:
            self.on_game(game)
        if game.multi:
            game.release()
            if self.keep_ended:
                self.ended.append(game)
        else:
            if self.on_game is None:
                done.append(game)
            self.stats["decisions"] += game.n_decisions()
            self.stats["turns"] += len(game.turns)
        self.stats["games"] += 1

    def pump(
        self,
        finished_target: int | None = None,
        decisions_target: int | None = None,
        learn_decisions: int | None = None,
    ) -> list:
        """お願いを1回ずつまとめて答えるのを繰り返し、終わった対局を集める。

        `decisions_target` に達する（終わった対局の判断の合計）か、対局がなくなったら返す。
        `learn_decisions` を渡すと学習の集め方になる（`_pump_learn`。ほかの2つの引数は使わない）。"""
        if learn_decisions is not None:
            return self._pump_learn(learn_decisions)
        start = time.time()
        done: list = []
        self._start(done)
        while self.slots:
            slots, self.slots = self.slots, []
            answers = self.actor.answer([r for _, _, r, _ in slots])
            for (game, gen, req, _), answer in zip(slots, answers):
                ended = self._advance(game, gen, answer, done, fresh=isinstance(req, OutcomeReq))
                if ended is not None:
                    self._finished(ended, done)
            if decisions_target is not None and sum(g.n_decisions() for g in done) >= decisions_target:
                break
            if finished_target is not None and len(done) >= finished_target:
                break
            self._start(done)
        self.stats["seconds"] += time.time() - start
        return done

    def _park(self) -> int:
        """打ち終える段階で、局の区切りにいる東風戦・半荘戦の対局を枠から外す。外した数を返す。

        条件：今の局でまだ何にも答えていない（印が True）、かつ、待っているお願いが `OutcomeReq` ではない
        （`OutcomeReq` は答えてから止める。答えると、前の局の `Segment` が出る）。1局だけの対局は止めない。
        """
        keep = []
        for slot in self.slots:
            game, _, req, fresh = slot
            if game.multi and fresh and not isinstance(req, OutcomeReq):
                self.parked.append(slot)
            else:
                keep.append(slot)
        moved = len(self.slots) - len(keep)
        self.slots = keep
        return moved

    def _pump_learn(self, learn_decisions: int) -> list:
        """学習用：この回に答えた学ぶ側の判断（`ChoiceReq`。`PastReq` は数えない）が目安に届いたら、新しい局を
        始めず、打ちかけの局を打ち終える。東風戦・半荘戦は、局の区切りで止める（`parked`）。

        返り値は、この回に終わった Game（1局だけ）と Segment（東風戦・半荘戦）。返った後、枠は空。"""
        start = time.time()
        done: list = []
        assert not self.slots, "学習の pump の前に、枠は空のはず"
        self.slots, self.parked = self.parked, []  # 止めた対局を戻す
        self._start(done)
        chosen = 0
        finishing = False
        finish_start = start
        while self.slots:
            slots, self.slots = self.slots, []
            answers = self.actor.answer([r for _, _, r, _ in slots])
            for (game, gen, req, _), answer in zip(slots, answers):
                if isinstance(req, ChoiceReq):
                    chosen += 1
                ended = self._advance(game, gen, answer, done, fresh=isinstance(req, OutcomeReq))
                if ended is not None:
                    self._finished(ended, done)
            if not finishing and chosen >= learn_decisions:
                finishing = True
                finish_start = time.time()
            if finishing:
                self._park()
            else:
                self._start(done)
        now = time.time()
        self.stats["seconds"] += now - start
        self.last_pump = {
            "finish_sec": now - finish_start if finishing else 0.0,
            "parked": len(self.parked),
            "chosen": chosen,
        }
        return done

    def discard_parked(self) -> int:
        """止めた対局を捨てる（保存せずに止めるとき）。捨てた数を返す。"""
        n = len(self.parked)
        self.parked = []
        return n


def make_game_factory(
    cfg,
    normalizer: Normalizer,
    seed_base: int,
    total: int | None = None,
    weights: tuple[float, float, float] | None = None,
    need_outcome: bool = False,
    use_past: bool = False,
    keep_turns: bool = True,
    keep_samples: bool = True,
):
    """index 番目の対局：seed は `seed_base + index`、学ぶ側の席は index を4で割った余り。

    対局の長さ：`weights`（1局だけ・東風戦・半荘戦の割合）があれば、index ごとに決まった乱数でその割合で選ぶ。
    なければ、設定の `game_mode` の1つの長さ（段階1）。`use_past` なら、相手の席ごとに確率
    `cfg.past_self_prob` で、過去の自分が座る。
    """
    modes = ("4p-single", "4p-east", "4p-half")
    probs = None
    if weights is not None:
        probs = np.array(weights, dtype=np.float64)
        probs = probs / probs.sum()

    def factory(index: int) -> Game | None:
        if total is not None and index >= total:
            return None
        rng = np.random.default_rng([seed_base, index])
        mode = modes[int(rng.choice(3, p=probs))] if probs is not None else cfg.game_mode
        learner = index % 4
        past = tuple(s for s in range(4) if s != learner and rng.random() < cfg.past_self_prob) if use_past else ()
        return Game(
            seed_base + index, learner, normalizer, mode, cfg.rule, need_outcome, past, keep_turns, keep_samples
        )

    return factory
