"""多くの対局を同時に進め、学ぶ側の判断を待つ対局をまとめてモデルに通す。"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable

import torch

from .batching import choose, collate_choice, collate_push, decision_scores
from .features import Normalizer
from .game import Game, PushReq
from .models import AiModels


class Actor:
    """お願い（`PushReq`・`ChoiceReq`）をまとめて、モデルで答える。"""

    def __init__(self, models: AiModels, device, generator: torch.Generator | None, greedy: bool):
        self.models = models
        self.device = device
        self.generator = generator
        self.greedy = greedy

    @torch.no_grad()
    def answer(self, requests: list) -> list[tuple]:
        answers: list[tuple | None] = [None] * len(requests)
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i, r in enumerate(requests):
            groups[("push", r.cand) if isinstance(r, PushReq) else ("choice", r.kind)].append(i)
        for (what, kind), indices in groups.items():
            if what == "push":
                inp = collate_push([requests[i].rec for i in indices], kind, self.device)
                args = (inp.round, inp.players, kind, inp.cand, inp.cand_mask)
                push = self.models.push.push(*args).cpu().tolist()
                value = self.models.push.value(*args).cpu().tolist()
                for i, p, v in zip(indices, push, value):
                    answers[i] = (p, v)
            else:
                items = [(requests[i].rec, requests[i].sub) for i in indices]
                inp = collate_choice(kind, items, self.device)
                push = torch.tensor([requests[i].push for i in indices], dtype=torch.float32, device=self.device)
                scores = decision_scores(self.models, kind, inp, push)
                choice, logp = choose(kind, scores, self.generator, self.greedy)
                for i, c, lp in zip(indices, choice.tolist(), logp.tolist()):
                    answers[i] = (c, lp)
        return answers  # type: ignore[return-value]


class Runner:
    """`n_envs` 個の対局を同時に進める。終わった対局の代わりに、次の対局を始める。

    `next_game(index)` は、index 番目の対局（seed と学ぶ側の席が決まったもの）を返す。None を返すと、
    もう対局を始めない（評価で、決まった数だけ打つとき）。
    """

    def __init__(self, actor: Actor, n_envs: int, next_game: Callable[[int], Game | None], start_index: int = 0):
        self.actor = actor
        self.n_envs = n_envs
        self.next_game = next_game
        self.index = start_index  # 次に始める対局の番号
        self.slots: list[tuple[Game, object, object]] = []  # (対局, ジェネレーター, 待っているお願い)
        self.stats = {"decisions": 0, "turns": 0, "games": 0, "seconds": 0.0}

    def _start(self, done: list[Game]) -> None:
        while len(self.slots) < self.n_envs:
            game = self.next_game(self.index)
            if game is None:
                return
            self.index += 1
            gen = game.play()
            ended = self._advance(game, gen, None, first=True)
            if ended is not None:  # 学ぶ側の判断がないまま終わった対局
                self._finished(ended, done)

    def _advance(self, game: Game, gen, answer, first: bool = False) -> Game | None:
        """対局を次のお願いまで進める。終わったら対局を返し、続くなら slots に戻す。"""
        try:
            request = next(gen) if first else gen.send(answer)
        except StopIteration:
            return game
        self.slots.append((game, gen, request))
        return None

    def _finished(self, game: Game, done: list[Game]) -> None:
        done.append(game)
        self.stats["decisions"] += game.n_decisions()
        self.stats["turns"] += len(game.turns)
        self.stats["games"] += 1

    def pump(self, finished_target: int | None = None, decisions_target: int | None = None) -> list[Game]:
        """お願いを1回ずつまとめて答えるのを繰り返し、終わった対局を集める。

        `decisions_target` に達する（終わった対局の判断の合計）か、対局がなくなったら返す。"""
        start = time.time()
        done: list[Game] = []
        self._start(done)
        while self.slots:
            slots, self.slots = self.slots, []
            answers = self.actor.answer([r for _, _, r in slots])
            for (game, gen, _), answer in zip(slots, answers):
                ended = self._advance(game, gen, answer)
                if ended is not None:
                    self._finished(ended, done)
            if decisions_target is not None and sum(g.n_decisions() for g in done) >= decisions_target:
                break
            if finished_target is not None and len(done) >= finished_target:
                break
            self._start(done)
        self.stats["seconds"] += time.time() - start
        return done


def make_game_factory(cfg, normalizer: Normalizer, seed_base: int, total: int | None = None):
    """index 番目の対局：seed は `seed_base + index`、学ぶ側の席は index を4で割った余り。"""

    def factory(index: int) -> Game | None:
        if total is not None and index >= total:
            return None
        return Game(seed_base + index, index % 4, normalizer, cfg.game_mode, cfg.rule)

    return factory
