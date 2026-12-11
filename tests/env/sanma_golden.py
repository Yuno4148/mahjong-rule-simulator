"""いまの三人打ちの動きを、決まった打ち手で最後まで打たせて、記録にする（三人打ちのルールの項目化で、いまの動きが
変わっていないことを確かめるため。docs/sanma_zan_design.md 6章）。

打ち手は4つ。どれも、乱数の種で決まる。
- `uniform`：選べる行動から、同じ確率で選ぶ。
- `eager`：アガリ・リーチ・抜きドラ・カン・ポンを、選べるときは高い確率で選ぶ。
- `push`：`eager` と同じ選び方に加えて、打牌は、切った後の向聴数がいちばん小さい牌から選ぶ（アガリ・リーチ・
  ダブロン・積み棒のある対局にする）。
- `call`：アガリ・ポン・カンをいつも選び、北を抜かず、打牌は向聴数が小さい牌のうち字牌以外を選ぶ（字牌の刻子・
  役満・パオ、北を持った手のある対局にする）。

対局の長さごとに、別の種の範囲を使う（1局の対局が、東風戦の最初の局と同じにならないように）。

記録は、対局ごとに、本体の記録（mjai）の全部の SHA-256、アガリごとの役と点数の動き（`win_log`）、流局のテンパイ
（`draw_log`）、最後の点数・順位・成績である。翻と符は記録していない（局の途中のアガリの翻と符は、次の局を
始めると消えるため）。点数の動きが変わらない翻・符の変化（満貫より上など）は、この記録では分からない。

    python tests/env/sanma_golden.py            # 記録を作り直す（いまの動きを変えるつもりの時だけ）
"""

from __future__ import annotations

import hashlib
import json
import random

from riichienv import ActionType, RiichiEnv, calculate_shanten_3p

MODES = ("3p-red-single", "3p-red-east", "3p-red-half")
RULES = ("tenhou", "mjsoul")
POLICIES = ("uniform", "eager", "push", "call")
CALL = (ActionType.TSUMO, ActionType.RON, ActionType.PON, ActionType.DAIMINKAN, ActionType.ANKAN, ActionType.KAKAN)
EAGER = {
    ActionType.TSUMO: 0.95,
    ActionType.RON: 0.95,
    ActionType.RIICHI: 0.8,
    ActionType.KITA: 0.8,
    ActionType.ANKAN: 0.6,
    ActionType.KAKAN: 0.6,
    ActionType.DAIMINKAN: 0.5,
    ActionType.PON: 0.4,
    ActionType.KYUSHU_KYUHAI: 0.3,
}


def _min_shanten(discards, hand, avoid_honors: bool):
    best, picks = None, []
    for a in discards:
        rest = list(hand)
        rest.remove(a.tile)
        n = calculate_shanten_3p(rest)
        if avoid_honors and a.tile // 4 >= 27:
            n += 10
        if best is None or n < best:
            best, picks = n, [a]
        elif n == best:
            picks.append(a)
    return picks


def choose(legal, rng: random.Random, policy: str, hand):
    if policy == "call":
        for kind in CALL:
            for action in legal:
                if action.action_type == kind:
                    return action
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discards:
            picks = _min_shanten(discards, hand, True)
            return picks[rng.randrange(len(picks))]
        rest = [a for a in legal if a.action_type != ActionType.KITA]
        return (rest or legal)[rng.randrange(len(rest or legal))]
    if policy in ("eager", "push"):
        for action in legal:
            p = EAGER.get(action.action_type)
            if p is not None and rng.random() < p:
                return action
    if policy == "push":
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        if discards:
            picks = _min_shanten(discards, hand, False)
            return picks[rng.randrange(len(picks))]
    return legal[rng.randrange(len(legal))]


def play(mode: str, rule: str, policy: str, seed: int) -> dict:
    env = RiichiEnv(game_mode=mode, seed=seed + 100000 * MODES.index(mode), rule=rule)
    obs = env.reset()
    rng = random.Random(seed * 7919 + 13)
    steps = 0
    while not env.done():
        actions = {}
        for pid in sorted(obs):
            legal = obs[pid].legal_actions()
            if legal:
                actions[pid] = choose(legal, rng, policy, obs[pid].hand)
        obs = env.step(actions)
        steps += 1
        if steps > 50000:
            raise RuntimeError("対局が終わらない")
    log = env.mjai_log
    text = json.dumps(log, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "log_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "events": len(log),
        "scores": [int(v) for v in env.scores()],
        "ranks": [int(v) for v in env.ranks()],
        "points": [float(v) for v in env.points()],
        "wins": [[int(seat), [int(y) for y in yaku], [int(d) for d in deltas]] for seat, yaku, deltas in env.win_log],
        "draws": [[bool(v) for v in d] for d in env.draw_log],
        "log": log,
    }


def key(mode: str, rule: str, policy: str, seed: int) -> str:
    return f"{mode}|{rule}|{policy}|{seed}"


def all_games(seeds: int):
    for mode in MODES:
        for rule in RULES:
            for policy in POLICIES:
                for seed in range(seeds):
                    yield mode, rule, policy, seed


SEEDS = 30
PATH = __file__.replace("sanma_golden.py", "data/sanma_golden.json")


def record(seeds: int = SEEDS) -> dict:
    out = {}
    for mode, rule, policy, seed in all_games(seeds):
        game = play(mode, rule, policy, seed)
        del game["log"]
        out[key(mode, rule, policy, seed)] = game
    return out


if __name__ == "__main__":
    import os

    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    data = record()
    with open(PATH, "w") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=0)
    print(len(data), "対局を", PATH, "に書いた")
