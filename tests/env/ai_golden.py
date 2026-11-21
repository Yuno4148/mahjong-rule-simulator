"""四人打ちの対局AIの入力が、変わっていないことの記録（docs/sanma_zan_ai_design.md 6.3）。

ザンルールの対局AI（区切り7）で、AIの中身を席の数で動くように直す。その前と後で、四人打ちの入力（トークン、
入力、川、形、状況、本当の手牌、全ツッパの行動）が1つも違わないことを確かめるため、決まった打ち手で四人打ちを
打たせ、すべての場面の値の SHA-256 を、対局ごとに記録する。

    python tests/env/ai_golden.py            # 記録を作り直す（四人打ちの入力を変えるつもりの時だけ）
"""

from __future__ import annotations

import hashlib
import json
import random

from riichienv import ActionType, RiichiEnv

MODES = ("4p-red-single", "4p-red-east", "4p-red-half")
RULES = ("tenhou", "renmei")
SEEDS = 2
PATH = __file__.replace("ai_golden.py", "data/ai_golden.json")
EAGER = {
    ActionType.TSUMO: 0.95,
    ActionType.RON: 0.95,
    ActionType.RIICHI: 0.7,
    ActionType.ANKAN: 0.5,
    ActionType.KAKAN: 0.5,
    ActionType.DAIMINKAN: 0.3,
    ActionType.PON: 0.3,
    ActionType.CHI: 0.2,
}


def _canon(value):
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


def play(mode: str, rule: str, seed: int) -> dict:
    env = RiichiEnv(game_mode=mode, seed=seed + 1000 * MODES.index(mode), rule=rule)
    obs = env.reset()
    rng = random.Random(seed * 31 + 7)
    digest = hashlib.sha256()
    scenes = 0
    while not env.done():
        digest.update(json.dumps(_canon(env.ai_conditions_now()), sort_keys=True).encode())
        digest.update(json.dumps(_canon(env.ai_truth(True)), sort_keys=True).encode())
        actions = {}
        for pid in sorted(obs):
            o = obs[pid]
            legal = o.legal_actions()
            if not legal:
                continue
            for part in (env.ai_tokens(o), env.ai_river(o), env.ai_inputs(o), env.ai_shape(o)):
                digest.update(json.dumps(_canon(part), sort_keys=True).encode())
            digest.update(repr(env.zentsuppa_action(o)).encode())
            scenes += 1
            pick = None
            for a in legal:
                p = EAGER.get(a.action_type)
                if p is not None and rng.random() < p:
                    pick = a
                    break
            actions[pid] = pick or legal[rng.randrange(len(legal))]
        obs = env.step(actions)
    return {"sha256": digest.hexdigest(), "scenes": scenes}


def all_games():
    for mode in MODES:
        for rule in RULES:
            for seed in range(SEEDS):
                yield mode, rule, seed


def key(mode: str, rule: str, seed: int) -> str:
    return f"{mode}|{rule}|{seed}"


if __name__ == "__main__":
    import os

    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    data = {key(*g): play(*g) for g in all_games()}
    with open(PATH, "w") as f:
        json.dump(data, f, sort_keys=True, indent=0)
    print(len(data), "対局を", PATH, "に書いた")
