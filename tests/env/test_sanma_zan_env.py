"""ザンルールの対局を Python から打つ（docs/sanma_zan_design.md 6章の区切り6）。"""

import random

import pytest

from riichienv import ActionType, RiichiEnv, SanmaRule, WallKind


def zan_rule() -> SanmaRule:
    # 流しの扱いは決まっていない（ルール表15章）。試験が値を渡す（設計書 7.2）。
    return SanmaRule(
        preset="zan",
        nagashi_dealer_renchan=False,
        nagashi_honba_increases=True,
        nagashi_takes_sticks=False,
        nagashi_tenpai_payments=True,
        nagashi_adds_honba=False,
    )


def play(seed: int) -> RiichiEnv:
    rng = random.Random(seed)
    env = RiichiEnv(game_mode="3p-red-half", seed=seed, rule=zan_rule())
    obs = env.reset()
    for _ in range(100_000):
        if env.done():
            break
        actions = {}
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            assert o.zan and len(o.mask()) == 92
            pref = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON, ActionType.RIICHI)]
            actions[pid] = rng.choice(pref) if pref and rng.random() < 0.7 else rng.choice(legal)
        obs = env.step(actions)
        assert sum(env.scores()) + env.riichi_sticks * 1000 == 150_000
    assert env.done()
    return env


def test_random_zan_games_finish_with_chips():
    for seed in range(40):
        env = play(seed)
        chips = env.chips()
        assert sum(chips) == 0
        assert env.points() == [float(c) for c in chips]
        assert sorted(env.ranks()) == [1, 2, 3]


def test_zan_env_starts_with_the_rule_values():
    env = RiichiEnv(game_mode="3p-red-half", seed=1, rule=zan_rule())
    obs = env.reset()
    assert env.scores() == [50_000] * 3
    assert env.action_space_size == 92
    assert env.sanma_rule.starting_score == 50_000
    o = obs[0]
    assert o.zan_stage == "play" and o.chips == [0, 0, 0]


def test_zan_env_raises_on_a_missing_action():
    env = RiichiEnv(game_mode="3p-red-half", seed=1, rule=zan_rule())
    env.reset()
    with pytest.raises(ValueError):
        env.step({})


def test_zan_preset_name_and_four_player_refusal():
    env = RiichiEnv(game_mode="3p-red-half", seed=1, rule="zan")
    assert env.sanma_rule.wall == WallKind.Zan
    with pytest.raises(ValueError):
        RiichiEnv(game_mode="4p-red-half", rule=SanmaRule(preset="zan"))
