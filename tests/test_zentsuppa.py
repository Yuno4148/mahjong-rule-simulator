"""The zentsuppa machine (a fixed-rule opponent for AI training) plays whole games legally."""

import json

import pytest

from riichienv import ActionType, GameRule, RiichiEnv


def same(a, b) -> bool:
    return (a.action_type, a.tile, sorted(a.consume_tiles)) == (b.action_type, b.tile, sorted(b.consume_tiles))


def play(preset, seed):
    """Four machines play one hanchan. Every chosen action is one of the legal actions."""
    env = RiichiEnv(game_mode="4p-half", seed=seed, rule=preset)
    obs = env.reset()
    for _ in range(50000):
        if env.done():
            break
        actions = {}
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            action = env.zentsuppa_action(o)
            assert any(same(action, other) for other in legal), (pid, action)
            # It never gives up on the nine kinds of terminals.
            assert action.action_type != ActionType.KYUSHU_KYUHAI
            actions[pid] = action
        obs = env.step(actions)
    assert env.done()
    return env


@pytest.mark.parametrize("preset", GameRule.preset_names())
def test_plays_a_whole_game_with_legal_actions(preset):
    env = play(preset, seed=1)
    events = [e["type"] for e in env.mjai_log]
    assert events.count("start_kyoku") > 0
    # Everyone pushes: the rounds end in wins far more often than in draws.
    assert events.count("hora") > 0


def test_same_seed_gives_the_same_record():
    first = play("tenhou", seed=5)
    second = play("tenhou", seed=5)
    assert json.dumps(first.mjai_log) == json.dumps(second.mjai_log)
    other = play("tenhou", seed=6)
    assert json.dumps(first.mjai_log) != json.dumps(other.mjai_log)


def test_three_player_games_are_refused():
    four = RiichiEnv(game_mode="4p-half", seed=1)
    obs = next(iter(four.reset().values()))
    three = RiichiEnv(game_mode="3p-red-half", seed=1)
    three.reset()
    with pytest.raises(ValueError):
        three.zentsuppa_action(obs)
