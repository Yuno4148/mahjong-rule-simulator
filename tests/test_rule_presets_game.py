"""Every rule preset plays a complete hanchan from Python."""

import random

import pytest

import riichienv.convert as cvt
from riichienv import ActionType, GameRule, RiichiEnv

PRESETS = GameRule.preset_names()
PROFESSIONAL = ["renmei", "saikouisen", "kyoukai", "wrc"]
CALLS = (ActionType.PON, ActionType.CHI, ActionType.DAIMINKAN, ActionType.ANKAN, ActionType.KAKAN)


def choose(legals, rng):
    """Win when possible, often riichi and call, otherwise discard at random."""
    for kind in (ActionType.TSUMO, ActionType.RON):
        for a in legals:
            if a.action_type == kind:
                return a
    riichi = [a for a in legals if a.action_type == ActionType.RIICHI]
    if riichi and rng.random() < 0.7:
        return riichi[0]
    calls = [a for a in legals if a.action_type in CALLS]
    if calls and rng.random() < 0.3:
        return rng.choice(calls)
    for a in legals:
        if a.action_type == ActionType.PASS:
            return a
    discards = [a for a in legals if a.action_type == ActionType.DISCARD]
    return rng.choice(discards or legals)


def play(rule, seed, game_mode="4p-half", skip_mjai_logging=True):
    env = RiichiEnv(game_mode=game_mode, seed=seed, rule=rule, skip_mjai_logging=skip_mjai_logging)
    obs = env.reset()
    rng = random.Random(seed)
    for _ in range(50000):
        if env.done():
            break
        actions = {pid: choose(o.legal_actions(), rng) for pid, o in obs.items() if o.legal_actions()}
        obs = env.step(actions)
    assert env.done()
    return env


def expected_points(scores, rule):
    """(score - return score) / 1000 + rank points, computed independently of the engine."""
    if rule.floating_uma is not None:
        uma = rule.floating_uma[sum(s >= rule.starting_score for s in scores)]
    else:
        uma = rule.uma
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    rank_points = [0.0] * 4
    pos = 0
    while pos < 4:
        end = pos + 1
        if rule.uma_tie_split:
            while end < 4 and scores[order[end]] == scores[order[pos]]:
                end += 1
        share = sum(uma[pos:end]) / (end - pos)
        for seat in order[pos:end]:
            rank_points[seat] = share
        pos = end
    return [(s - rule.return_score) / 1000 + r for s, r in zip(scores, rank_points)]


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_preset_plays_hanchan_to_the_end(name, seed):
    rule = GameRule.preset(name)
    env = play(name, seed)
    assert env.rule == rule
    scores = env.scores()
    assert sum(scores) + env.riichi_sticks * 1000 == 4 * rule.starting_score
    assert env.points() == pytest.approx(expected_points(scores, rule))
    assert sorted(env.ranks())[0] == 1
    if name in PROFESSIONAL:
        # No tobi, no west round, no agari-yame: always to the end of South 4.
        assert (env.round_wind, env.oya) == (1, 3)
    else:
        assert env.riichi_sticks == 0


@pytest.mark.parametrize("name", PRESETS)
def test_preset_mjai_log(name):
    rule = GameRule.preset(name)
    env = play(GameRule.preset(name), 7, skip_mjai_logging=False)
    log = env.mjai_log
    assert log[0]["type"] == "start_game"
    assert log[-1]["type"] == "end_game"
    first = next(e for e in log if e["type"] == "start_kyoku")
    assert first["scores"] == [rule.starting_score] * 4
    if name in PROFESSIONAL:
        assert all(e["reason"] == "exhaustive_draw" for e in log if e["type"] == "ryukyoku")
    if name == "renmei":
        assert not any(e["type"] == "dora" for e in log)


def test_tonpuusen_with_preset():
    env = play("wrc", 5, game_mode="4p-east")
    assert (env.round_wind, env.oya) == (0, 3)


def test_custom_rule_from_json_file(tmp_path):
    rule = GameRule.preset("kyoukai")
    rule.aka_dora = True
    rule.uma = [20, 10, -10, -20]
    path = tmp_path / "my_rule.json"
    rule.save(path)

    env = play(GameRule.load(path), 11)
    assert env.rule == rule
    assert env.points() == pytest.approx(expected_points(env.scores(), rule))


def test_rule_name_aliases_and_default():
    assert RiichiEnv(game_mode="4p-red-half", seed=1).rule == GameRule.default_tenhou()
    assert RiichiEnv(game_mode="4p-half", seed=1, rule="mjsoul").rule == GameRule.default_mjsoul()
    with pytest.raises(ValueError, match="unknown rule preset"):
        RiichiEnv(seed=1, rule="nonexistent")


RED_NOTATION = ("5mr", "5pr", "5sr")


@pytest.mark.parametrize("name", PRESETS)
def test_red_fives_appear_only_with_red_fives(name):
    """Without red fives no red five shows up in logs, actions, features or text."""
    rule = GameRule.preset(name)
    env = RiichiEnv(game_mode="4p-half", seed=3, rule=rule)
    obs = env.reset()
    rng = random.Random(3)
    red_seen = False
    while not env.done():
        for o in obs.values():
            assert o.red_fives == rule.aka_dora
            red_channel = memoryview(o.encode()).cast("f")[4 * 34 : 5 * 34]
            texts = [a.to_mjai(o.red_fives) for a in o.legal_actions()]
            texts += o.new_events()
            texts += cvt.tid_to_mjai_list(o.hand, o.red_fives)
            shows_red = any(r in t for t in texts for r in RED_NOTATION) or any(red_channel)
            assert rule.aka_dora or not shows_red
            red_seen |= shows_red
        actions = {pid: choose(o.legal_actions(), rng) for pid, o in obs.items() if o.legal_actions()}
        obs = env.step(actions)
    log_text = [str(e) for e in env.mjai_log]
    assert rule.aka_dora or not any(r in t for t in log_text for r in RED_NOTATION)
    assert red_seen == rule.aka_dora
