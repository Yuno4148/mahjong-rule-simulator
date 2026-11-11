"""The phase-1 AI tokens can be taken from Python at every decision."""

import array
import functools
import random

import pytest

from riichienv import ActionType, GameRule, Phase, RiichiEnv

from .env.helper import helper_setup_env

DIMS = {"round": 49, "player": 17, "discard": 239, "call": 282, "kan": 224}
CALLS = {ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN}
KANS = {ActionType.ANKAN, ActionType.KAKAN}


def floats(data: bytes) -> array.array:
    values = array.array("f")
    values.frombytes(data)
    return values


def same(a, b) -> bool:
    return (a.action_type, a.tile, sorted(a.consume_tiles)) == (b.action_type, b.tile, sorted(b.consume_tiles))


def check_tokens(env, obs):
    """The tokens have the widths of the design, and every candidate is a legal action."""
    tokens = env.ai_tokens(obs)
    assert tokens["dims"] == DIMS
    assert len(floats(tokens["round"])) == DIMS["round"]
    players = floats(tokens["players"])
    assert len(players) == 4 * DIMS["player"]
    # Each row starts with the score; the next four are the seat relation: self, shimocha, toimen, kamicha.
    for row in range(4):
        relation = list(players[row * DIMS["player"] + 1 : row * DIMS["player"] + 5])
        assert relation == [1.0 if i == row else 0.0 for i in range(4)], (row, relation)
    legal = obs.legal_actions()
    for kind in ("discard", "call", "kan"):
        actions = tokens[f"{kind}_actions"]
        assert len(floats(tokens[f"{kind}_tokens"])) == len(actions) * DIMS[kind]
        for action in actions:
            assert any(same(action, other) for other in legal), (kind, action)
    assert len(tokens["discard_tsumogiri"]) == len(tokens["discard_actions"])
    assert len(tokens["call_discards"]) == len(tokens["call_actions"])

    kinds = {a.action_type for a in legal}
    assert bool(tokens["discard_actions"]) == (ActionType.DISCARD in kinds)
    assert bool(tokens["kan_actions"]) == bool(kinds & KANS)
    # The calls come with the pass, which is the last candidate.
    assert bool(tokens["call_actions"]) == bool(kinds & CALLS)
    if tokens["call_actions"]:
        assert tokens["call_actions"][-1].action_type == ActionType.PASS
        assert tokens["call_discards"][-1] is None
    # The tile to discard after a call is in the hand left once the called tiles are used.
    for action, discard in zip(tokens["call_actions"], tokens["call_discards"]):
        if discard is None:
            continue
        rest = list(obs.hands[obs.player_id])
        for tile in action.consume_tiles:
            rest.remove(tile)
        assert discard in rest, (action, discard)
    return tokens


def choose(legals, rng):
    """Win when possible, often riichi and call, otherwise discard at random."""
    for kind in (ActionType.TSUMO, ActionType.RON):
        for a in legals:
            if a.action_type == kind:
                return a
    riichi = [a for a in legals if a.action_type == ActionType.RIICHI]
    if riichi and rng.random() < 0.7:
        return riichi[0]
    calls = [a for a in legals if a.action_type in CALLS | KANS]
    if calls and rng.random() < 0.3:
        return rng.choice(calls)
    for a in legals:
        if a.action_type == ActionType.PASS:
            return a
    discards = [a for a in legals if a.action_type == ActionType.DISCARD]
    return rng.choice(discards or legals)


@functools.cache
def play_games(preset):
    """Play two games of the preset, check the tokens at every decision, and count the decisions with candidates."""
    seen = {"discard": 0, "call": 0, "kan": 0}
    for seed in (1, 2):
        env = RiichiEnv(game_mode="4p-half", seed=seed, rule=preset, skip_mjai_logging=True)
        obs = env.reset()
        rng = random.Random(seed)
        for _ in range(50000):
            if env.done():
                break
            actions = {}
            for pid, o in obs.items():
                legal = o.legal_actions()
                if not legal:
                    continue
                tokens = check_tokens(env, o)
                for kind in seen:
                    seen[kind] += bool(tokens[f"{kind}_actions"])
                actions[pid] = choose(legal, rng)
            obs = env.step(actions)
        assert env.done()
    return seen


@pytest.mark.slow
@pytest.mark.parametrize("preset", GameRule.preset_names())
def test_tokens_at_every_decision_of_a_game(preset):
    seen = play_games(preset)
    # The games went through discards and calls.
    assert seen["discard"] > 0
    assert seen["call"] > 0


def test_kan_candidates_appear_in_the_games():
    # Not every preset gets a kan chance in these two games (some never do), so count over all of them.
    assert sum(play_games(preset)["kan"] for preset in GameRule.preset_names()) > 0


def test_discard_candidates_of_a_set_hand():
    # 123456789m 11p 5p 赤5p + the drawn 9s: 1p is one cut, the two 5p are two, 9s is a tsumogiri.
    # P0 has discarded once already: the dealer's first discard of a round is always a tedashi.
    env = helper_setup_env(
        hands=[[0, 4, 8, 12, 17, 20, 24, 28, 32, 36, 37, 53, 52], None, None, None],
        current_player=0,
        active_players=[0],
        phase=Phase.WaitAct,
        drawn_tile=104,
        discards=[[108], [], [], []],
    )
    assert env.rule.aka_dora
    tokens = check_tokens(env, env.get_observation(0))
    assert len(tokens["discard_actions"]) == 13
    tsumogiri = [a.tile for a, t in zip(tokens["discard_actions"], tokens["discard_tsumogiri"]) if t]
    assert tsumogiri == [104]
    discard = floats(tokens["discard_tokens"])
    nine_sou = [a.tile for a in tokens["discard_actions"]].index(104)
    row = discard[nine_sou * DIMS["discard"] : (nine_sou + 1) * DIMS["discard"]]
    # The tile kind (9s is 26) and the tsumogiri flag.
    assert row[26] == 1.0
    assert row[34] == 1.0


def test_three_player_games_are_refused():
    four = RiichiEnv(game_mode="4p-half", seed=1)
    obs = next(iter(four.reset().values()))
    three = RiichiEnv(game_mode="3p-red-half", seed=1)
    three.reset()
    with pytest.raises(ValueError):
        three.ai_tokens(obs)
