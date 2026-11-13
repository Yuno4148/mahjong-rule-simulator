"""The river information processor can be taken from Python at every decision."""

import functools
import hashlib

import numpy as np
import pytest

from riichienv import GameRule, RiichiEnv

MAX = np.array([32, 16, 16, 6, 4])


def table(river: dict, name: str) -> np.ndarray:
    return np.frombuffer(river[name], dtype="u1").reshape(river["shapes"][name])


def round_dahai(env) -> list[dict]:
    """The discards of the current round in the game's mjai record."""
    log = env.mjai_log
    start = max(i for i, e in enumerate(log) if e["type"] == "start_kyoku")
    return [e for e in log[start:] if e["type"] == "dahai"]


def check(env, pid, obs, tokens, digest):
    river = env.ai_river(obs)
    shapes = river["shapes"]
    for name, shape in shapes.items():
        assert len(river[name]) == int(np.prod(shape)), name
    assert shapes["danger"] == (34, 3, 5) and shapes["visible"] == (34, 5)
    assert shapes["hard_shape"] == (3, 34) and shapes["harai"] == (3, 34, 23)
    # Candidates come in the order of ai_tokens.
    for kind in ("discard", "call", "kan"):
        assert shapes[f"{kind}_safe"] == (len(tokens[f"{kind}_actions"]), 4), kind
    safe = table(river, "discard_safe")
    assert (safe <= 13).all() and (safe[:, :3] >= safe[:, 3:]).all()
    # The danger is the one in the discard tokens (the last 15 values, divided by the largest counts).
    danger = table(river, "danger")
    discard = np.frombuffer(tokens["discard_tokens"], dtype="<f4").reshape(-1, 239)
    for action, row in zip(tokens["discard_actions"], discard):
        expected = (danger[action.tile // 4] / MAX).reshape(-1)
        assert np.allclose(row[-15:], expected), action
    # The tsumogiri flags are the game's record, for every discard of the round.
    dahai = round_dahai(env)
    seats = table(river, "river_seats")
    assert len(seats) == len(dahai)
    assert list(seats) == [e["actor"] for e in dahai]
    assert [bool(t) for t in table(river, "river_tsumogiri")] == [e["tsumogiri"] for e in dahai]
    for seat in range(4):
        assert obs.tsumogiri_flags[seat] == [e["tsumogiri"] for e in dahai if e["actor"] == seat]
    digest.update(b"".join(river[k] for k in sorted(shapes)))
    return river


@functools.cache
def play(seed, preset="tenhou"):
    """Four machines play one east game. The river tables of every seat are checked at every decision."""
    env = RiichiEnv(game_mode="4p-east", seed=seed, rule=preset)
    obs = env.reset()
    digest = hashlib.sha256()
    decisions = 0
    found = {"harai": 0, "hard_shape": 0}
    for _ in range(50000):
        if env.done():
            break
        actions = {}
        for pid, o in sorted(obs.items()):
            legal = o.legal_actions()
            if not legal:
                continue
            tokens = env.ai_tokens(o)
            river = check(env, pid, o, tokens, digest)
            # What a discard looked like when it was made is the same in every seat's view.
            others = [env.ai_river(other) for other in env.get_observations([0, 1, 2, 3]).values()]
            for other in others:
                for name in ("river_seats", "river_tiles", "river_tsumogiri", "river_danger"):
                    assert other[name] == river[name], name
            decisions += 1
            for name in found:
                found[name] += bool(table(river, name).any())
            actions[pid] = env.zentsuppa_action(o)
        obs = env.step(actions)
    assert env.done()
    return decisions, digest.hexdigest(), found


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_river_tables_at_every_decision_of_a_game(seed):
    decisions, _, found = play(seed)
    assert decisions > 100
    # Riichi and harai happen in the games, so the tables are not all zeros.
    assert found["harai"] > 0 and found["hard_shape"] > 0


def test_same_seed_gives_the_same_tables():
    first = play(1)
    play.cache_clear()
    assert play(1) == first
    assert play(2)[1] != first[1]


def test_three_player_games_are_refused():
    four = RiichiEnv(game_mode="4p-half", seed=1)
    obs = next(iter(four.reset().values()))
    three = RiichiEnv(game_mode="3p-red-half", seed=1)
    three.reset()
    with pytest.raises(ValueError):
        three.ai_river(obs)


def test_presets_play_with_the_tables():
    # The rules with and without same-go-around furiten, red fives and so on all give valid tables.
    for preset in GameRule.preset_names():
        assert play(4, preset)[0] > 50
