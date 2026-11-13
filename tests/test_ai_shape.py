"""The hand shape calculator can be taken from Python at every decision."""

import functools
import hashlib
import time

import numpy as np
import pytest

from riichienv import GameRule, RiichiEnv

DTYPES = {"shanten": "<i2", "combos": "<i2", "draw": "<i2", "draw_summary": "<f4"}


def table(cand: dict, name: str) -> np.ndarray:
    return np.frombuffer(cand[name], dtype=DTYPES.get(name, "u1")).reshape(cand["shapes"][name])


def check_candidate(cand, columns):
    for name, shape in cand["shapes"].items():
        assert len(cand[name]) == int(np.prod(shape)) * np.dtype(DTYPES.get(name, "u1")).itemsize, name
    assert cand["shapes"]["draw"] == (34, 7) and cand["shapes"]["meld_pos"] == (4, 2, 9)
    # A combination takes one split per color; the first split of each color is where the offsets say.
    color = table(cand, "split_color")
    per_color = [int((color == c).sum()) for c in range(4)]
    assert list(cand["split_offsets"]) == [int(np.argmax(color == c)) for c in range(4)]
    combos = table(cand, "combos")
    shanten = combos[:, columns.split().index("shanten")]
    assert len(combos) == int(np.prod(per_color)) and (np.diff(shanten) >= 0).all()
    forms = table(cand, "shanten")
    assert shanten[0] <= forms[0] and cand["min_shanten"] <= forms[0]
    assert cand["tenpai"] == (cand["min_shanten"] == 0)
    draw, summary = table(cand, "draw"), table(cand, "draw_summary")
    if cand["draw_analyzed"]:
        # What advances is what the forms at the best shanten take (the ukeire of ``ai_tokens`` states).
        best = table(cand, "ukeire")[forms == cand["min_shanten"]].max(axis=0)
        advance = (draw[:, 5] & 1) > 0
        assert (advance == (best > 0)).all() and summary[0, 1] == draw[advance, 0].sum()
    else:
        assert not draw[:, :6].any() and not summary.any()
    if not cand["tenpai"]:
        assert not cand["good_shape"] and not cand["furiten"] and not table(cand, "waits").any()


def check(env, o, digest, draw_max_shanten=None):
    tokens, out = env.ai_tokens(o), env.ai_shape(o, draw_max_shanten)
    for kind in ("discard", "call", "kan"):  # the candidates come in the order of ai_tokens
        assert len(out[kind]) == len(tokens[f"{kind}_actions"]), kind
        for cand in out[kind]:
            check_candidate(cand, out["combo_columns"])
            digest.update(b"".join(cand[k] for k in sorted(cand["shapes"])))
    return out


@functools.cache
def play(seed, preset="tenhou"):
    """Four machines play one east game. The shape tables of every seat are checked at every decision."""
    env = RiichiEnv(game_mode="4p-east", seed=seed, rule=preset)
    obs, digest, decisions, analyzed = env.reset(), hashlib.sha256(), 0, 0
    for _ in range(50000):
        if env.done():
            break
        actions = {}
        for pid, o in sorted(obs.items()):
            if o.legal_actions():
                out = check(env, o, digest)
                decisions += 1
                analyzed += sum(bool(c["draw_analyzed"]) for c in out["discard"])
                actions[pid] = env.zentsuppa_action(o)
        obs = env.step(actions)
    assert env.done()
    return decisions, digest.hexdigest(), analyzed


@pytest.mark.parametrize("seed", [1, 2])
def test_shape_tables_at_every_decision_of_a_game(seed):
    decisions, _, analyzed = play(seed)
    assert decisions > 100 and analyzed > 0


def test_same_seed_gives_the_same_tables():
    first = play(1)
    play.cache_clear()
    assert play(1) == first
    assert play(2)[1] != first[1]


def test_draw_max_shanten_skips_far_candidates():
    env = RiichiEnv(game_mode="4p-east", seed=3)
    o = next(iter(env.reset().values()))
    for a, b in zip(env.ai_shape(o)["discard"], env.ai_shape(o, 0)["discard"], strict=True):
        assert a["draw_analyzed"] and b["draw_analyzed"] == (a["min_shanten"] <= 0)
        assert a["combos"] == b["combos"]


def test_time_of_one_call_in_a_decision():
    env = RiichiEnv(game_mode="4p-east", seed=5)
    obs = env.reset()
    for _ in range(40):
        o = next(o for o in obs.values() if o.legal_actions())
        obs = env.step({o.player_id: env.zentsuppa_action(o)})
    o = next(o for o in obs.values() if o.legal_actions())
    t0 = time.perf_counter()
    env.ai_shape(o)
    print(f"ai_shape one call: {time.perf_counter() - t0:.3f}s")


def test_three_player_games_are_refused():
    four = RiichiEnv(game_mode="4p-half", seed=1)
    obs = next(iter(four.reset().values()))
    three = RiichiEnv(game_mode="3p-red-half", seed=1)
    three.reset()
    with pytest.raises(ValueError):
        three.ai_shape(obs)


def test_presets_play_with_the_tables():
    for preset in GameRule.preset_names():
        assert play(4, preset)[0] > 50
