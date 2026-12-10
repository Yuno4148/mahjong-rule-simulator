"""ザンルールの対局を Python から打つ（docs/sanma_zan_design.md 6章の区切り6）。"""

import random

import pytest

from riichienv import ActionType, RiichiEnv, SanmaRule, WallKind


def zan_rule() -> SanmaRule:
    # 流しの項目に、プリセットと違う値を渡す（どの値の組み合わせでも動くことを確かめる。設計書 7.2）。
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


def play_env(env: RiichiEnv, obs, seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(100_000):
        if env.done():
            return
        actions = {}
        for pid, o in obs.items():
            legal = o.legal_actions()
            if legal:
                actions[pid] = rng.choice(legal)
        obs = env.step(actions)
    raise AssertionError("the game did not end")


def test_reset_starts_a_new_game_with_zero_chips():
    # 監査の指摘：reset() で、前の半荘のチップ・アガリの記録・順位・最後のエラーが残っていた。
    env = RiichiEnv(game_mode="3p-red-half", seed=3, rule=zan_rule())
    play_env(env, env.reset(), 3)
    obs = env.reset()
    assert env.chips() == [0, 0, 0]
    assert env.last_error is None
    assert all(o.chips == [0, 0, 0] for o in obs.values())


@pytest.mark.parametrize(("mode", "oya", "wind", "rounds"), [("3p-red-east", 0, 1, 3), ("3p-red-half", 1, 0, 6)])
def test_game_length_counts_from_the_starting_dealer_and_wind(mode, oya, wind, rounds):
    # 監査の指摘：起親が席0でない、または最初の場風が東でない半荘も、決まった局数で終わる（連荘を除く）。
    env = RiichiEnv(game_mode=mode, seed=5, rule=zan_rule())
    obs = env.reset(oya=oya, round_wind=wind)
    play_env(env, obs, 5)
    starts = [e for e in env.mjai_log if e["type"] == "start_kyoku"]
    distinct = {(e["bakaze"], e["oya"]) for e in starts}
    assert len(distinct) <= rounds
    assert starts[0]["oya"] == oya


def test_winds_are_east_and_south_only():
    # 監査の指摘：ザンルールの場風は東と南だけ（西入はない）。南場から始める半荘や、西場は受け付けない。
    env = RiichiEnv(game_mode="3p-red-half", seed=1, rule=zan_rule())
    for wind in (1, 2, 3):
        with pytest.raises(ValueError):
            env.reset(round_wind=wind)
    with pytest.raises(ValueError):
        RiichiEnv(game_mode="3p-red-half", seed=1, round_wind=1, rule=zan_rule())


def test_restart_a_round_in_the_middle_of_a_half_game():
    # 監査の指摘：半荘の途中の局（南3局）から始め直すには、起親・最初の場風・それまでのチップも渡す。
    env = RiichiEnv(game_mode="3p-red-half", seed=7, rule=zan_rule())
    obs = env.reset(
        oya=2,
        round_wind=1,
        scores=[40_000, 60_000, 50_000],
        honba=0,
        kyotaku=0,
        start_oya=0,
        start_round_wind=0,
        chips=[3, -1, -2],
    )
    assert env.chips() == [3, -1, -2]
    play_env(env, obs, 7)
    starts = [e for e in env.mjai_log if e["type"] == "start_kyoku"]
    # 南3局がオーラス：親の連荘のほかは、次の局に進まない。
    assert all(e["bakaze"] == "S" and e["oya"] == 2 for e in starts)
    assert sum(env.chips()) == 0
    with pytest.raises(ValueError):
        env.reset(chips=[1, 0, 0])
    with pytest.raises(ValueError):
        RiichiEnv(game_mode="3p-red-half", seed=1).reset(start_oya=1)


def test_paths_that_bypass_the_start_checks_are_refused():
    # 確かめ直しの指摘：set_state・round_wind の書き換え・牌譜の出来事の当てはめは、場風の確かめを通らない。
    env = RiichiEnv(game_mode="3p-red-half", seed=1, rule=zan_rule())
    env.reset()
    with pytest.raises(ValueError):
        env.set_state(round_wind=2)
    with pytest.raises(ValueError):
        env.round_wind = 2
    with pytest.raises(ValueError):
        env.apply_event({"type": "start_game"})
    with pytest.raises(ValueError):
        env.observe_event({"type": "start_game"}, 0)
    with pytest.raises(ValueError):
        env.oya = 3
    with pytest.raises(ValueError):
        env.honba = 1
    with pytest.raises(ValueError):
        env.riichi_sticks = 1
    with pytest.raises(ValueError):
        env.set_scores([40_000, 60_000, 50_000])
    assert env.round_wind == 0 and env.oya == 0
