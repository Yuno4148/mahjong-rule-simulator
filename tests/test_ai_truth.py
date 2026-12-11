"""局の予定（値だけの入口）、正解を数える入口、結果ごとの表と局の成績のテスト。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv import RiichiEnv  # noqa: E402
from riichienv import _riichienv as core  # noqa: E402
from riichienv.ai import analysis as an  # noqa: E402
from riichienv.ai import round_table as rt  # noqa: E402
from riichienv.ai.payoff import payoff, payoff_from_values  # noqa: E402

ROUND_REMAINING = slice(0, 8)  # 局のトークンの、残りの局数（one-hot）
PLAYER_DEALER_TURNS = 9  # 各者のトークンの、残りの親番の数


def play(mode, seed, rule="tenhou"):
    """全ツッパの機械4人で打たせる。`env.step` の直前の (env, 観測, 行動) を順に返す。"""
    env = RiichiEnv(game_mode=mode, seed=seed, rule=rule)
    obs = env.reset()
    while not env.done():
        acts = {p: env.zentsuppa_action(o) for p, o in obs.items()}
        yield env, obs, acts
        obs = env.step(acts)


def round_key(env):
    return (env.kyoku_idx, env.round_wind, env.oya, env.honba)


def decode(d, name, shape, dtype):
    return np.frombuffer(d[name], dtype).reshape(shape)


# ---- 局の予定 ----


@pytest.mark.parametrize(
    "mode, wind, oya, remaining, turns, left",
    [
        (1, 0, 0, 3, [1, 1, 1, 1], None),  # 東風戦の東1局
        (1, 0, 3, 0, [0, 0, 0, 1], None),  # 東風戦のオーラス
        (1, 1, 0, 0, [1, 0, 0, 0], 3),  # 東風戦の南入の1局目
        (1, 1, 3, 0, [0, 0, 0, 1], 0),  # 南入の最後の局
        (2, 0, 0, 7, [2, 2, 2, 2], None),  # 半荘戦の東1局
        (2, 1, 3, 0, [0, 0, 0, 1], None),  # 半荘戦のオーラス
        (2, 1, 1, 2, [0, 1, 1, 1], None),  # 南2局：残りは南3・南4（席0の親番は終わり）
        (2, 2, 0, 0, [1, 0, 0, 0], 3),  # 半荘戦の西入の1局目
        (2, 2, 3, 0, [0, 0, 0, 1], 0),  # 西入の最後の局
    ],
)
def test_schedule_matches_hand_counted_values(mode, wind, oya, remaining, turns, left):
    plan = core.ai_round_schedule(mode, wind, oya, RiichiEnv(game_mode="4p-half", rule="tenhou").rule)
    assert (plan["remaining"], plan["dealer_turns"], plan["extension_left"]) == (remaining, turns, left)
    assert plan["in_extension"] == (left is not None)


@pytest.mark.parametrize("mode", ["4p-east", "4p-half"])
def test_situation_from_values_equals_the_input_built_from_the_tokens(mode):
    seen = 0
    for seed in (1, 2):
        keys = set()
        for env, _, _ in play(mode, seed):
            if round_key(env) in keys:
                continue
            keys.add(round_key(env))
            obs = env.get_observations([0])[0]
            tokens = env.ai_tokens(obs)
            players = np.frombuffer(tokens["players"], "<f4").reshape(4, -1)
            length = mode[3:]
            before = an.Situation(
                tuple(int(s - env.rule.starting_score) for s in env.scores()),
                env.oya,
                env.round_wind,
                env.honba,
                env.riichi_sticks,
                length,
                int(np.frombuffer(tokens["round"], "<f4")[ROUND_REMAINING].argmax()),
                tuple(int(t) for t in players[:, PLAYER_DEALER_TURNS]),
                3 - env.oya if env.round_wind > an.LENGTHS.index(length) else -1,
            )
            assert an.Situation.from_env(env, mode) == before
            assert np.array_equal(an.features(an.Situation.from_env(env, mode)), an.features(before))
            seen += 1
    assert seen >= 8


# ---- 正解を数える入口 ----


def test_truth_does_not_change_the_game_and_counts_every_tile():
    final = []
    for with_truth in (False, True):
        for i, (env, _, _) in enumerate(play("4p-east", 5)):
            if with_truth:
                before = (len(env.mjai_log), env.scores())
                t = env.ai_truth()
                assert (len(env.mjai_log), env.scores()) == before
                if i % 7 == 0:
                    check_counts(env, t)
        final.append((env.scores(), env.ranks()))
    assert final[0] == final[1]
    with pytest.raises(ValueError):
        RiichiEnv(game_mode="3p-red-half", seed=1).ai_truth()


def check_counts(env, t):
    """手牌・山に残っている牌・見えている牌（捨て牌・副露・王牌）の枚数の合計が、種類ごとに4枚になる。"""
    hands = decode(t, "hand_counts", (4, 34), np.uint8)
    wall = decode(t, "wall_counts", (34,), np.uint8)
    visible = {x for d in env.discards for x in d} | {x for ms in env.melds for m in ms for x in m.tiles}
    visible |= set(env.wall[:14])  # 王牌（表示牌を含む）
    others = np.bincount([x // 4 for x in visible], minlength=34)
    assert (hands.sum(0) + wall + others == 4).all()
    for p in range(4):
        assert hands[p].sum() == len(env.hands[p])
        assert t["safe_tiles"][p] + t["unsafe_tiles"][p] == len(env.hands[p])


def test_truth_of_a_ron_matches_the_actual_win():
    compared = skipped = 0
    for seed in range(60):
        previous = {}
        for env, obs, acts in play("4p-east", seed):
            rons = [p for p, a in acts.items() if "RON" in str(a.action_type)]
            kan = any("KAN" in str(a.action_type) for a in previous.values())
            previous = acts
            if not rons:
                continue
            if len(rons) > 1 or kan or core.ai_round_progress(next(iter(obs.values())))["wall_remaining"] == 0:
                skipped += 1  # 同時のロン・槍槓・河底は外す
                continue
            truth, cond = env.ai_truth(), env.ai_conditions_now()
            target, tile = env.last_discard
            winner = rons[0]
            after = env.clone()
            after.step(acts)
            hora = [e for e in after.mjai_log[-6:] if e["type"] == "hora"][-1]
            ron = decode(truth, "ron", (4, 34), np.uint8)
            assert ron[winner, tile // 4] == 1
            table = decode(cond, "table", (cond["rows"], len(cond["columns"])), "<i4")
            col = {n: i for i, n in enumerate(cond["columns"])}
            start, n = decode(cond, "groups", (17, 2), "<i4")[winner * 4 + target]
            rows = [
                k for k in range(n) if table[start + k, [col[f"delta{i}"] for i in range(4)]].tolist() == hora["deltas"]
            ]
            assert len(rows) == 1
            tiers = decode(truth, "ron_tier", (4, 34), "<i2")
            plain = decode(truth, "ron_tier_no_ippatsu", (4, 34), "<i2")
            assert tiers[winner, tile // 4] == rows[0] >= plain[winner, tile // 4]
            compared += 1
    print(f"ロンの確かめ：比べた {compared}、外した {skipped}")
    assert compared >= 60


# ---- 結果ごとの表と局の成績 ----


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return an.AnalysisModel(16, 2)


def column(table, name):
    c = table["conditions"]
    return decode(c, "table", (c["rows"], len(c["columns"])), "<i4")[:, c["columns"].index(name)]


@pytest.mark.parametrize("length, total", [("east", -30), ("half", -45)])
def test_outcome_table_rows_probabilities_and_totals(model, length, total):
    t = rt.outcome_table(model, [25000] * 4, 0, 0, 0, 0, length, "tenhou")
    fixed, live = t["fixed"], ~t["fixed"]
    assert len(fixed) == t["conditions"]["rows"] == 368 and live.sum() > 300  # 大きな役満のトビだけが確定
    assert (fixed == (column(t, "game_end") == 1)).all()
    assert np.allclose(t["probs"].sum(2), 1, atol=1e-5) and np.allclose(t["probs"].sum(1), 1, atol=1e-5)
    assert np.allclose(t["payoff"][live].sum(1), total, atol=1e-4)


def test_outcome_table_fixes_the_rows_that_end_the_game(model):
    # 東風戦のオーラス：親（席3）が首位でアガリやめ・テンパイやめ、席0は4,000点を切ると飛ぶ。
    t = rt.outcome_table(model, [3900, 20000, 30100, 46000], 3, 0, 0, 0, "east", "tenhou")
    kind, winner, loser, mask = (column(t, n) for n in ("kind", "winner", "loser", "tenpai"))
    fixed = t["fixed"]
    assert fixed[(winner == 3) & (kind != 2)].all() and fixed[(kind == 2) & ((mask & 8) > 0)].all()
    assert fixed[(loser == 0) & (column(t, "delta0") <= -4000)].all()
    for i in np.flatnonzero(fixed):
        ranks = column(t, "end_rank0")[i], *(column(t, f"end_rank{s}")[i] for s in (1, 2, 3))
        want = payoff_from_values(list(ranks), [0] * 4, "tenhou", "east")
        assert t["payoff"][i].tolist() == want and t["probs"][i].max(1).tolist() == [1.0] * 4
        assert t["probs"][i][np.arange(4), np.array(ranks) - 1].tolist() == [1.0] * 4
    # 誰も3万点に届かないオーラスで、親が流れると、南入になる：確定にならない。
    t = rt.outcome_table(model, [25000] * 4, 3, 0, 0, 0, "east", "tenhou")
    kind, mask = column(t, "kind"), column(t, "tenpai")
    noten = (kind == 2) & ((mask & 8) == 0)
    assert noten.sum() == 8 and not t["fixed"][noten].any()
    assert (column(t, "next_round_wind")[noten] == 1).all()


def test_round_gains_add_up_over_a_game(model):
    starts, matched = [], 0
    keys, pending = set(), None
    for env, _, _ in play("4p-east", 3):
        if round_key(env) in keys:
            continue
        keys.add(round_key(env))
        _, now = rt.outlook(
            model, env.scores(), env.oya, env.round_wind, env.honba, env.riichi_sticks, "east", "tenhou"
        )
        if pending is not None:  # 前の局の表のうち、実際の次の局の始まりに当たる行は、いまの見込みと一致する
            want = (env.round_wind, env.oya, env.honba, env.riichi_sticks)
            rows = [
                i
                for i in range(pending["conditions"]["rows"])
                if (column(pending, "next_round_wind")[i], column(pending, "next_oya")[i]) == want[:2]
                and (column(pending, "next_honba")[i], column(pending, "next_sticks")[i]) == want[2:]
                and [column(pending, f"score{s}")[i] for s in range(4)] == env.scores()
            ]
            if rows:
                assert pending["payoff"][rows[0]] == pytest.approx(now, abs=1e-6)
                matched += 1
        pending = rt.outcome_table(
            model, env.scores(), env.oya, env.round_wind, env.honba, env.riichi_sticks, "east", "tenhou"
        )
        starts.append(now)
        last = env
    final = payoff(last, "tenhou", "4p-east")
    ends = [*starts[1:], final]
    gains = np.array([rt.round_gain(s, e) for s, e in zip(starts, ends)])
    assert gains.sum(1) == pytest.approx(np.zeros(len(gains)), abs=1e-4)  # 4人の局の成績の合計は0
    assert gains.sum(0) == pytest.approx(np.array(final) - starts[0], abs=1e-4)
    assert len(starts) >= 3 and matched >= 1
