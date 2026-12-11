"""区切り1の直し、牌譜を作るコマンド（make_records.py）、局の分析モデル（analysis.py）のテスト。"""

import os

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from riichienv import RiichiEnv  # noqa: E402
from riichienv.ai import analysis as an  # noqa: E402
from riichienv.ai.checkpoint import to_cpu  # noqa: E402, F401
from riichienv.ai.config import AiConfig  # noqa: E402, F401
from riichienv.ai.payoff import payoff, payoff_from_values  # noqa: E402
from riichienv.ai.record import read_records  # noqa: E402

TINY = dict(analysis_hidden=16, analysis_layers=2, analysis_epochs=2, analysis_batch=64, analysis_val_ratio=0.4)

# ---- 区切り1の直し ----


@pytest.mark.parametrize("rule", ["tenhou", "renmei", "wrc"])
def test_payoff_from_values_matches_payoff_of_env(rule):
    env = RiichiEnv(game_mode="4p-half", seed=1, rule=rule)
    env.reset(scores=[30000, 20000, 40000, 10000])
    assert payoff_from_values(env.ranks(), env.points(), rule, "4p-half") == payoff(env, rule, "4p-half")


# ---- 牌譜を作るコマンド ----


def all_records(run):
    folder = os.path.join(run, "records")
    return [r for n in sorted(os.listdir(folder)) for r in read_records(os.path.join(folder, n))]


# ---- 局の分析モデル：入力 ----


def test_features_match_hand_counted_values():
    sit = an.Situation((10000, -5000, 10000, -15000), 1, 1, 2, 1, "half", 2, (1, 2, 1, 1))
    f = an.features(sit)
    assert f.shape == (an.ANALYSIS_DIM,) and an.current_ranks(sit.scores) == [1, 3, 2, 4]  # 同点は番号の小さい席が上
    ranks = f[4:20].reshape(4, 4).argmax(1) + 1
    assert list(ranks) == [1, 3, 2, 4]
    assert f[20] == pytest.approx(1.5) and f[25] == pytest.approx(2.5)  # 席0−席1、席2−席3
    assert f[0:4].tolist() == pytest.approx([1.0, -0.5, 1.0, -1.5])
    assert f[26 + 1] == 1 and f[30 + 1] == 1 and f[34 + 2] == 1  # 親・場風・残りの局数
    assert f[42:46].tolist() == pytest.approx([1 / 3, 2 / 3, 1 / 3, 1 / 3])
    assert (f[46], f[47], f[49], f[50]) == (0.5, 0.5, 1.0, 0.0)  # 本場2・供託1・半荘戦・延長でない


def test_current_ranks_follow_the_engines_ranks():
    env = RiichiEnv(game_mode="4p-half", seed=42, rule="tenhou")
    for scores in ([30000, 30000, 20000, 20000], [20000, 30000, 30000, 20000], [10000, 40000, 25000, 25000]):
        env.reset(oya=1, scores=scores)
        assert an.current_ranks([s - 25000 for s in scores]) == [int(r) for r in env.ranks()]


def test_situation_from_env_reads_the_engines_counts():
    env = RiichiEnv(game_mode="4p-half", seed=1, rule="tenhou")
    env.reset()
    sit = an.Situation.from_env(env, "4p-half")
    assert (sit.remaining, sit.dealer_turns, sit.ext_left, sit.length) == (7, (2, 2, 2, 2), -1, "half")
    env = RiichiEnv(game_mode="4p-east", seed=1, rule="tenhou")
    env.reset(oya=2, round_wind=0, scores=[20000, 30000, 25000, 25000], honba=1, kyotaku=2)
    sit = an.Situation.from_env(env, "4p-east")  # 東3局：残りは東4局だけ
    assert (sit.remaining, sit.dealer_turns, sit.oya, sit.honba, sit.sticks) == (1, (0, 0, 1, 1), 2, 1, 2)
    assert sit.scores == (-5000, 5000, 0, 0)
    assert Situation_row_roundtrip(sit)


def Situation_row_roundtrip(sit):  # noqa: N802
    return an.Situation.from_row(sit.to_row()) == sit


def test_all_last_of_half_and_extension_of_east_differ():
    half = RiichiEnv(game_mode="4p-half", seed=1, rule="tenhou")
    half.reset(oya=3, round_wind=1)
    east = RiichiEnv(game_mode="4p-east", seed=1, rule="tenhou")
    east.reset(oya=1, round_wind=1)  # 東風戦の南入（南2局）
    a, b = an.Situation.from_env(half, "4p-half"), an.Situation.from_env(east, "4p-east")
    assert (a.remaining, a.ext_left) == (0, -1) and (b.remaining, b.ext_left) == (0, 2)
    fa, fb = an.features(a), an.features(b)
    assert not np.allclose(fa, fb) and fa[50] == 0 and fb[50] == 1 and fb[51] == pytest.approx(2 / 3)


# ---- 局の分析モデル：出力 ----


def test_output_probabilities_and_payoff_totals():
    torch.manual_seed(0)
    model = an.AnalysisModel(16, 2)
    rows = np.array([an.Situation((0, 0, 0, 0), 0, 0, 0, 0, x, 3, (1, 1, 1, 1)).to_row() for x in ("east", "half")] * 3)
    rows[:, 0:4] = np.random.default_rng(0).integers(-20, 20, (6, 4)) * 1000
    perm = model.perm_probs(torch.from_numpy(an.features_rows(rows)))
    assert perm.shape == (6, 24) and perm.sum(1).tolist() == pytest.approx([1.0] * 6, abs=1e-5)
    probs = an.rank_probs(perm)
    assert torch.allclose(probs.sum(1), torch.ones(6, 4), atol=1e-5)  # 席ごとに、順位の確率の合計が1
    assert torch.allclose(probs.sum(2), torch.ones(6, 4), atol=1e-5)  # 順位ごとに、4席の合計が1
    expected = an.expected_payoff(probs, rows[:, 8], "tenhou").sum(1).tolist()
    assert expected == pytest.approx([-30, -45] * 3, abs=1e-4)
    for rule in ("renmei", "wrc"):
        with pytest.raises(ValueError, match="まだない"):
            an.expected_payoff(probs, rows[:, 8], rule)


# ---- 局の分析モデル：データ・学習 ----
