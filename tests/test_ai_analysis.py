"""区切り1の直し、牌譜を作るコマンド（make_records.py）、局の分析モデル（analysis.py）のテスト。"""

import json
import math
import os

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from riichienv import RiichiEnv  # noqa: E402
from riichienv.ai import analysis as an  # noqa: E402
from riichienv.ai.checkpoint import TrainState, load_checkpoint, save_checkpoint  # noqa: E402
from riichienv.ai.config import AiConfig, seed_ranges  # noqa: E402
from riichienv.ai.make_records import make_records, recorded_seeds  # noqa: E402
from riichienv.ai.payoff import payoff, payoff_from_values  # noqa: E402
from riichienv.ai.record import read_records, replay  # noqa: E402
from riichienv.ai.seating import LATEST, MACHINE, decide_record_seats  # noqa: E402

from .conftest import NORM, cfg_of, small_models  # noqa: E402

TINY = dict(analysis_hidden=16, analysis_layers=2, analysis_epochs=2, analysis_batch=64, analysis_val_ratio=0.4)

# ---- 区切り1の直し ----


def test_single_game_checkpoint_has_no_payoff_name_even_for_mjsoul(tmp_path):
    models = small_models()
    opt = torch.optim.Adam(models.parameters())
    for cfg, expected in (
        (cfg_of(rule="mjsoul"), None),
        (cfg_of(), None),
        (cfg_of(game_mode="4p-half"), "tenhou-dan10-houou/1"),
    ):
        path = str(tmp_path / "c.pt")
        rng = np.random.default_rng(0)
        save_checkpoint(path, models, opt, cfg, NORM, TrainState(), torch.Generator(), rng)
        assert load_checkpoint(path)["payoff"] == expected
    with pytest.raises(ValueError):  # 東風戦・半荘戦で、成績の式が未定のプリセットは、止まるまま
        save_checkpoint(
            path, models, opt, cfg_of(rule="mjsoul", game_mode="4p-half"), NORM, TrainState(), torch.Generator(), rng
        )


@pytest.mark.parametrize("rule", ["tenhou", "renmei", "wrc"])
def test_payoff_from_values_matches_payoff_of_env(rule):
    env = RiichiEnv(game_mode="4p-half", seed=1, rule=rule)
    env.reset(scores=[30000, 20000, 40000, 10000])
    assert payoff_from_values(env.ranks(), env.points(), rule, "4p-half") == payoff(env, rule, "4p-half")


# ---- 牌譜を作るコマンド ----


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    run = str(tmp_path_factory.mktemp("run"))
    cfg = cfg_of(n_envs=4, record_games_per_file=3)
    played = make_records(small_models(cfg), cfg, NORM, "cpu", run, 4, 4, log=lambda *_: None)
    return run, cfg, played


def all_records(run):
    folder = os.path.join(run, "records")
    return [r for n in sorted(os.listdir(folder)) for r in read_records(os.path.join(folder, n))]


def test_make_records_writes_replayable_records_with_the_configured_tables(made):
    run, cfg, played = made
    records = all_records(run)
    assert played == {"east": 4, "half": 4} and len(records) == 8
    base = seed_ranges(cfg)["record"][0]
    for rec in records:
        assert rec["payoff"] == "tenhou-dan10-houou/1" and rec["game_mode"] in ("4p-east", "4p-half")
        index = rec["seed"] - base - (5 * 10**8 if rec["game_mode"] == "4p-half" else 0)
        expected = list(decide_record_seats(cfg, index % 4, index))
        assert all(k["seats"] == expected for k in rec["kyokus"])
        assert expected[index % 4] == LATEST
        assert sum(1 for _ in replay(rec)) == len(rec["steps"])


def test_table_composition_follows_the_config():
    cfg = cfg_of()
    for ratio, prob, machines in ((1.0, 0.0, {3}), (0.0, 0.0, {0}), (0.0, 1.0, {3})):
        cfg = cfg_of(rec_solo_ratio=ratio, rec_machine_prob=prob)
        assert {decide_record_seats(cfg, i % 4, i).count(MACHINE) for i in range(200)} == machines
    cfg = cfg_of(rec_solo_ratio=0.5, rec_machine_prob=0.5)
    solo = sum(decide_record_seats(cfg, 0, i).count(MACHINE) == 3 for i in range(2000)) / 2000
    assert 0.5 < solo < 0.65  # 割合 0.5 に、ほかの卓がたまたま機械3つになる分（0.5 × 0.125）が足される


def test_calling_again_continues_without_replaying_a_game(made):
    run, cfg, _ = made
    before = recorded_seeds(os.path.join(run, "records"))
    assert make_records(small_models(cfg), cfg, NORM, "cpu", run, 4, 4, log=lambda *_: None) == {"east": 0, "half": 0}
    assert make_records(small_models(cfg), cfg, NORM, "cpu", run, 5, 4, log=lambda *_: None) == {"east": 1, "half": 0}
    seeds = [r["seed"] for r in all_records(run)]
    assert len(seeds) == len(set(seeds)) == 9 and before < set(seeds)


def test_record_seeds_do_not_overlap_the_other_ranges():
    r = seed_ranges(AiConfig())
    assert r["record"][0] == 4 * 10**12
    others = [v for k, v in r.items() if k != "record"]
    assert all(v[1] <= r["record"][0] or v[0] >= r["record"][1] for v in others)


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


def test_data_from_records_matches_the_records_and_is_cached(made, monkeypatch):
    run, cfg, _ = made
    folder, cache = os.path.join(run, "records"), os.path.join(run, "analysis_data.npz")
    data = an.build_data(folder, cache, lambda *_: None)
    records = {r["seed"]: r for r in all_records(run)}
    assert len(data["rows"]) == sum(len(r["kyokus"]) for r in records.values())
    for y, game in zip(data["y"], data["game"]):
        assert [an.PERMS[y].index(s) + 1 for s in range(4)] == records[int(game)]["final"]["ranks"]
    assert data["last"].sum() == len(records)
    monkeypatch.setattr(an, "make_rows", lambda _: pytest.fail("記録が増えていないのに作り直した"))
    again = an.build_data(folder, cache, lambda *_: None)
    assert all((again[k] == data[k]).all() for k in data)
    # 新しい方から数を絞ると、その対局の分だけになる（取ってある分は、たどり直さない）
    seeds = list(dict.fromkeys(data["game"].tolist()))
    recent = an.build_data(folder, cache, lambda *_: None, max_games=2)
    assert list(dict.fromkeys(recent["game"].tolist())) == seeds[-2:]
    monkeypatch.undo()
    data = an.build_data(folder, cache, lambda *_: None)  # 絞った後に全部を頼むと、足りない分だけたどり直す
    assert list(dict.fromkeys(data["game"].tolist())) == seeds
    split = an.split_by_game(data["game"], cfg_of(**TINY))
    assert split.any() and not split.all()
    assert not set(data["game"][split].tolist()) & set(data["game"][~split].tolist())


def test_training_runs_saves_and_reports_everything(made):
    run, _, _ = made
    cfg = cfg_of(**TINY)
    result = an.build_analysis(run, cfg, log=lambda *_: None)
    assert all(math.isfinite(v) for v in result["train_loss"]) and all(
        math.isfinite(v) for v in result["loss"].values()
    )
    for key in (
        "rank_calibration",
        "payoff_calibration",
        "payoff_calibration_by_remaining",
        "payoff_calibration_by_current_rank",
        "payoff_calibration_by_length",
        "loss",
        "plus_1000_down",
        "payoff_sum_max_error",
        "round_rms",
    ):
        assert key in result
    assert set(result["round_rms"]) == {"by_length", "by_remaining", "all"} and set(result["loss"]) == {
        "model_perm",
        "model_rank",
    }
    assert result["payoff_sum_max_error"]["east"] < 1e-3 and 0 <= result["plus_1000_down"]["rate"] <= 1
    assert all({"pred_mean", "actual_mean", "n"} <= set(b) for b in result["rank_calibration"])
    with open(os.path.join(run, "analysis.json"), encoding="utf-8") as f:
        assert json.load(f)["payoff"] == "tenhou-dan10-houou/1"
    model, info = an.load_analysis(os.path.join(run, "analysis.pt"))
    assert (
        info["feature_version"] == an.FEATURE_VERSION
        and info["payoff"] == "tenhou-dan10-houou/1"
        and info["games"] == len(all_records(run))
    )
    x = torch.from_numpy(
        an.features_rows(np.array([an.Situation((0, 0, 0, 0), 0, 0, 0, 0, "half", 7, (2, 2, 2, 2)).to_row()]))
    )
    again = an.AnalysisModel(info["hidden"], info["layers"])
    again.load_state_dict(model.state_dict())
    assert torch.equal(model.perm_probs(x), again.perm_probs(x))
    an.build_analysis(run, cfg, resume=True, log=lambda *_: None)  # 前の重みから続けて学ばせる
