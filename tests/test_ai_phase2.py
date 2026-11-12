"""対局AIの学習の仕組み（段階2）。PyTorch が入っていないときは飛ばす。"""

import os

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv.ai.evaluate import rank_growth, rank_stats  # noqa: E402
from riichienv.ai.features import (  # noqa: E402
    OUTCOME_DIM,
    KyokuStart,
    Normalizer,
    outcome_features,
)
from riichienv.ai.goal import goal_stats, run_goal_evaluation  # noqa: E402
from riichienv.ai.outcome import OutcomeModel, collect_games, fit, load_outcome, make_samples, save_outcome  # noqa: E402
from riichienv.ai.ppo import make_optimizer, ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402

from .conftest import NORM, cfg_of, small_models  # noqa: E402

CFG = cfg_of(outcome_epochs=80, outcome_batch=64, outcome_lr=3e-3)


def small_outcome():
    torch.manual_seed(0)
    return OutcomeModel.from_config(CFG)


def test_outcome_features():
    start = KyokuStart(7, 0, 2, 1, [1000, -2000, 3000, -2000], 1)
    f = outcome_features(start, 3, NORM)
    assert f.shape == (OUTCOME_DIM,) and f[7] == 1.0 and f[8] == 1.0 and f[13] == 2.0
    # 席3から見て：自分（席3）・下家（席0）・対面（席1）・上家（席2）。親は席1（対面）。
    assert f[14] == pytest.approx(-0.2) and f[16] == pytest.approx(0.1)
    assert f[15] == 0.0 and f[19] == 1.0


@pytest.mark.slow
def test_outcome_model_learns_and_roundtrips(tmp_path):
    models = small_models(CFG)
    ended = collect_games(models, CFG, NORM, "cpu", 4, 0, log=lambda *_: None)
    assert len(ended) == 4 and all(len(g.final_abs) == 4 and g.starts for g in ended)
    x, y = make_samples(ended, NORM, CFG.outcome_scale)
    assert x.shape[1] == OUTCOME_DIM and y.shape == (len(x), 4)
    model = small_outcome()
    before = ((model(torch.from_numpy(x)) - torch.from_numpy(y)) ** 2).mean().item()
    history = fit(model, x, y, CFG, "cpu", log=lambda *_: None)
    assert history["train"][-1] < before and history["train"][-1] < history["train"][0]
    path = os.path.join(tmp_path, "outcome.pt")
    save_outcome(path, model, CFG, Normalizer(score=123.0), {"games": 4})
    loaded, norm, info = load_outcome(path)
    assert norm.score == 123.0 and info == {"games": 4}
    xt = torch.from_numpy(x)
    assert torch.equal(model.predict(xt), loaded.predict(xt))


def test_mixed_training_updates_run():
    models = small_models(CFG)
    opt = make_optimizer(models, CFG)
    actor = Actor(models, "cpu", torch.Generator().manual_seed(0), False, outcome=small_outcome())
    factory = make_game_factory(CFG, NORM, 0, None, (1.0, 1.0, 1.0), need_outcome=True)
    runner = Runner(actor, 8, factory)
    rng = np.random.default_rng(0)
    seen = []
    for _ in range(2):
        units = runner.pump(learn_decisions=300)
        assert units
        seen += units
        info = ppo_update(models, opt, units, CFG, "cpu", rng)
        assert np.isfinite(info["loss"])
    # 1局だけの対局も、東風戦・半荘戦も、学習のデータは局と席ごとの Segment だけ。
    assert {type(u).__name__ for u in seen} == {"Segment"}
    assert {u.scale_key for u in seen} == {"reward_scale", "final_reward_scale"}


@pytest.mark.slow
def test_goal_evaluation_small():
    models = small_models(CFG)
    result = run_goal_evaluation(models, CFG, NORM, "cpu", games=4, seed_base=10, log=lambda *_: None)
    for mode in ("east", "half"):
        r = result[mode]
        low, high = r["ci95"]
        assert r["games"] == 4 and low <= r["points_mean"] <= high
        assert r["lower_above_zero"] == (low > 0)
        assert 0.0 <= r["win_rate"] <= 1.0
        assert 1.0 <= r["rank_mean"] <= 4.0 and 0.0 <= r["rank_p"] <= 1.0  # 学ぶ側の着順が集まる
    assert result["achieved"] == (result["east"]["lower_above_zero"] and result["half"]["lower_above_zero"])
    s = goal_stats([1.0, 2.0, 3.0, 4.0])
    assert s["points_mean"] == 2.5 and s["lower_above_zero"]
    assert not goal_stats([-1.0, 1.0, -1.0, 1.0])["lower_above_zero"]
    # 平均着順の片側の p 値（2.5 より小さい側）と、伸びの値
    assert rank_stats([1, 2, 3, 4] * 25)["rank_p"] == pytest.approx(0.5)
    good = rank_stats([1, 2, 2, 3] * 25)
    assert good["rank_mean"] == 2.0 and good["rank_p"] < 1e-4
    assert rank_growth([2.6] * 7, 1000) is None  # 窓2つ分（8回）に足りない
    g = rank_growth([2.6] * 4 + [2.5] * 4, 1000)
    assert g["gain"] == pytest.approx(0.1) and g["gain_upper"] > g["gain"]
