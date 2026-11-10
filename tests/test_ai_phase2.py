"""対局AIの学習の仕組み（段階2）。PyTorch が入っていないときは飛ばす。"""

import os

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.features import (  # noqa: E402
    OUTCOME_DIM,
    KyokuStart,
    Normalizer,
    outcome_features,
    remaining_kyokus,
)
from riichienv.ai.goal import goal_stats, run_goal_evaluation  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.outcome import OutcomeModel, collect_games, fit, load_outcome, make_samples, save_outcome  # noqa: E402
from riichienv.ai.ppo import ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402

CFG = AiConfig(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=8,
    minibatch_turns=64,
    epochs=1,
    outcome_hidden=16,
    outcome_layers=2,
    outcome_epochs=80,
    outcome_batch=64,
    outcome_lr=3e-3,
)
NORM = Normalizer(riichi_sticks=1.0, honba=1.0, score=10000.0)


def small_models():
    torch.manual_seed(0)
    return AiModels(CFG)


def small_outcome():
    torch.manual_seed(0)
    return OutcomeModel.from_config(CFG)


def play_multi(weights, n, seed=0, need_outcome=True, use_past=False, past=None, keep_turns=True):
    models = small_models()
    actor = Actor(models, "cpu", torch.Generator().manual_seed(seed), False, outcome=small_outcome(), past=past)
    factory = make_game_factory(CFG, NORM, seed, n, weights, need_outcome, use_past, keep_turns)
    runner = Runner(actor, 4, factory)
    return runner, runner.pump()


def test_outcome_features_and_remaining():
    assert remaining_kyokus("4p-half", 0, 0) == 7
    assert remaining_kyokus("4p-half", 1, 3) == 0
    assert remaining_kyokus("4p-east", 0, 2) == 1
    assert remaining_kyokus("4p-single", 0, 0) == 0
    start = KyokuStart(7, 0, 2, 1, [1000, -2000, 3000, -2000], 1)
    f = outcome_features(start, 3, NORM)
    assert f.shape == (OUTCOME_DIM,) and f[7] == 1.0 and f[8] == 1.0 and f[13] == 2.0
    # 席3から見て：自分（席3）・下家（席0）・対面（席1）・上家（席2）。親は席1（対面）。
    assert f[14] == pytest.approx(-0.2) and f[16] == pytest.approx(0.1)
    assert f[15] == 0.0 and f[19] == 1.0


def test_outcome_model_learns_and_roundtrips(tmp_path):
    models = small_models()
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


def test_segment_rewards_sum_to_final_minus_initial_prediction():
    runner, segments = play_multi((0.0, 0.5, 0.5), 6, seed=2)
    assert len(runner.ended) == 6 and segments
    for g in runner.ended:
        assert g.final_abs and len(g.segments) == len(g.starts) == len(g.predictions)
        assert sum(s.reward for s in g.segments) == pytest.approx(g.result.final_points - g.predictions[0], abs=1e-4)
        # 最後の局は、予測ではなく実際の最終的なポイントを使う。
        assert g.segments[-1].reward == pytest.approx(g.result.final_points - g.predictions[-1], abs=1e-4)
        assert g.result.final_points == pytest.approx(g.final_abs[g.learner])
        # 局の数だけの記録（和了・放銃・テンパイ・リーチ・鳴き）が残る。
        assert len(g.result.kyokus) == len(g.starts)
    # pump が返した局は、終わった局すべてと一致する。
    assert len(segments) == sum(len(g.segments) for g in runner.ended)


def test_mixed_training_updates_run():
    models = small_models()
    opt = torch.optim.Adam(models.parameters(), lr=1e-3)
    actor = Actor(models, "cpu", torch.Generator().manual_seed(0), False, outcome=small_outcome())
    factory = make_game_factory(CFG, NORM, 0, None, (1.0, 1.0, 1.0), need_outcome=True)
    runner = Runner(actor, 8, factory)
    rng = np.random.default_rng(0)
    for _ in range(2):
        units = runner.pump(decisions_target=300)
        assert units
        info = ppo_update(models, opt, units, CFG, "cpu", rng)
        assert np.isfinite(info["loss"])
    # 1局だけの対局（Game）も、東風戦・半荘戦の局（Segment）も混ざる。
    kinds = {type(u).__name__ for u in units}
    assert kinds <= {"Game", "Segment"}


def test_goal_evaluation_small():
    models = small_models()
    result = run_goal_evaluation(models, CFG, NORM, "cpu", games=4, seed_base=10, log=lambda *_: None)
    for mode in ("east", "half"):
        r = result[mode]
        low, high = r["ci95"]
        assert r["games"] == 4 and low <= r["points_mean"] <= high
        assert r["lower_above_zero"] == (low > 0)
        assert 0.0 <= r["win_rate"] <= 1.0
    assert result["achieved"] == (result["east"]["lower_above_zero"] and result["half"]["lower_above_zero"])
    s = goal_stats([1.0, 2.0, 3.0, 4.0])
    assert s["points_mean"] == 2.5 and s["lower_above_zero"]
    assert not goal_stats([-1.0, 1.0, -1.0, 1.0])["lower_above_zero"]


def test_games_play_with_past_self_opponents():
    cfg = AiConfig(**{**CFG.__dict__, "past_self": True, "past_self_prob": 1.0})
    past = small_models()
    actor = Actor(small_models(), "cpu", torch.Generator().manual_seed(0), False, outcome=small_outcome(), past=past)
    factory = make_game_factory(cfg, NORM, 0, 3, (0.0, 1.0, 0.0), need_outcome=True, use_past=True)
    games = [factory(i) for i in range(3)]
    assert all(len(g.shadows) == 3 for g in games)
    runner = Runner(actor, 3, factory)
    runner.pump()
    assert len(runner.ended) == 3 and all(g.result is not None for g in runner.ended)
    # 切ると、全ツッパの機械だけの相手になる。
    off = make_game_factory(cfg, NORM, 0, 1, (0.0, 1.0, 0.0), use_past=False)(0)
    assert off.shadows == {}
