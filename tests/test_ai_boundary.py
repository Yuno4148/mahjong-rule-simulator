"""対局AIの学習：更新をまたぐ局をなくす（設計メモ版158）のテスト。PyTorch が入っていないときは飛ばす。

- 1回の更新で使う局は、同じ重み（その回の番号）だけで、最初から最後まで打たれる。
- 学習の pump の後、枠は空。止めた対局は、局の区切りにいる。
- 止めて続けても、局の結果の合計は「実際の最終的なポイント − 最初の予測」。
- 1局だけの対局では、止めて再開しても、続けて回したのと同じ重みになる。
- ミニバッチの端数は、小さければ1つ前に混ぜる。
"""

import json
import os

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import load_checkpoint  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.features import Normalizer  # noqa: E402
from riichienv.ai.game import ChoiceReq, OutcomeReq, PastReq, PushReq  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.outcome import OutcomeModel, save_outcome  # noqa: E402
from riichienv.ai.ppo import make_optimizer, minibatch_bounds, ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402

CFG = AiConfig(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=6,
    minibatch_turns=64,
    epochs=1,
    batch_decisions=400,
    eval_every=0,
    save_every=1000,
    snapshot_every=0,
    outcome_hidden=16,
    outcome_layers=2,
    past_self_prob=1.0,
)
NORM = Normalizer(riichi_sticks=1.0, honba=1.0, score=10000.0)


def cfg_of(**kw) -> AiConfig:
    return AiConfig(**{**CFG.__dict__, **kw})


class TaggedActor(Actor):
    """本物の Actor の答えのうち、価値と logp を、何回目の pump かの番号（`tag`）に置き換える。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tag = 0.0

    def answer(self, requests):
        answers = super().answer(requests)
        out = []
        for r, a in zip(requests, answers):
            inner = r.req if isinstance(r, PastReq) else r
            if isinstance(inner, PushReq | ChoiceReq):
                out.append((a[0], self.tag))
            else:
                out.append(a)
        return out


def make_runner(weights, use_past, total=None, seed=0, n_envs=6, keep_ended=True):
    torch.manual_seed(0)
    models = AiModels(CFG)
    past = AiModels(CFG).eval() if use_past else None
    outcome = OutcomeModel.from_config(CFG)
    actor = TaggedActor(models, "cpu", torch.Generator().manual_seed(seed), False, outcome=outcome, past=past)
    factory = make_game_factory(
        CFG, NORM, seed, total, weights, need_outcome=weights is not None, use_past=use_past, keep_samples=False
    )
    return Runner(actor, n_envs, factory, keep_ended=keep_ended)


def check_clean_boundary(runner):
    """学習の pump の後：枠は空。止めた対局は、手番の記録が空で、待っているお願いが OutcomeReq ではない。"""
    assert runner.slots == []
    for game, _, req, fresh in runner.parked:
        assert game.multi and fresh
        assert game.turns == [] and game._turn is None and game.outbox == []
        assert not isinstance(req, OutcomeReq)


def check_one_tag(units, tag):
    n = 0
    for u in units:
        for t in u.turns:
            assert t.value == tag
            assert all(d.logp == tag for d in t.decisions)
            n += len(t.decisions)
    return n


CASES = {
    "single": (None, False),  # 段階1：game_mode の1局だけ
    "east": ((0.0, 1.0, 0.0), False),
    "half": ((0.0, 0.0, 1.0), False),
    "mixed": ((1.0, 1.0, 1.0), False),  # 長さを混ぜた設定
    "past": ((0.0, 1.0, 1.0), True),  # 過去の自分あり
}


@pytest.mark.parametrize("name", list(CASES))
def test_one_update_uses_one_policy_only(name):
    weights, use_past = CASES[name]
    runner = make_runner(weights, use_past)
    total_parked = 0
    for k in range(1, 7):
        runner.actor.tag = float(k)
        units = runner.pump(learn_decisions=150)
        assert check_one_tag(units, float(k)) > 0
        check_clean_boundary(runner)
        total_parked += len(runner.parked)
        assert runner.last_pump["chosen"] >= 150
        assert runner.last_pump["parked"] == len(runner.parked)
        if name == "single":
            assert runner.parked == []
    if name != "single":
        assert total_parked > 0  # 止めた対局が、実際に次の回に回っている


def test_old_collection_mixes_policies_in_a_turn():
    """（確かめの確かめ）従来の集め方（decisions_target）では、局に複数の番号が混ざる。"""
    runner = make_runner((0.0, 1.0, 1.0), False)
    mixed = False
    for k in range(1, 7):
        runner.actor.tag = float(k)
        for u in runner.pump(decisions_target=150):
            tags = {t.value for t in u.turns} | {d.logp for t in u.turns for d in t.decisions}
            mixed |= len(tags) > 1
    assert mixed


def test_pump_without_new_argument_keeps_old_behaviour():
    runner = make_runner(None, False, total=5)
    units = runner.pump()
    assert len(units) == 5 and runner.slots == [] and runner.parked == []


def test_segments_sum_to_final_minus_initial_prediction_across_pumps():
    runner = make_runner((0.0, 1.0, 1.0), True, total=6, seed=2)
    segments = []
    k = 0
    while True:
        k += 1
        runner.actor.tag = float(k)
        segments += runner.pump(learn_decisions=60)
        check_clean_boundary(runner)
        if runner.index >= 6 and not runner.parked:
            break
        assert k < 200
    assert k > 2  # 何回かの pump をまたいでいる
    assert len(runner.ended) == 6
    for g in runner.ended:
        assert sum(g.rewards) == pytest.approx(g.result.final_points - g.predictions[0], abs=1e-4)
        assert len(g.rewards) == len(g.starts) == len(g.predictions)
    assert len(segments) == sum(len(g.rewards) for g in runner.ended)


def prepare(folder, cfg, mixed=False):
    os.makedirs(folder, exist_ok=True)
    NORM.save(os.path.join(folder, "normalization.json"))
    if mixed:
        torch.manual_seed(0)
        save_outcome(os.path.join(folder, "outcome.pt"), OutcomeModel.from_config(cfg), cfg, NORM)
    return str(folder)


def test_stop_discards_parked_games_and_logs_them(tmp_path):
    cfg = cfg_of(mix_east=1.0, mix_single=0.0, mix_half=0.0, batch_decisions=100)
    folder = prepare(tmp_path / "run", cfg, mixed=True)
    train_mod.train(cfg, folder, max_updates=3, log=lambda *_: None)
    with open(os.path.join(folder, "log.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    updates = [r for r in rows if "event" not in r]
    assert all("finish_sec" in r and "parked" in r for r in updates)
    assert updates[-1]["parked"] > 0
    (d,) = [r for r in rows if r.get("event") == "parked_discarded"]
    assert d["count"] == updates[-1]["parked"]


def test_game_mode_east_without_mix_is_refused_at_start(tmp_path):
    cfg = cfg_of(game_mode="4p-east")
    folder = prepare(tmp_path / "run", cfg)
    with pytest.raises(SystemExit, match="mix"):
        train_mod.train(cfg, folder, max_updates=1, log=lambda *_: None)


def test_warning_for_too_many_envs(tmp_path):
    for n_envs, expect in ((150, False), (164, True)):  # 8192 × 15% ÷ 7.5 = 163.8
        cfg = cfg_of(n_envs=n_envs, batch_decisions=8192)
        folder = prepare(tmp_path / f"run{n_envs}", cfg)
        lines: list[str] = []
        train_mod.train(cfg, folder, max_updates=0, log=lines.append)
        assert any("警告：同時に進める対局が多い" in x for x in lines) == expect


def test_resume_gives_the_same_weights_as_running_straight(tmp_path):
    cfg = cfg_of(batch_decisions=200, device="cpu")
    results = []
    for name, plan in (("straight", [4]), ("resumed", [2, 2])):
        folder = prepare(tmp_path / name, cfg)
        for i, n in enumerate(plan):
            train_mod.train(cfg, folder, resume=i > 0, max_updates=n, log=lambda *_: None)
        results.append(load_checkpoint(os.path.join(folder, "checkpoint.pt")))
    a, b = results
    for key, value in a["models"].items():
        assert torch.equal(value, b["models"][key]), key


def test_minibatch_remainder_is_merged_when_small():
    assert minibatch_bounds(512, 512) == [(0, 512)]
    assert minibatch_bounds(100, 512) == [(0, 100)]  # 全体が小さいときは1つ
    assert minibatch_bounds(1024, 512) == [(0, 512), (512, 1024)]
    assert minibatch_bounds(1024 + 255, 512) == [(0, 512), (512, 1279)]  # 半分未満：混ぜる
    assert minibatch_bounds(1024 + 256, 512) == [(0, 512), (512, 1024), (1024, 1280)]  # 半分ちょうど：混ぜない
    assert minibatch_bounds(1, 512) == [(0, 1)]
    assert sum(e - s for s, e in minibatch_bounds(1300, 512)) == 1300


def test_ppo_update_uses_merged_minibatches():
    runner = make_runner(None, False, total=12, keep_ended=False)
    games = runner.pump()
    n_turns = sum(len(g.turns) for g in games)
    size = max((n_turns - 3) // 2, 4)  # n_turns = 2×size + 3 以上：最後の端数は半分未満
    cfg = cfg_of(minibatch_turns=size, target_kl=0.0, epochs=1)
    expect = len(minibatch_bounds(n_turns, size))
    assert expect == 2
    models = AiModels(CFG)
    info = ppo_update(models, make_optimizer(models, cfg), games, cfg, "cpu", np.random.default_rng(0))
    assert info["steps"] == expect
