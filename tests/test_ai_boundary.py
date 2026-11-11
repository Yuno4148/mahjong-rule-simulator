"""対局AIの学習：更新をまたぐ局をなくす（設計メモ版158）のテスト。PyTorch が入っていないときは飛ばす。

- 1回の更新で使う局は、同じ重み（その回の番号）だけで、最初から最後まで打たれる。
- 学習の pump の後、枠は空。止めた対局は、局の区切りにいる。
- 止めて続けても、局の結果の合計は「実際の最終的なポイント − 最初の予測」。
- 1局だけの対局では、止めて再開しても、続けて回したのと同じ重みになる。
- 同時に進める対局の数（n_envs）によらない。
- ミニバッチの端数は、小さければ1つ前に混ぜる。

（2026-11-11 改訂：学習の相手が自分と同じモデルになった（設計メモ版160）ので、過去の世代の席がある卓でも、
同じことを確かめる。判断の記録は最新の席の `Segment` だけ。）
"""

import json
import os
from functools import partial

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import load_checkpoint  # noqa: E402
from riichienv.ai.game import ChoiceReq, KyokuReq, PushReq  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.outcome import OutcomeModel  # noqa: E402
from riichienv.ai.ppo import make_optimizer, minibatch_bounds, ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402
from riichienv.ai.seating import LATEST, SeatContext  # noqa: E402

from .conftest import NORM, prepare  # noqa: E402
from .conftest import cfg_of as small_cfg  # noqa: E402

cfg_of = partial(small_cfg, n_envs=6, latest_prob=0.5)  # 過去の世代の席が、すぐに出てくるように
CFG = cfg_of()
GENS = (101, 102, 103, 104)  # テストで使う過去の世代（更新の番号）。更新ごとに、この中から2つが使われる
GEN_TAG = 1000.0  # 過去の世代の席のお願いへの答えの印（世代の番号を足す）


class TaggedActor(Actor):
    """本物の Actor の答えのうち、価値と logp を、何回目の pump かの番号（`tag`）に置き換える。

    最新の重みへのお願いは `tag`、過去の世代へのお願いは `GEN_TAG + 世代の番号`。お願いの重みの名前を控える。
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tag = 0.0
        self.seen: set = set()

    def answer(self, requests):
        answers = super().answer(requests)
        out = []
        for r, a in zip(requests, answers):
            if isinstance(r, PushReq | ChoiceReq):
                self.seen.add(r.weights)
                out.append((a[0], self.tag if r.weights == LATEST else GEN_TAG + r.weights))
            else:
                out.append(a)
        return out


def make_runner(weights, gens=(), mixed=False, total=None, seed=0, n_envs=6, cfg=CFG):
    torch.manual_seed(0)
    models = AiModels(cfg)
    gen_models = {g: AiModels(cfg).eval() for g in gens}
    outcome = OutcomeModel.from_config(cfg)
    actor = TaggedActor(models, "cpu", torch.Generator().manual_seed(seed), False, outcome=outcome)
    ctx = SeatContext(1, ())
    ctx.pool = gen_models  # テストが、更新ごとに使う世代を入れ替えるための入れ物
    use_generations(actor, ctx, 1)
    factory = make_game_factory(
        cfg, NORM, seed, total, weights, need_outcome=weights is not None, keep_samples=False, mixed=mixed, ctx=ctx
    )
    ended = []
    runner = Runner(actor, n_envs, factory, on_game=ended.append)
    runner.ctx, runner.ended = ctx, ended
    return runner


def use_generations(actor, ctx, update):
    """更新 `update` で使う世代を入れ替える（更新ごとに、GENS の中から2つ。席の決め方と Actor の両方）。"""
    pool = ctx.pool
    chosen = tuple(g for g in pool if (g - 101) // 2 == update % 2)[:2] if pool else ()
    ctx.update, ctx.gens = update, chosen
    actor.set_gens({g: pool[g] for g in chosen})
    actor.seen = set()
    return chosen


def check_clean_boundary(runner):
    """学習の pump の後：枠は空。止めた対局は、局の区切り（席を決める前）にいて、席も手番の記録もない。"""
    assert runner.slots == []
    for game, _, req, fresh in runner.parked:
        assert game.multi and fresh
        assert game.outbox == [] and game.seats == {}
        assert isinstance(req, KyokuReq)


def check_one_tag(units, tag):
    n = 0
    for u in units:
        for t in u.turns:
            assert t.value == tag
            assert all(d.logp == tag for d in t.decisions)
            n += len(t.decisions)
    return n


# 名前: (対局の長さの割合, 過去の世代, 席を混ぜるか)
CASES = {
    "single": (None, (), False),  # 段階1：game_mode の1局だけ。1席が最新、3席が機械
    "east": ((0.0, 1.0, 0.0), (), False),
    "half": ((0.0, 0.0, 1.0), (), False),
    "mixed": ((1.0, 1.0, 1.0), (), False),  # 長さを混ぜた設定
    "selfplay": ((0.0, 1.0, 1.0), (), True),  # 4席とも最新（過去の世代がまだない）
    "gens": ((0.0, 1.0, 1.0), GENS, True),  # 最新と過去の世代が混ざる卓
    "gens-single": (None, GENS, True),
}


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=() if n in ("single", "gens") else pytest.mark.slow) for n in CASES]
)
def test_one_update_uses_one_policy_only(name):
    weights, gens, mixed = CASES[name]
    runner = make_runner(weights, gens, mixed)
    total_parked = 0
    seen_all: set = set()
    for k in range(1, 7):
        runner.actor.tag = float(k)
        current = use_generations(runner.actor, runner.ctx, k)  # 更新ごとに、使う世代が変わる
        units = runner.pump(learn_decisions=150)
        assert check_one_tag(units, float(k)) > 0
        assert runner.actor.seen <= {LATEST, *current}  # 前の更新の世代の席が、次の更新に持ち越されない
        seen_all |= runner.actor.seen
        check_clean_boundary(runner)
        total_parked += len(runner.parked)
        assert runner.last_pump["chosen"] >= 150
        assert runner.last_pump["parked"] == len(runner.parked)
        if name.endswith("single"):
            assert runner.parked == []
    if not name.endswith("single"):
        assert total_parked > 0  # 止めた対局が、実際に次の回に回っている
    if gens:
        assert len(seen_all - {LATEST}) >= 3  # 過去の世代の席も、実際に座っている（更新ごとに違う世代）
    else:
        assert seen_all == {LATEST}


@pytest.mark.parametrize("n_envs", [8, pytest.param(128, marks=pytest.mark.slow)])
@pytest.mark.parametrize("name", ["single", "gens"])
def test_one_policy_only_for_any_number_of_envs(name, n_envs):
    weights, gens, mixed = CASES[name]
    runner = make_runner(weights, gens, mixed, n_envs=n_envs)
    for k in range(1, 3):
        runner.actor.tag = float(k)
        use_generations(runner.actor, runner.ctx, k)
        units = runner.pump(learn_decisions=300)
        assert check_one_tag(units, float(k)) > 0
        check_clean_boundary(runner)
        assert runner.last_pump["chosen"] >= 300


@pytest.mark.slow  # (C) 段階2（東風戦）の通し
def test_stop_discards_parked_games_and_logs_them_and_the_watch_values_are_recorded(tmp_path):
    cfg = cfg_of(mix_east=1.0, mix_single=0.0, mix_half=0.0, batch_decisions=200, gen_every=1, latest_prob=0.4)
    folder = prepare(tmp_path / "run", cfg, mixed=True)
    train_mod.train(cfg, folder, max_updates=2, log=lambda *_: None)
    with open(os.path.join(folder, "log.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    updates = [r for r in rows if "event" not in r]
    assert len(updates) == 2 and all("finish_sec" in r and "parked" in r for r in updates)
    assert updates[-1]["parked"] > 0
    (d,) = [r for r in rows if r.get("event") == "parked_discarded"]
    assert d["count"] == updates[-1]["parked"]
    for r in updates:  # 見張りの値
        assert {"kyokus", "seats", "draw_rate", "zero_rate", "win_rate", "tenpai_rate", "deal_in_rate"} <= set(r)
        assert {"riichi_rate", "calls_per_seat", "delta_latest", "delta_gen", "outcome_nmse", "alerts", "gens"} <= set(
            r
        )
        assert r["seats"] >= r["kyokus"] > 0  # 更新に入った局の数と、記録した席の数
        assert any(k.startswith("entropy_") for k in r)
    assert updates[0]["gens"] == [] and updates[0]["delta_latest"] is None  # 過去の世代がまだない：混ざった卓がない
    assert updates[-1]["gens"] == [1] and updates[-1]["gen_seats"] > 0 and updates[-1]["delta_gen"] is not None
    assert (updates[-1]["games_total"], updates[-1]["decisions_total"]) > (
        updates[0]["games_total"],
        updates[0]["decisions_total"],
    )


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


@pytest.mark.slow  # (B) 世代を残す（更新2で世代1が相手に混ざる）。世代なしは、(A) と部品のテストに任せる
def test_resume_gives_the_same_weights_as_running_straight(tmp_path):
    cfg = cfg_of(batch_decisions=200, device="cpu", gen_every=1)
    results = []
    for name, plan in (("straight", [2]), ("resumed", [1, 1])):
        folder = prepare(tmp_path / name, cfg)
        for i, n in enumerate(plan):
            train_mod.train(cfg, folder, resume=i > 0, max_updates=n, log=lambda *_: None)
        results.append(load_checkpoint(os.path.join(folder, "checkpoint.pt")))
    a, b = results
    for key, value in a["models"].items():
        assert torch.equal(value, b["models"][key]), key


@pytest.mark.slow
def test_per_game_results_do_not_depend_on_n_envs():
    """同時に進める対局の数を変えても、決まった山の対局の結果（Segment ごとの結果）は変わらない（greedy）。"""
    got = []
    for n_envs in (8, 128):
        torch.manual_seed(0)
        models = AiModels(CFG)
        factory = make_game_factory(CFG, NORM, 7, 24, None, mixed=False)
        ended = []
        runner = Runner(Actor(models, "cpu", None, True), n_envs, factory, on_game=ended.append)
        segments = runner.pump()
        got.append(sorted((s.seed, s.seat, s.kyoku, round(s.reward, 6), s.n_decisions()) for s in segments))
        assert len(ended) == 24
    assert got[0] == got[1]


def test_minibatch_remainder_is_merged_when_small():
    assert minibatch_bounds(512, 512) == [(0, 512)]
    assert minibatch_bounds(100, 512) == [(0, 100)]  # 全体が小さいときは1つ
    assert minibatch_bounds(1024, 512) == [(0, 512), (512, 1024)]
    assert minibatch_bounds(1024 + 255, 512) == [(0, 512), (512, 1279)]  # 半分未満：混ぜる
    assert minibatch_bounds(1024 + 256, 512) == [(0, 512), (512, 1024), (1024, 1280)]  # 半分ちょうど：混ぜない
    assert minibatch_bounds(1, 512) == [(0, 1)]
    assert sum(e - s for s, e in minibatch_bounds(1300, 512)) == 1300


def test_ppo_update_uses_merged_minibatches():
    runner = make_runner(None, (), total=12)
    games = runner.pump()
    n_turns = sum(len(g.turns) for g in games)
    size = max((n_turns - 3) // 2, 4)  # n_turns = 2×size + 3 以上：最後の端数は半分未満
    cfg = cfg_of(minibatch_turns=size, target_kl=0.0, epochs=1)
    expect = len(minibatch_bounds(n_turns, size))
    assert expect == 2
    models = AiModels(CFG)
    info = ppo_update(models, make_optimizer(models, cfg), games, cfg, "cpu", np.random.default_rng(0))
    assert info["steps"] == expect
