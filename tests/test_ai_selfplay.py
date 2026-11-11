"""対局AIの学習の相手を、自分と同じモデル（最新と過去の世代を混ぜる）にする仕組みのテスト（設計メモ版160）。

席の決め方・卓と席の分け方・世代の保存と選び方・見張りの値と警報。PyTorch が入っていないときは飛ばす。
学習中の表示（設計メモ版161）のテストは tests/test_ai_display.py。
"""

import json
import os
import platform
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv.ai import generations as gen_mod  # noqa: E402
from riichienv.ai import outcome as outcome_mod  # noqa: E402
from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import load_checkpoint  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.features import Normalizer, outcome_features  # noqa: E402
from riichienv.ai.game import ChoiceReq, Game, PushReq, Seat, Segment  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.monitor import summarize_segments  # noqa: E402
from riichienv.ai.outcome import OutcomeModel, save_outcome  # noqa: E402
from riichienv.ai.ppo import make_optimizer, ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402
from riichienv.ai.seating import LATEST, MACHINE, SeatContext, decide_seats  # noqa: E402

CFG = AiConfig(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=8,
    minibatch_turns=64,
    epochs=1,
    batch_decisions=300,
    eval_every=0,
    save_every=1000,
    snapshot_every=0,
    outcome_hidden=16,
    outcome_layers=2,
)
NORM = Normalizer(riichi_sticks=1.0, honba=1.0, score=10000.0)
GOLDEN = os.path.join(os.path.dirname(__file__), "data", "ai_selfplay_golden.json")


def cfg_of(**kw) -> AiConfig:
    return AiConfig(**{**CFG.__dict__, **kw})


def prepare(folder, cfg: AiConfig, mixed: bool = False) -> str:
    os.makedirs(folder, exist_ok=True)
    NORM.save(os.path.join(folder, "normalization.json"))
    if mixed:
        torch.manual_seed(0)
        save_outcome(os.path.join(folder, "outcome.pt"), OutcomeModel.from_config(cfg), cfg, NORM)
    return str(folder)


def read_log(folder, name="log.jsonl"):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- 3-1. 直す前と同じ結果になること（1席が最新、3席が機械） ----

GOLDEN_RUNS = (("single", 24, (1.0, 0.0, 0.0)), ("east", 4, (0.0, 1.0, 0.0)), ("half", 2, (0.0, 0.0, 1.0)))


@pytest.mark.skipif(
    not (sys.platform == "linux" and platform.machine() == "x86_64"),
    reason="控えは Linux x86_64 の CPU で取った値（端末が違うと、浮動小数の丸めで山の進みが変わりうる）",
)
@pytest.mark.parametrize("mode,games,weights", GOLDEN_RUNS)
def test_one_latest_three_machines_gives_the_same_result_as_before(mode, games, weights):
    """直す前（13200b2）で控えた GameResult と判断・手番の数が、直した後と同じ（評価・目標の判定が変わらない）。"""
    with open(GOLDEN, encoding="utf-8") as f:
        golden = json.load(f)[f"{mode}-greedy-keep"]
    cfg = AiConfig(width=32, layers=1, heads=2, ff=64, n_envs=8, outcome_hidden=16, outcome_layers=2)
    torch.manual_seed(0)
    models, outcome = AiModels(cfg), OutcomeModel.from_config(cfg)
    results = []
    factory = make_game_factory(cfg, NORM, 5000, games, weights, need_outcome=mode != "single")
    runner = Runner(
        Actor(models, "cpu", torch.Generator().manual_seed(1), True, outcome=outcome),
        6,
        factory,
        on_game=lambda g: results.append(g.result),
    )
    runner.pump()
    results.sort(key=lambda r: r.seed)
    assert runner.stats["decisions"] == golden["decisions"] and runner.stats["turns"] == golden["turns"]
    assert len(results) == golden["games"]
    for r, g in zip(results, golden["results"]):
        assert (r.seed, r.learner, r.win, r.deal_in, r.tenpai, r.riichi, r.calls) == (
            g["seed"],
            g["learner"],
            g["win"],
            g["deal_in"],
            g["tenpai"],
            g["riichi"],
            g["calls"],
        )
        assert r.delta == pytest.approx(g["delta"]) and r.final_points == pytest.approx(g["final_points"])
        assert [list(map(float, k)) for k in r.kyokus] == g["kyokus"]
        assert len(r.samples) == g["n_samples"] and sum(r.samples.push) == pytest.approx(g["push_sum"], abs=1e-3)


# ---- 3-2. 4席が最新の1局だけの対局 ----


def test_four_latest_single_game_gives_four_segments_and_loses_only_the_sticks():
    cfg = cfg_of()
    torch.manual_seed(0)
    models = AiModels(cfg)
    for seed in range(6):
        game = Game(seed, seed % 4, NORM, seating=lambda k: (LATEST,) * 4)
        runner = Runner(
            Actor(models, "cpu", torch.Generator().manual_seed(seed), False), 1, lambda i, g=game: g if i == 0 else None
        )
        segments = runner.pump()
        assert sorted(s.seat for s in segments) == [0, 1, 2, 3]
        assert all(s.scale_key == "reward_scale" and s.kyoku == 0 for s in segments)
        total = round(sum(s.score_delta for s in segments) * 1000)
        # 素点の増減の合計は、卓に残った供託（リーチ棒）の分だけ負（0 以下で、1000 の倍数）
        assert total == sum(game.final_scores) - 4 * 25000 <= 0 and total % 1000 == 0
        assert sum(s.reward for s in segments) == pytest.approx(total / 1000)
        assert game.result is not None and game.result.delta == pytest.approx(segments[game.learner].score_delta)


# ---- 3-3. 過去の世代の席の扱い ----


class SpyActor(Actor):
    """お願いと答えを控える。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log: list = []

    def answer(self, requests):
        answers = super().answer(requests)
        self.log += list(zip(requests, answers))
        return answers


def test_generation_seat_emits_no_segment_and_is_answered_with_its_own_weights():
    torch.manual_seed(0)
    latest = AiModels(CFG)
    torch.manual_seed(1)
    other = AiModels(CFG).eval()  # わざと、最新と違う重みを置く
    actor = SpyActor(latest, "cpu", torch.Generator().manual_seed(0), False, gens={7: other})
    game = Game(3, 0, NORM, seating=lambda k: (LATEST, 7, MACHINE, MACHINE))
    segments = Runner(actor, 1, lambda i: game if i == 0 else None).pump()
    assert segments and {s.seat for s in segments} == {0}  # 過去の世代（席1）は Segment を出さない
    to_gen = [(r, a) for r, a in actor.log if isinstance(r, PushReq | ChoiceReq) and r.weights == 7]
    assert any(isinstance(r, PushReq) for r, _ in to_gen)  # 席1は実際に判断している
    assert {r.weights for r, _ in actor.log} == {LATEST, 7}
    differs = 0
    for r, a in to_gen:
        if not isinstance(r, PushReq):
            continue
        as_other = Actor(other, "cpu", None, True).answer([PushReq(r.rec, r.cand, LATEST)])[0]
        as_latest = Actor(latest, "cpu", None, True).answer([PushReq(r.rec, r.cand, LATEST)])[0]
        assert a == as_other  # その世代の重みで答えている
        differs += a != as_latest
    assert differs > 0  # 最新の重みで答えたのでは、答えが違う（見分けられている）


def test_request_for_a_weight_outside_the_updates_set_is_refused():
    actor = Actor(AiModels(CFG), "cpu", None, True, gens={7: AiModels(CFG)})
    rec = None
    game = Game(3, 0, NORM, seating=lambda k: (LATEST, 7, MACHINE, MACHINE))
    gen = game.play()
    req = next(gen)
    assert isinstance(req, PushReq)
    rec = req.rec
    assert actor.answer([PushReq(rec, req.cand, 7)])  # その更新の世代
    with pytest.raises(RuntimeError, match="世代 8 の重みがない"):
        actor.answer([PushReq(rec, req.cand, 8)])  # 選んでいない世代：答えない


def test_seat_of_a_generation_does_not_record_and_learner_must_be_latest():
    seat = Seat(1, NORM, 7)
    assert not seat.tracked and not seat.keep_turns
    assert Seat(1, NORM, LATEST).keep_turns and not Seat(1, NORM, LATEST, keep_turns=False).keep_turns
    game = Game(0, 0, NORM, seating=lambda k: (MACHINE, LATEST, LATEST, LATEST))
    with pytest.raises(RuntimeError, match="最新の重み"):
        next(game.play())


def test_learn_decisions_count_only_latest_seats():
    cfg = cfg_of()
    torch.manual_seed(0)
    actor = SpyActor(AiModels(cfg), "cpu", torch.Generator().manual_seed(0), False, gens={7: AiModels(cfg)})
    factory = make_game_factory(cfg, NORM, 0, None, mixed=True, ctx=SeatContext(1, (7,)))
    runner = Runner(actor, 6, factory)
    runner.pump(learn_decisions=100)
    latest = sum(1 for r, _ in actor.log if isinstance(r, ChoiceReq) and r.weights == LATEST)
    gen = sum(1 for r, _ in actor.log if isinstance(r, ChoiceReq) and r.weights == 7)
    assert runner.last_pump["chosen"] == latest >= 100 and gen > 0


# ---- 3-4. 使う重みの範囲 ----


def test_weights_used_in_an_update_stay_inside_latest_and_the_updates_generations(tmp_path, monkeypatch):
    cfg = cfg_of(gen_every=1, batch_decisions=150, latest_prob=0.3, gens_per_update=2)
    run = prepare(tmp_path / "run", cfg)
    seen: list[tuple[int, tuple, set]] = []
    orig_answer = Actor.answer

    def answer(self, requests):
        keys = seen[-1][2]
        keys |= {r.weights for r in requests if isinstance(r, PushReq | ChoiceReq)}
        return orig_answer(self, requests)

    orig_choose = train_mod.Trainer.choose_generations

    def choose(self):
        chosen = orig_choose(self)
        seen.append((self.ctx.update, chosen, set()))
        return chosen

    monkeypatch.setattr(Actor, "answer", answer)
    monkeypatch.setattr(train_mod.Trainer, "choose_generations", choose)
    train_mod.train(cfg, run, max_updates=6, log=lambda *_: None)
    assert len(seen) == 6
    for number, chosen, keys in seen:
        assert all(g < number for g in chosen) and len(chosen) == min(2, number - 1)  # 残したばかりの世代は次の更新から
        assert keys <= {LATEST, *chosen}, (number, chosen, keys)
    assert any(len(keys) > 1 for _, _, keys in seen)  # 過去の世代の席が、実際に座っている
    rows = [r for r in read_log(run) if "event" not in r]
    assert [r["gens"] for r in rows] == [list(c) for _, c, _ in seen]


# ---- 3-5. 残す世代の決め方と選び方 ----


def test_decide_seats_follows_the_rules():
    cfg = AiConfig(seed=3)
    gens = (20, 40)
    assert decide_seats(cfg, 2, 9, 0, 5, (), mixed=False) == (MACHINE, MACHINE, LATEST, MACHINE)
    assert decide_seats(cfg, 1, 9, 3, 5, (), mixed=True) == (LATEST,) * 4  # 過去の世代がまだない
    counts = {LATEST: 0, 20: 0, 40: 0}
    for game in range(400):
        for kyoku in range(4):
            kinds = decide_seats(cfg, game % 4, game, kyoku, 7, gens)
            assert kinds[game % 4] == LATEST  # 対局の番号を4で割った余りの席は、必ず最新
            for s, k in enumerate(kinds):
                if s != game % 4:
                    counts[k] += 1
    total = sum(counts.values())
    assert counts[LATEST] / total == pytest.approx(0.8, abs=0.03)
    assert counts[20] / total == pytest.approx(0.1, abs=0.03) and counts[40] / total == pytest.approx(0.1, abs=0.03)
    # 設定の seed・更新の番号・対局の番号・局の番号だけで決まる
    assert decide_seats(cfg, 0, 5, 2, 7, gens) == decide_seats(cfg, 0, 5, 2, 7, gens)
    varied = {decide_seats(cfg, 0, 5, k, 7, gens) for k in range(30)}
    assert len(varied) > 1
    assert len({decide_seats(cfg, 0, 5, 2, u, gens) for u in range(30)}) > 1
    assert len({decide_seats(AiConfig(seed=s), 0, 5, 2, 7, gens) for s in range(30)}) > 1


def test_keep_set_keeps_recent_and_old_hundreds():
    cfg = AiConfig()
    ups = list(range(20, 1001, 20))
    keep = gen_mod.keep_set(ups, cfg)
    assert keep == set(range(860, 1001, 20)) | set(range(100, 801, 100))  # 新しい8個 ＋ 古い100の倍数（最大8個）
    ups = list(range(20, 2001, 20))
    keep = gen_mod.keep_set(ups, cfg)
    assert keep == set(range(1860, 2001, 20)) | set(range(1100, 1801, 100))  # 古い100の倍数は新しい方から8個
    assert gen_mod.keep_set([20, 40], cfg) == {20, 40}
    assert gen_mod.keep_set(ups, AiConfig(gens_recent=2, gens_old=0)) == {1980, 2000}


def test_save_generation_prunes_and_skips_generation_zero(tmp_path):
    run = str(tmp_path)
    cfg = AiConfig(width=32, layers=1, heads=2, ff=64, gens_recent=3, gens_old=1, gen_old_every=100)
    models = AiModels(cfg)
    assert gen_mod.save_generation(run, models, 0, cfg) == [] and gen_mod.list_generations(run) == []
    for u in range(20, 421, 20):
        gen_mod.save_generation(run, models, u, cfg)
    # 新しい3個（380・400・420）と、それより古い100の倍数のうち新しい方の1個（300）
    assert gen_mod.list_generations(run) == [300, 380, 400, 420]
    assert sorted(os.listdir(gen_mod.gen_dir(run)))[0] == "gen_00000300.pt"
    payload = torch.load(gen_mod.gen_path(run, 420), map_location="cpu", weights_only=False)
    assert set(payload) == {"models", "update"} and payload["update"] == 420
    assert all(t.device.type == "cpu" for t in payload["models"].values())


def test_pick_generations_is_uniform_deterministic_and_never_newer_than_the_update():
    cfg = AiConfig(seed=1, gens_per_update=2)
    avail = [20, 40, 60, 80]
    assert gen_mod.pick_generations(cfg, 1, avail) == () and gen_mod.pick_generations(cfg, 50, []) == ()
    assert gen_mod.pick_generations(cfg, 30, avail) == (20,)  # 更新30は、20だけ選べる
    assert gen_mod.pick_generations(cfg, 60, avail) == gen_mod.pick_generations(cfg, 60, avail)
    for update in range(1, 120):
        picked = gen_mod.pick_generations(cfg, update, avail)
        assert all(g < update for g in picked) and len(set(picked)) == len(picked)
        assert len(picked) == min(2, sum(g < update for g in avail))
    counts = {g: 0 for g in avail}
    for update in range(100, 1100):
        for g in gen_mod.pick_generations(cfg, update, avail):
            counts[g] += 1
    assert all(abs(c - 500) < 60 for c in counts.values())  # 一様


def test_resume_drops_generations_newer_than_the_saved_update(tmp_path):
    cfg = cfg_of(gen_every=1, batch_decisions=120, device="cpu", save_every=1)
    run = prepare(tmp_path / "run", cfg)
    train_mod.train(cfg, run, max_updates=2, log=lambda *_: None)
    old = open(os.path.join(run, "checkpoint.pt"), "rb").read()  # 更新2の保存
    train_mod.train(cfg, run, resume=True, max_updates=2, log=lambda *_: None)
    assert gen_mod.list_generations(run) == [1, 2, 3, 4]
    with open(os.path.join(run, "checkpoint.pt"), "wb") as f:
        f.write(old)  # 更新2の保存に戻す（世代は4まである）
    lines: list[str] = []
    chosen: list = []
    orig = train_mod.Trainer.choose_generations

    def spy(self):
        out = orig(self)
        chosen.append((self.ctx.update, out))
        return out

    train_mod.Trainer.choose_generations = spy
    try:
        train_mod.train(cfg, run, resume=True, max_updates=1, log=lines.append)
    finally:
        train_mod.Trainer.choose_generations = orig
    assert any("より新しい世代 [3, 4] を消した" in x for x in lines)
    ((update, picked),) = chosen
    assert update == 3 and picked == (1, 2)  # 保存より新しい世代（3・4）は使わない
    assert gen_mod.list_generations(run) == [1, 2, 3]  # 3は、やり直した更新3の後に、また残した


def test_generation_pool_loads_weights_and_reuses_slots(tmp_path):
    run = str(tmp_path)
    cfg = AiConfig(width=32, layers=1, heads=2, ff=64)
    saved = {}
    for u in (20, 40, 60):
        torch.manual_seed(u)
        m = AiModels(cfg)
        gen_mod.save_generation(run, m, u, cfg)
        saved[u] = m
    pool = gen_mod.GenerationPool(run, lambda: AiModels(cfg).eval(), 2)
    got = pool.load((20, 40))
    assert set(got) == {20, 40}
    for u, m in got.items():
        for k, v in saved[u].state_dict().items():
            assert torch.equal(v, m.state_dict()[k])
    again = pool.load((40, 60))
    assert again[40] is got[40]  # 読んであるものは読み直さない（入れ物を使い回す）
    assert again[60] is got[20]
    for k, v in saved[60].state_dict().items():
        assert torch.equal(v, again[60].state_dict()[k])


# ---- 3-6. 東風戦・半荘戦での局の結果（席が入れ替わっても、その席から見た予測の差） ----


@pytest.mark.parametrize("mode", [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_segment_reward_is_the_prediction_difference_seen_from_that_seat(mode):
    cfg = cfg_of(latest_prob=0.5)
    torch.manual_seed(0)
    models = AiModels(cfg)
    outcome = OutcomeModel.from_config(cfg)
    gens = {7: AiModels(cfg).eval(), 9: AiModels(cfg).eval()}
    ctx = SeatContext(1, (7, 9))
    factory = make_game_factory(cfg, NORM, 4, 4, mode, need_outcome=True, mixed=True, ctx=ctx)
    runner = Runner(
        Actor(models, "cpu", torch.Generator().manual_seed(0), False, outcome=outcome, gens=gens), 4, factory
    )
    segments = runner.pump()
    by_seed = {g.seed: g for g in runner.ended}
    swapped = 0
    for seed, g in by_seed.items():
        x = np.stack([[outcome_features(start, s, NORM) for s in range(4)] for start in g.starts])
        pred = outcome.predict(torch.from_numpy(x.reshape(-1, x.shape[-1])))[:, 0].reshape(len(g.starts), 4).numpy()
        mine = [s for s in segments if s.seed == seed]
        for s in mine:
            after = pred[s.kyoku + 1][s.seat] if s.kyoku + 1 < len(g.starts) else g.final_abs[s.seat]
            assert s.reward == pytest.approx(
                after - pred[s.kyoku][s.seat], abs=1e-4
            )  # 最後の局は、実際の最終的なポイント
            assert s.scale_key == "final_reward_scale"
        kyokus_of = {seat: {s.kyoku for s in mine if s.seat == seat} for seat in range(4)}
        swapped += sum(
            len(ks) != len(g.starts) for ks in kyokus_of.values()
        )  # 席が入れ替わった（途中で最新でなくなった）
        assert kyokus_of[g.learner] == set(range(len(g.starts)))  # 学ぶ側は、全部の局で最新
    assert swapped > 0  # このテストは、席が入れ替わる卓を含んでいる


# ---- 3-7. 見張りの値と警報 ----


def seg(seat=0, kyoku=0, delta=0.0, drawn=False, win=False, mixed=False, others=(), err2=None, **kw):
    return Segment(
        1,
        seat,
        [],
        delta,
        "reward_scale",
        delta,
        kyoku,
        win,
        kw.get("deal_in", False),
        False,
        False,
        0,
        drawn,
        mixed,
        others,
        err2,
    )


def test_summarize_segments_aggregates_by_seat_and_kyoku():
    segs = [
        seg(0, 0, 2.0, drawn=False, win=True, mixed=True, others=(-1.0, -1.0)),
        seg(1, 0, -1.0, mixed=True),
        seg(0, 1, 0.0, drawn=True),
        seg(2, 1, 0.0, drawn=True, err2=4.0),
    ]
    w = summarize_segments(segs, outcome_scale=2.0)
    assert (w["kyokus"], w["seats"]) == (2, 4)
    assert w["draw_rate"] == 0.5  # 局ごと：2局のうち1局が流局
    assert w["zero_rate"] == 0.5 and w["win_rate"] == 0.25
    assert w["delta_latest"] == pytest.approx(0.5) and w["delta_gen"] == pytest.approx(-1.0)  # 混ざった卓だけ
    assert (w["mixed_seats"], w["gen_seats"]) == (2, 2)
    assert w["outcome_mse"] == 4.0 and w["outcome_nmse"] == 1.0 and w["outcome_games"] == 1
    empty = summarize_segments([])
    assert empty["seats"] == 0 and empty["draw_rate"] is None and empty["delta_latest"] is None


def test_per_kind_entropy_is_weighted_by_decisions():
    runner = Runner(
        Actor(AiModels(CFG), "cpu", torch.Generator().manual_seed(0), False),
        8,
        make_game_factory(CFG, NORM, 0, 16, mixed=True),
    )
    segments = runner.pump()
    models = AiModels(CFG)
    info = ppo_update(models, make_optimizer(models, CFG), segments, CFG, "cpu", np.random.default_rng(0))
    kinds = {k[len("entropy_") :] for k in info if k.startswith("entropy_")}
    assert "discard" in kinds and kinds <= {"discard", "call", "riichi", "kan", "kyushu"}
    assert all(info[f"entropy_{k}"] > 0 for k in kinds)
    assert not [k for k in info if k.startswith(("ent_sum_", "ent_n_"))]  # 途中の集計は記録に残らない


def test_training_records_the_watch_values(tmp_path):
    cfg = cfg_of(gen_every=1, batch_decisions=200, mix_east=1.0, mix_single=0.0, mix_half=0.0, latest_prob=0.4)
    run = prepare(tmp_path / "run", cfg, mixed=True)
    train_mod.train(cfg, run, max_updates=4, log=lambda *_: None)
    rows = [r for r in read_log(run) if "event" not in r]
    assert len(rows) == 4
    for r in rows:
        assert {
            "kyokus",
            "seats",
            "draw_rate",
            "zero_rate",
            "win_rate",
            "tenpai_rate",
            "deal_in_rate",
            "riichi_rate",
        } <= set(r)
        assert {"calls_per_seat", "delta_latest", "delta_gen", "outcome_nmse", "alerts", "gens"} <= set(r)
        assert r["seats"] >= r["kyokus"] > 0  # 更新に入った局の数と、記録した席の数
        assert any(k.startswith("entropy_") for k in r)
    assert rows[0]["gens"] == [] and rows[0]["delta_latest"] is None  # 過去の世代がまだない：混ざった卓がない
    assert rows[-1]["gens"] and rows[-1]["gen_seats"] > 0 and rows[-1]["delta_gen"] is not None
    assert (rows[-1]["games_total"], rows[-1]["decisions_total"]) > (rows[0]["games_total"], rows[0]["decisions_total"])


# ---- 3-8. 設定 ----


def test_config_replaces_past_self_and_reads_old_saved_configs():
    cfg = AiConfig()
    assert (cfg.latest_prob, cfg.gen_every, cfg.gens_recent, cfg.gens_old, cfg.gen_old_every, cfg.gens_per_update) == (
        0.8,
        20,
        8,
        8,
        100,
        2,
    )
    assert (
        not hasattr(cfg, "past_self") and not hasattr(cfg, "past_self_prob") and not hasattr(cfg, "past_snapshot_every")
    )
    old = json.loads(cfg.to_json())
    old.update({"past_self": True, "past_self_prob": 0.5, "past_snapshot_every": 10, "unknown_future_field": 1})
    loaded = AiConfig.from_dict(old)  # 古い保存の設定も読める（知らない項目は捨てる）
    assert loaded == cfg


def test_command_line_overrides_the_new_settings(tmp_path):
    cfg = cfg_of()
    run = prepare(tmp_path / "run", cfg)
    train_mod.main(
        [
            "--out",
            run,
            "--max-updates",
            "1",
            "--width",
            "32",
            "--layers",
            "1",
            "--heads",
            "2",
            "--ff",
            "64",
            "--n-envs",
            "4",
            "--batch-decisions",
            "100",
            "--latest-prob",
            "0.6",
            "--gen-every",
            "1",
            "--eval-every",
            "0",
            "--minibatch-turns",
            "64",
            "--epochs",
            "1",
            "--device",
            "cpu",
        ]
    )
    saved = AiConfig.load(os.path.join(run, "config.json"))
    assert saved.latest_prob == 0.6 and saved.gen_every == 1
    assert gen_mod.list_generations(run) == [1]


# ---- 予測のデータ集めも、学習と同じ席の決め方 ----


def test_outcome_data_is_collected_with_the_same_seating_as_training(monkeypatch):
    cfg = cfg_of(latest_prob=0.4)
    spies: list = []

    class Spy(Actor):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.keys: set = set()
            spies.append(self)

        def answer(self, requests):
            self.keys |= {r.weights for r in requests if isinstance(r, PushReq | ChoiceReq)}
            return super().answer(requests)

    monkeypatch.setattr(outcome_mod, "Actor", Spy)
    torch.manual_seed(0)
    models = AiModels(cfg)
    gens = {5: AiModels(cfg).eval()}
    collected = outcome_mod.collect_games(models, cfg, NORM, "cpu", 4, 0, log=lambda *_: None, update=6, gens=gens)
    assert len(collected) == 4 and all(len(c.final_abs) == 4 and c.starts for c in collected)
    assert spies[-1].keys == {LATEST, 5}  # 最新と過去の世代が混ざる
    collected = outcome_mod.collect_games(models, cfg, NORM, "cpu", 2, 0, log=lambda *_: None)
    assert spies[-1].keys == {LATEST}  # 世代がなければ、4席とも最新


def test_outcome_command_picks_generations_from_the_run_folder(tmp_path, monkeypatch):
    cfg = cfg_of(gen_every=1, batch_decisions=100, outcome_games=2, outcome_epochs=1, outcome_batch=32, device="cpu")
    run = prepare(tmp_path / "run", cfg)
    train_mod.train(cfg, run, max_updates=3, log=lambda *_: None)
    seen: list = []
    orig = outcome_mod.collect_games

    def spy(*a, **k):
        seen.append((k.get("update"), sorted(k.get("gens") or {})))
        return orig(*a, **k)

    monkeypatch.setattr(outcome_mod, "collect_games", spy)
    outcome_mod.main(
        [
            "--run",
            run,
            "--games",
            "2",
            "--width",
            "32",
            "--layers",
            "1",
            "--heads",
            "2",
            "--ff",
            "64",
            "--outcome-hidden",
            "16",
            "--outcome-layers",
            "2",
            "--outcome-epochs",
            "1",
            "--device",
            "cpu",
        ]
    )
    ((update, gens),) = seen
    assert update == load_checkpoint(os.path.join(run, "checkpoint.pt"))["state"]["updates"] == 3
    assert gens and all(g <= 3 for g in gens)
    assert os.path.exists(os.path.join(run, "outcome.pt"))
