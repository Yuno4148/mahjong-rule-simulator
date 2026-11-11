"""対局AI：学習を本格的に回す前の修正（学習の安定・メモリ・壊れたときの保険・鳴きの古い打牌・評価・山の番号・
トークンの位置・記録のまとめ）のテスト。PyTorch が入っていないときは飛ばす。"""

import gc
import hashlib
import itertools
import json
import os
import signal
import warnings

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv import ActionType, RiichiEnv  # noqa: E402
from riichienv.ai import check_device, memory, report  # noqa: E402
from riichienv.ai import game as ai_game  # noqa: E402
from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import (  # noqa: E402
    TrainState,
    load_checkpoint,
    resolve_device,
    restore,
    save_checkpoint,
)
from riichienv.ai.config import (  # noqa: E402
    AiConfig,
    seed_ranges,
    train_seed_base,
)
from riichienv.ai.evaluate import Accumulator, default_seed, run_evaluations  # noqa: E402
from riichienv.ai.features import (  # noqa: E402
    CALL_DIM,
    DANGER,
    DISCARD_DIM,
    DISCARD_RIICHI_POSSIBLE,
    PLAYER_DIM,
    PLAYER_RIICHI,
    PLAYER_SCORE,
    ROUND_DIM,
    ROUND_HONBA,
    ROUND_REMAINING,
    ROUND_STICKS,
    ROUND_WIND,
    Normalizer,
)
from riichienv.ai.game import Game, GameResult, Samples, Seat, Turn  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.outcome import (  # noqa: E402
    OutcomeModel,
    outcome_seed_base,  # noqa: E402
    save_outcome,
)
from riichienv.ai.ppo import NonFiniteError, make_optimizer, minibatch_bounds, ppo_update  # noqa: E402
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402

NORM = Normalizer()
SMALL = dict(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=8,
    minibatch_turns=64,
    epochs=1,
    batch_decisions=400,
    eval_every=0,
    save_every=1000,
    snapshot_every=0,
    outcome_hidden=16,
    outcome_layers=2,
)


def cfg_of(**kw) -> AiConfig:
    return AiConfig(**{**SMALL, **kw})


def prepare(folder, cfg: AiConfig, mixed: bool = False) -> str:
    """学習のフォルダに、正規化の値（と、段階2なら予測のモデル）を置く。"""
    os.makedirs(folder, exist_ok=True)
    NORM.save(os.path.join(folder, "normalization.json"))
    if mixed:
        torch.manual_seed(0)
        save_outcome(os.path.join(folder, "outcome.pt"), OutcomeModel.from_config(cfg), cfg, NORM)
    return str(folder)


def read_log(folder, name="log.jsonl"):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def digest(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def play_units(cfg, weights, n, seed=0, models=None):
    models = models or AiModels(cfg)
    torch.manual_seed(seed)
    outcome = OutcomeModel.from_config(cfg)
    actor = Actor(models, "cpu", torch.Generator().manual_seed(seed), False, outcome=outcome)
    factory = make_game_factory(cfg, NORM, seed, None, weights, need_outcome=weights is not None)
    runner = Runner(actor, cfg.n_envs, factory, keep_ended=False)
    return models, runner.pump(decisions_target=n)


# ---- A. 学習の安定 ----


def test_defaults_and_optimizer_groups():
    cfg = AiConfig()
    assert (cfg.lr, cfg.epochs, cfg.target_kl, cfg.push_lr_scale) == (1e-4, 2, 0.02, 0.1)
    models = AiModels(cfg_of())
    opt = make_optimizer(models, cfg_of(lr=1e-3, push_lr_scale=0.1))
    assert len(opt.param_groups) == 2
    main, push = opt.param_groups
    assert main["lr"] == pytest.approx(1e-3) and push["lr"] == pytest.approx(1e-4)
    push_ids = {id(p) for p in itertools.chain(models.push.push_net.parameters(), models.push.push_head.parameters())}
    assert {id(p) for p in push["params"]} == push_ids
    # 価値の枝と、ほかのモデルは、押し度の枝ではない組（lr）。
    value_ids = {
        id(p) for p in itertools.chain(models.push.value_net.parameters(), models.push.value_head.parameters())
    }
    assert value_ids <= {id(p) for p in main["params"]}
    assert len(main["params"]) + len(push["params"]) == len(list(models.parameters()))


def test_old_single_group_checkpoint_is_refused(tmp_path):
    cfg = cfg_of()
    models = AiModels(cfg)
    old = torch.optim.Adam(models.parameters(), lr=1e-3)
    gen, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    path = os.path.join(tmp_path, "old.pt")
    save_checkpoint(path, models, old, cfg, NORM, TrainState(), gen, rng)
    with pytest.raises(SystemExit) as e:
        restore(load_checkpoint(path), models, make_optimizer(models, cfg), gen, rng)
    assert "古い形" in str(e.value)


def test_approx_kl_is_nonnegative_and_early_stop_does_not_move_weights():
    cfg = cfg_of(target_kl=0.02, minibatch_turns=16, epochs=2)
    models, units = play_units(cfg, None, 300)
    # 記録した確率を大きくずらす：今の方策と古い方策が大きく違う → 最初のミニバッチで打ち切る。
    for g in units:
        for t in g.turns:
            for d in t.decisions:
                d.logp += 0.7
    before = {k: v.clone() for k, v in models.state_dict().items()}
    info = ppo_update(models, make_optimizer(models, cfg), units, cfg, "cpu", np.random.default_rng(0))
    assert info["early_stop"] is True and info["steps"] == 0
    assert info["approx_kl"] > cfg.target_kl and info["final_approx_kl"] > cfg.target_kl
    for k, v in models.state_dict().items():
        assert torch.equal(v, before[k]), k  # 打ち切ったミニバッチでは、重みを動かしていない

    # 打ち切りを使わなければ、すべてのミニバッチで更新する。KL は負にならない。
    cfg0 = cfg_of(target_kl=0.0, minibatch_turns=16, epochs=2)
    models, units = play_units(cfg0, None, 300, seed=1)
    info = ppo_update(models, make_optimizer(models, cfg0), units, cfg0, "cpu", np.random.default_rng(0))
    n_mini = len(minibatch_bounds(info["turns"], 16)) * 2  # 最後の端数が小さければ、1つ前に混ざる
    assert info["early_stop"] is False and info["steps"] == n_mini
    assert info["approx_kl"] >= 0 and info["final_approx_kl"] >= 0 and 0 <= info["final_clip_frac"] <= 1
    assert 0 <= info["push_low_frac"] <= 1 and 0 <= info["push_high_frac"] <= 1
    assert info["grad_norm"] > 0


def test_early_stop_midway_after_some_steps():
    # 少し動いた後で、方策の動いた量が大きくなったら、そこで止まる（steps は 1 以上、全部ではない）。
    cfg = cfg_of(target_kl=1e-7, minibatch_turns=16, epochs=2, lr=3e-3)
    models, units = play_units(cfg, None, 300, seed=2)
    info = ppo_update(models, make_optimizer(models, cfg), units, cfg, "cpu", np.random.default_rng(0))
    n_mini = len(minibatch_bounds(info["turns"], 16)) * 2  # 最後の端数が小さければ、1つ前に混ざる
    assert info["early_stop"] and 1 <= info["steps"] < n_mini


def test_non_finite_loss_and_gradient_stop_without_moving_weights(monkeypatch):
    cfg = cfg_of()
    models, units = play_units(cfg, None, 200)
    opt = make_optimizer(models, cfg)
    before = {k: v.clone() for k, v in models.state_dict().items()}
    # 勾配のノルムが有限でない
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("inf")))
    with pytest.raises(NonFiniteError, match="勾配"):
        ppo_update(models, opt, units, cfg, "cpu", np.random.default_rng(0))
    for k, v in models.state_dict().items():
        assert torch.equal(v, before[k])
    monkeypatch.undo()
    # 損失が有限でない
    with torch.no_grad():
        models.push.push_head.bias.fill_(float("nan"))
    with pytest.raises(NonFiniteError, match="損失"):
        ppo_update(models, opt, units, cfg, "cpu", np.random.default_rng(0))


# ---- C. 壊れたときの保険 ----


def test_train_stops_on_non_finite_without_overwriting_checkpoint(tmp_path, monkeypatch):
    cfg = cfg_of(save_every=1)
    run = prepare(tmp_path / "run", cfg)
    orig = train_mod.ppo_update
    calls = []

    def poisoned(models, *a, **k):
        calls.append(1)
        if len(calls) == 3:
            with torch.no_grad():
                next(models.parameters()).fill_(float("nan"))
        return orig(models, *a, **k)

    monkeypatch.setattr(train_mod, "ppo_update", poisoned)
    lines = []
    with pytest.raises(NonFiniteError):
        train_mod.train(cfg, run, max_updates=10, log=lines.append)
    ckpt = os.path.join(run, "checkpoint.pt")
    payload = load_checkpoint(ckpt)
    assert payload["state"]["updates"] == 2  # 3回目の更新では保存していない
    assert all(torch.isfinite(v).all() for v in payload["models"].values() if v.is_floating_point())
    events = [r for r in read_log(run) if r.get("event") == "non_finite"]
    assert len(events) == 1 and events[0]["update"] == 3 and "損失" in events[0]["reason"]
    assert any("保存せずに止める" in line for line in lines)


def test_main_exit_codes(tmp_path, monkeypatch):
    cfg = cfg_of()
    run = prepare(tmp_path / "run", cfg)
    common = ["--out", run, "--width", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--n-envs", "4"]
    common += ["--batch-decisions", "200", "--eval-every", "0", "--max-updates", "3"]

    def raise_non_finite(*a, **k):
        raise NonFiniteError("テスト")

    monkeypatch.setattr(train_mod, "ppo_update", raise_non_finite)
    with pytest.raises(SystemExit) as e:
        train_mod.main(common)
    assert e.value.code == train_mod.EXIT_NON_FINITE
    monkeypatch.undo()
    with pytest.raises(SystemExit) as e:
        train_mod.main(common + ["--max-memory-gb", "0.001"])
    assert e.value.code == train_mod.EXIT_MEMORY


def test_numbered_snapshots_are_pruned_and_resumable(tmp_path):
    cfg = cfg_of(snapshot_every=2, keep_snapshots=2)
    run = prepare(tmp_path / "run", cfg)
    train_mod.train(cfg, run, max_updates=7, log=lambda *_: None)
    snaps = sorted(os.listdir(os.path.join(run, "snapshots")))
    assert snaps == ["ckpt_00000004.pt", "ckpt_00000006.pt"]  # 新しい2個だけ
    payload = load_checkpoint(os.path.join(run, "snapshots", snaps[-1]))
    models = AiModels(cfg)
    state = restore(payload, models, make_optimizer(models, cfg), torch.Generator(), np.random.default_rng(0))
    assert state.updates == 6 and "numpy_rng" in payload  # 再開に使える完全な形


def test_sigint_saves_and_second_signal_exits_at_once(tmp_path):
    cfg = cfg_of(save_every=1000)
    run = prepare(tmp_path / "run", cfg)
    old = signal.getsignal(signal.SIGINT)

    def signal_after(run_dir, n, sigs):
        sent = []

        def log(_line):  # 表示の文字は見ない。log.jsonl に更新 n 回ぶんが書かれたら、1度だけ送る
            path = os.path.join(run_dir, "log.jsonl")
            if not sent and os.path.exists(path) and max(r.get("update", 0) for r in read_log(run_dir)) >= n:
                sent.append(1)
                for s in sigs:
                    os.kill(os.getpid(), s)

        return log

    state = train_mod.train(cfg, run, max_updates=50, log=signal_after(run, 1, [signal.SIGINT]))
    assert state.updates == 1  # 今の更新が終わったところで止まった
    assert load_checkpoint(os.path.join(run, "checkpoint.pt"))["state"]["updates"] == 1  # 保存した
    assert any(r.get("event") == "stop_signal" for r in read_log(run))
    assert signal.getsignal(signal.SIGINT) is old  # 元の扱いに戻す

    # SIGTERM でも同じ
    run2 = prepare(tmp_path / "run2", cfg)

    state = train_mod.train(cfg, run2, max_updates=50, log=signal_after(run2, 2, [signal.SIGTERM]))
    assert state.updates == 2
    assert load_checkpoint(os.path.join(run2, "checkpoint.pt"))["state"]["updates"] == 2

    # 2回目の合図では、保存を待たずにすぐ終わる。
    run3 = prepare(tmp_path / "run3", cfg)

    with pytest.raises(SystemExit) as e:
        train_mod.train(cfg, run3, max_updates=50, log=signal_after(run3, 1, [signal.SIGINT] * 2))
    assert e.value.code == 130
    assert not os.path.exists(os.path.join(run3, "checkpoint.pt"))
    assert signal.getsignal(signal.SIGINT) is old


def test_resume_drops_log_and_eval_rows_after_saved_update(tmp_path):
    cfg = cfg_of(eval_every=1, eval_games=2, eval_multi_games=0)
    run = prepare(tmp_path / "run", cfg)
    train_mod.train(cfg, run, max_updates=2, log=lambda *_: None)
    # 保存（更新2）より後の行が残っている状態を作る（Ctrl-C で保存が間に合わなかった場合など）。
    for name in ("log.jsonl", "eval.jsonl"):
        with open(os.path.join(run, name), "a", encoding="utf-8") as f:
            f.write(json.dumps({"update": 3}) + "\n" + json.dumps({"update": 4}) + "\n" + "{書きかけ")
    train_mod.train(cfg, run, resume=True, max_updates=1, log=lambda *_: None)
    for name in ("log.jsonl", "eval.jsonl"):
        updates = [r["update"] for r in read_log(run, name) if "event" not in r]  # start などの出来事の行は除く
        assert updates == [1, 2, 3], (name, updates)  # 3 は再開後の新しい更新。番号は重ならない
    starts = [r for r in read_log(run) if r.get("event") == "start"]
    assert [r["update"] for r in starts] == [0, 2]  # 始めるたびの行。再開の行は、保存の更新（2）の位置


# ---- B. メモリ ----


def count_live(cls) -> int:
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gc.get_objects() が、torch の古い名前の警告を起こすことがある
        return sum(1 for o in gc.get_objects() if isinstance(o, cls))


def test_mixed_training_does_not_accumulate_ended_games_or_turns(tmp_path, monkeypatch):
    cfg = cfg_of(mix_single=0.5, mix_east=0.25, mix_half=0.25, batch_decisions=500)
    run = prepare(tmp_path / "run", cfg, mixed=True)
    runners, live = [], []
    orig_runner, orig_ppo = train_mod.Runner, train_mod.ppo_update

    class Spy(orig_runner):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            runners.append(self)

    def spy_ppo(models, optimizer, games, *a, **k):
        batch_turns = sum(len(g.turns) for g in games)
        live.append((count_live(Game), count_live(Turn), batch_turns))
        return orig_ppo(models, optimizer, games, *a, **k)

    monkeypatch.setattr(train_mod, "Runner", Spy)
    monkeypatch.setattr(train_mod, "ppo_update", spy_ppo)
    train_mod.train(cfg, run, max_updates=6, log=lambda *_: None)
    (runner,) = runners
    assert runner.ended == []  # 終わった東風戦・半荘戦を貯めない
    assert runner.stats["games"] > 0
    games = [g for g, _, _ in live]
    turns = [t - b for _, t, b in live]  # 今の更新のデータ以外に生きている手番（進行中の対局の分）
    # 生きている Game は、同時に進める対局の数を超えない（終わった対局が残らない）。
    assert max(games) <= cfg.n_envs, games
    # 進行中の局の手番は、更新を重ねても増えない（後半が前半の2倍を超えない）。
    first, second = turns[: len(turns) // 2], turns[len(turns) // 2 :]
    assert max(second) <= 2 * max(first) + 50, turns


def test_multi_game_drops_turns_after_segment_and_releases():
    cfg = cfg_of(n_envs=2)
    torch.manual_seed(0)
    actor = Actor(AiModels(cfg), "cpu", torch.Generator().manual_seed(0), False, outcome=OutcomeModel.from_config(cfg))
    game = Game(3, 3, NORM, "4p-half", "tenhou", need_outcome=True)
    pumped = []
    runner = Runner(actor, 1, lambda i: game if i == 0 else None, keep_ended=True)
    # 1つの局が終わるたびに、席の手番の記録は空になっている（Segment が持つ）。
    orig = Runner._drain

    def drain(self, g, done):
        if g.outbox:
            assert all(s.turns == [] for s in g.seats.values())
            pumped.extend(g.outbox)
        return orig(self, g, done)

    Runner._drain = drain
    try:
        runner.pump()
    finally:
        Runner._drain = orig
    assert pumped and sum(len(s.turns) for s in pumped) > 0
    (ended,) = runner.ended
    assert ended.seats == {} and ended.outbox == []
    assert ended.result is not None and ended.final_abs and ended.starts  # 要る結果だけ残る
    assert len(ended.rewards) == len(ended.starts)


def test_runner_on_game_callback_consumes_games():
    cfg = cfg_of(n_envs=4)
    models = AiModels(cfg)
    seen = []
    factory = make_game_factory(cfg, NORM, 0, 6, (0.0, 0.0, 1.0), keep_turns=False)
    runner = Runner(Actor(models, "cpu", None, True), 4, factory, on_game=lambda g: seen.append(g.result))
    done = runner.pump()
    assert done == [] and runner.ended == [] and len(seen) == 6 and runner.stats["games"] == 6


def test_samples_are_compact_arrays_and_accumulator_matches_exact():
    rng = np.random.default_rng(0)
    results, push_all, danger_all, riichi_all = [], [], [], []
    for seed in range(5):
        s = Samples()
        n = int(rng.integers(20, 60))
        push = rng.random(n).astype(np.float32)
        push[:3] = (0.0, 1.0, 0.02)
        danger = (rng.random(n) * 3).astype(np.float32)
        riichi = rng.random(n) < 0.4
        for p, d, r in zip(push, danger, riichi):
            s.add(float(p), float(d), bool(r))
        push_all.append(push)
        danger_all.append(danger)
        riichi_all.append(riichi)
        results.append(
            GameResult(
                seed,
                seed % 4,
                float(seed),
                seed % 2 == 0,
                False,
                True,
                False,
                1,
                s,
                10.0 * seed,
                kyokus=[(True, False, True, False, 1)] * 2,
            )
        )
    acc = Accumulator(multi=True)
    for r in results:
        acc.add(r)
    out = acc.summary()
    push, danger, riichi = (np.concatenate(x) for x in (push_all, danger_all, riichi_all))
    p = out["push"]
    assert p["n"] == len(push) and p["mean"] == pytest.approx(push.mean(), abs=1e-6)
    assert p["histogram"] == np.histogram(push, bins=10, range=(0, 1))[0].tolist()
    assert p["push_low_frac"] == pytest.approx((push < 0.05).mean()) and p["push_high_frac"] == pytest.approx(
        (push > 0.95).mean()
    )
    assert p["corr_with_danger"] == pytest.approx(np.corrcoef(push, danger)[0, 1], abs=1e-4)
    assert p["mean_when_opponent_riichi"] == pytest.approx(push[riichi].mean(), abs=1e-6)
    assert p["danger_mean_when_no_opponent_riichi"] == pytest.approx(danger[~riichi].mean(), abs=1e-5)
    for q, v in p["quantiles"].items():
        assert abs(v - np.quantile(push, float(q))) < 0.03  # 1000 区画の近似
    assert out["points_mean"] == pytest.approx(20.0) and out["games"] == 5
    assert out["delta_mean"] == pytest.approx(2.0) and out["win_rate"] == 1.0
    assert len(results[0].samples) == len(push_all[0])


def test_memory_usage_keys_and_limit(tmp_path):
    info = memory.usage("cpu")
    assert info["rss_gb"] > 0 and "gpu" not in info and "mps_driver_gb" not in info
    assert memory.total_gb({"rss_gb": 1.0}) == 1.0
    cfg = cfg_of(max_memory_gb=0.001)
    run = prepare(tmp_path / "run", cfg)
    with pytest.raises(train_mod.MemoryLimitError):
        train_mod.train(cfg, run, max_updates=5, log=lambda *_: None)
    rows = read_log(run)
    assert rows[-1]["event"] == "memory_limit" and rows[-1]["update"] == 1
    assert load_checkpoint(os.path.join(run, "checkpoint.pt"))["state"]["updates"] == 1  # 保存してから止まった


def test_log_and_eval_records_have_the_new_fields(tmp_path):
    cfg = cfg_of(eval_every=2, eval_games=4, eval_multi_games=2)
    run = prepare(tmp_path / "run", cfg)
    lines = []
    train_mod.train(cfg, run, max_updates=2, log=lines.append)
    rows = [r for r in read_log(run) if "event" not in r]
    needed = {
        "mean_score_delta",
        "mean_reward",
        "final_approx_kl",
        "final_clip_frac",
        "early_stop",
        "steps",
        "push_low_frac",
        "push_high_frac",
        "rss_gb",
        "approx_kl",
        "clip_frac",
        "eval_sec",
    }
    assert "mean_delta" not in rows[0] and needed - {"eval_sec"} <= set(rows[0])
    assert "eval_sec" in rows[1]
    ev = read_log(run, "eval.jsonl")[0]
    assert ev["update"] == 2 and ev["seconds"] > 0
    assert set(ev) >= {"single", "east", "half"}
    assert "delta_mean" in ev["single"] and "delta_stderr" in ev["single"] and "points_mean" not in ev["single"]
    for mode in ("east", "half"):
        assert ev[mode]["games"] == 2 and "points_mean" in ev[mode] and "points_stderr" in ev[mode]
        assert {"push_low_frac", "push_high_frac"} <= set(ev[mode]["push"])
    # 評価のたびに、比べる表が出る（更新の行の間に評価の行がはさまらない）
    assert any("評価（全ツッパの機械3人が相手）" in line for line in lines)
    assert any("学習中（10回ずつの平均）" in line for line in lines)
    assert not any(line.startswith("  評価 ") for line in lines)
    # 東風戦・半荘戦を打たない設定
    out = run_evaluations(AiModels(cfg), cfg_of(eval_games=2, eval_multi_games=0), NORM, "cpu")
    assert set(out) == {"single", "seconds"}


# ---- G. 計算する場所 ----


def test_rollout_copy_is_used_and_synced_when_places_differ(tmp_path, monkeypatch):
    cfg = cfg_of(device="cpu", rollout_device="cpu")
    run = prepare(tmp_path / "run", cfg)
    monkeypatch.setattr(train_mod, "_same_device", lambda a, b: False)  # 違う場所のときの道を、CPU で通す
    actors = []
    orig = train_mod.Actor

    class Spy(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            actors.append(self)

    monkeypatch.setattr(train_mod, "Actor", Spy)
    train_mod.train(cfg, run, max_updates=2, log=lambda *_: None)
    infer = actors[0].models
    payload = load_checkpoint(os.path.join(run, "checkpoint.pt"))
    for k, v in payload["models"].items():
        assert torch.equal(infer.state_dict()[k], v), k  # 更新のたびに写し直している


def test_check_device_runs_on_cpu_only_and_skips_gpu(tmp_path):
    cfg = cfg_of(device="cpu", batch_decisions=200)
    run = prepare(tmp_path / "run", cfg)
    with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as f:
        f.write(cfg.to_json())
    lines = []
    z = check_device.check_zero_lr(run, cfg, log=lines.append)
    assert z["ok"] and z["approx_kl"] < 1e-6 and z["clip_frac"] == 0.0
    e = check_device.check_evaluation(run, cfg, 4, log=lines.append)
    speed = check_device.check_speed(run, cfg, 1.0, log=lines.append)
    if memory.gpu_kind() is None:
        assert e == {"skipped": True}
        assert [s.get("skipped", False) for s in speed] == [False, True, True]
        assert any("GPU がない" in line for line in lines)
    assert speed[0]["combo"] == "cpu/cpu" and speed[0]["decisions_per_sec"] > 0 and speed[0]["rss_gb_max"] > 0
    # コマンドとして：RUN に結果の JSON（どの GPU を使ったかも）を残し、要点を出す。
    check_device.main(
        ["--run", run, "--seconds", "1", "--games", "4", "--device", "cpu", "--batch-decisions", "200"]
        + [
            "--width",
            "32",
            "--layers",
            "1",
            "--heads",
            "2",
            "--ff",
            "64",
            "--n-envs",
            "8",
        ]
    )
    with open(os.path.join(run, "check_device.json"), encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["gpu"] == memory.gpu_kind() and saved["gpu_available"] is (memory.gpu_kind() is not None)


# ---- E2. GPU の種類（MPS・CUDA）。このクラウドには GPU がないので、torch の確かめを差し替えて調べる ----


def _fake_gpus(monkeypatch, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


def test_gpu_kind_prefers_cuda_then_mps_then_none(monkeypatch):
    for cuda, mps, want in ((True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, None)):
        _fake_gpus(monkeypatch, cuda, mps)
        assert memory.gpu_kind() == want
        assert resolve_device("auto").type == (want or "cpu")
        assert memory.gpu_in_use("cpu") is None


def test_check_device_combos_follow_the_gpu(monkeypatch):
    assert check_device.combos("cuda") == (("cpu", "cpu"), ("cuda", "cuda"), ("cpu", "cuda"))
    assert check_device.combos("mps") == (("cpu", "cpu"), ("mps", "mps"), ("cpu", "mps"))
    assert check_device.combos(None)[0] == ("cpu", "cpu")
    # GPU がない計算機では、GPU の組み合わせは飛ばす（cpu/cpu の確かめは走る）
    _fake_gpus(monkeypatch, False, False)
    cfg = cfg_of(device="cpu", batch_decisions=200)
    lines = []
    monkeypatch.setattr(check_device, "_prepare", lambda *a, **k: None)
    monkeypatch.setattr(check_device, "train", lambda *a, **k: None)
    monkeypatch.setattr(check_device, "read_jsonl", lambda *_: [])
    speed = check_device.check_speed("unused", cfg, 1.0, log=lines.append)
    assert [s["combo"] for s in speed] == ["cpu/cpu", "gpu/gpu", "cpu/gpu"]
    assert not speed[0].get("skipped") and all(s.get("skipped") for s in speed[1:])
    assert any("GPU がないので飛ばした" in line for line in lines)


def test_memory_records_gpu_names_and_limit_quantity(monkeypatch):
    gb = memory.GB
    # MPS：確保量とドライバの確保量。上限と比べる量は、プロセス + GPU の確保量
    _fake_gpus(monkeypatch, False, True)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: int(1 * gb), raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: int(2 * gb), raising=False)
    monkeypatch.setattr(memory, "rss_gb", lambda: 1.5)
    info = memory.usage(torch.device("cpu"), torch.device("mps"))
    assert info == {"rss_gb": 1.5, "gpu": "mps", "gpu_allocated_gb": 1.0, "gpu_reserved_gb": 2.0}
    assert memory.total_gb(info) == pytest.approx(3.5)
    # CUDA：memory_allocated・memory_reserved。上限と比べる量は、プロセスだけ（GPU は記録だけ）
    _fake_gpus(monkeypatch, True, False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(3 * gb))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(4 * gb))
    info = memory.usage(torch.device("cuda"))
    assert info == {"rss_gb": 1.5, "gpu": "cuda", "gpu_allocated_gb": 3.0, "gpu_reserved_gb": 4.0}
    assert memory.total_gb(info) == pytest.approx(1.5)
    # 前の名前の記録（mps_driver_gb）も、MPS として読める
    assert memory.total_gb({"rss_gb": 1.0, "mps_driver_gb": 0.5}) == 1.5
    assert memory.gpu_of({"rss_gb": 1.0, "mps_driver_gb": 0.5}) == "mps"


def test_empty_gpu_cache_calls_the_right_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"), raising=False)
    _fake_gpus(monkeypatch, True, False)
    memory.empty_gpu_cache(memory.gpu_in_use("cpu", "cuda"))
    _fake_gpus(monkeypatch, False, True)
    memory.empty_gpu_cache(memory.gpu_in_use("mps"))
    memory.empty_gpu_cache(None)
    assert calls == ["cuda", "mps"]


def test_report_reads_old_and_new_memory_names():
    old = {"update": 1, "rss_gb": 1.0, "mps_driver_gb": 3.5}  # 前の名前（docs/ai_handover/logs/ の形）
    new_mps = {"update": 1, "rss_gb": 1.0, "gpu": "mps", "gpu_reserved_gb": 3.5}
    new_cuda = {"update": 1, "rss_gb": 1.0, "gpu": "cuda", "gpu_reserved_gb": 30.0}
    assert report.memory_total(old) == pytest.approx(4.5) == report.memory_total(new_mps)
    assert report.memory_total(new_cuda) == pytest.approx(1.0)
    assert "!M" in report.update_flags(old, 5.0) and "!M" in report.update_flags(new_mps, 5.0)
    assert "!M" not in report.update_flags(new_cuda, 5.0)  # CUDA は GPU のメモリを上限と比べない


# ---- F. 山の番号 ----


def test_seed_ranges_do_not_overlap_even_after_years():
    for cfg in (AiConfig(), AiConfig(seed=5), AiConfig(seed=50, outcome_seed=7, goal_games=10**6)):
        # 学習は、10^11 局（1日100万局でも約270年）まで回したとして。
        ranges = seed_ranges(cfg, train_games=10**11)
        items = sorted(ranges.items(), key=lambda kv: kv[1][0])
        for (_, (a0, a1)), (_, (b0, b1)) in zip(items, items[1:]):
            assert a0 < a1 <= b0 < b1, (items,)
        assert max(r[1] for r in ranges.values()) < 2**64  # 本体の seed は u64
    # 学習のほかは、10^12 以上の離れた範囲。目標の判定は学習中の評価と別の山。
    r = seed_ranges(AiConfig())
    assert r["train"][0] == 0 and r["eval_single"][0] == 10**12 and r["goal"][0] == 2 * 10**12
    assert r["outcome"][0] == 3 * 10**12 and r["eval_multi"][0] > r["eval_single"][1]


def test_each_use_starts_from_its_own_range():
    cfg = cfg_of(seed=3)
    r = seed_ranges(cfg)
    assert make_game_factory(cfg, NORM, train_seed_base(cfg))(0).seed == r["train"][0] == 3 * 10**7
    assert make_game_factory(cfg, NORM, default_seed(cfg, "single"))(5).seed == r["eval_single"][0] + 5
    assert default_seed(cfg, "east") == default_seed(cfg, "half") == r["eval_multi"][0]
    assert make_game_factory(cfg, NORM, cfg.goal_seed)(0).seed == r["goal"][0]
    assert outcome_seed_base(cfg) == r["outcome"][0]


def test_training_refuses_a_seed_that_reaches_the_other_ranges(tmp_path):
    cfg = cfg_of(seed=100_000)  # 学習の山の始まりが 10^12（評価の山の始まり）に届く
    run = prepare(tmp_path / "run", cfg)
    with pytest.raises(SystemExit, match="山の番号"):
        train_mod.train(cfg, run, max_updates=1, log=lambda *_: None)


# ---- D. 鳴きが他家に負けたときの古い打牌 ----


class CallActor:
    """押し度は固定。鳴きは見送り以外の最初を選び、それ以外の判断は先頭を選ぶ（鳴きたがる打ち手）。"""

    def answer(self, requests):
        return [(0.5, 0.0) if isinstance(r, ai_game.PushReq) else (0, -1.0) for r in requests]


class LoggedGame(Game):
    """終わったときの mjai の記録を取っておく。"""

    def _finish(self, env, start):
        self.mjai = list(env.mjai_log)
        return super()._finish(env, start)


def test_lost_call_does_not_force_a_stale_discard():
    # seed 47・学ぶ側は席3：学ぶ側のチーなどが、他家のポン・大明槓に負ける局面がある（探して見つけた seed）。
    lost, won, forced = [], [], []
    orig_settle, orig_forced = Seat._settle_call, Seat._forced_discard

    def settle(self, obs):
        before = self._pending_call[1]
        orig_settle(self, obs)
        (won if len(obs.melds[self.index]) > before else lost).append(self.index)

    def forced_discard(self, legal):
        forced.append(self.index)
        return orig_forced(self, legal)

    Seat._settle_call, Seat._forced_discard = settle, forced_discard
    try:
        game = LoggedGame(47, 3, NORM)
        Runner(CallActor(), 1, lambda i: game if i == 0 else None).pump()
    finally:
        Seat._settle_call, Seat._forced_discard = orig_settle, orig_forced
    assert lost, "他家に負けた鳴きの場面が見つからなかった（seed を探し直す）"
    claims = [e for e in game.mjai if e["type"] in ("chi", "pon", "daiminkan") and e["actor"] == 3]
    # 鳴いた回数は、成立したものだけ。成立した鳴きごと（大明槓を除く）に、自動の打牌が1回。
    assert game.result.calls == len(claims) == len(won)
    assert len(forced) == len([c for c in claims if c["type"] != "daiminkan"])


def test_settle_call_drops_the_remembered_tile_when_meld_count_did_not_grow():
    class Obs:
        def __init__(self, melds):
            self.melds = [melds] * 4

    g = Seat(0, NORM)
    g._pending_call = (42, 1)
    g._settle_call(Obs([object()]))  # 副露が増えていない
    assert g._pending_discard is None and g.calls == 0 and g._pending_call is None
    g._pending_call = (42, 1)
    g._settle_call(Obs([object(), object()]))  # 増えた：成立
    assert g._pending_discard == 42 and g.calls == 1


# ---- I. 軽微な点 ----


def test_remaining_kyokus_comes_from_the_round_token():
    for mode, total in (("4p-half", 8), ("4p-east", 4)):
        game = Game(1, 0, NORM, mode, "tenhou", need_outcome=False)
        torch.manual_seed(0)
        Runner(
            Actor(AiModels(cfg_of()), "cpu", torch.Generator().manual_seed(0), False),
            1,
            lambda i, g=game: g if i == 0 else None,
        ).pump()
        assert game.starts
        for s in game.starts:
            assert s.remaining == max(0, total - 1 - (s.wind * 4 + s.oya)), (mode, s)
        assert game.starts[0].remaining == total - 1


def test_token_positions_match_observations():
    seen = dict(sticks=False, honba=False, riichi=False, danger=False, pass_row=False, riichi_flag=False)
    for seed in range(8):
        env = RiichiEnv(game_mode="4p-half", seed=seed, rule="tenhou")
        obs = env.reset()
        base = env.rule.starting_score
        while not env.done():
            actions = {}
            for pid, o in obs.items():
                legal = o.legal_actions()
                if not legal:
                    continue
                t = env.ai_tokens(o)
                rnd = np.frombuffer(t["round"], "<f4").reshape(-1, ROUND_DIM)[0]
                players = np.frombuffer(t["players"], "<f4").reshape(4, PLAYER_DIM)
                assert rnd[ROUND_STICKS] == o.riichi_sticks and rnd[ROUND_HONBA] == o.honba
                assert rnd[ROUND_WIND].argmax() == o.round_wind % 4 and rnd[ROUND_WIND].sum() == 1
                assert rnd[ROUND_REMAINING].sum() == 1
                assert rnd[ROUND_REMAINING].argmax() == max(0, 7 - (o.round_wind * 4 + o.oya))
                for rel in range(4):
                    seat = (pid + rel) % 4
                    assert players[rel, PLAYER_SCORE] == o.scores[seat] - base
                    assert players[rel, PLAYER_RIICHI] == float(o.riichi_declared[seat])
                seen["sticks"] |= o.riichi_sticks > 0
                seen["honba"] |= o.honba > 0
                seen["riichi"] |= bool(players[:, PLAYER_RIICHI].any())
                disc = np.frombuffer(t["discard_tokens"], "<f4").reshape(-1, DISCARD_DIM)
                if len(disc):
                    block = disc[:, DANGER]
                    assert block.min() >= 0 and block.max() <= 1
                    seen["danger"] |= bool(block.max() > 0)
                    if any(a.action_type == ActionType.RIICHI for a in legal):
                        assert (disc[:, DISCARD_RIICHI_POSSIBLE] > 0.5).any()
                        seen["riichi_flag"] = True
                call = np.frombuffer(t["call_tokens"], "<f4").reshape(-1, CALL_DIM)
                if len(call):
                    kind = call[:, 239:243]  # 鳴きの種類（チー・ポン・大明槓・見送り）の印。危険度のすぐ後ろ
                    assert (kind.sum(1) == 1).all()
                    passes = kind[:, 3] == 1
                    assert (call[passes][:, DANGER] == 0).all() and (call[passes][:, 188:224] == 0).all()
                    chi_pon = (kind[:, 0] == 1) | (kind[:, 1] == 1)  # 大明槓は、鳴いた後に切る牌がない
                    if chi_pon.any():
                        assert (call[chi_pon][:, 188:224].sum(1) >= 1).all()  # 切る牌の印
                        seen["pass_row"] |= bool(passes.any())
                actions[pid] = env.zentsuppa_action(o)
            obs = env.step(actions)
    assert all(seen.values()), seen


# ---- H. 記録のまとめ ----


def test_report_table_and_warnings(tmp_path):
    cfg = cfg_of(eval_every=1, eval_games=2, eval_multi_games=2, max_memory_gb=5.0)
    run = prepare(tmp_path / "run", cfg)
    train_mod.train(cfg, run, max_updates=2, log=lambda *_: None)
    text = report.build_report(
        report.read_jsonl(os.path.join(run, "log.jsonl")),
        report.read_jsonl(os.path.join(run, "eval.jsonl")),
        json.loads(cfg.to_json()),
        last=5,
        run_name="run",
    )
    assert "[更新ごと]" in text and "[評価ごと]" in text and "[注意]" in text
    assert text.count("\n") < 40 and all(len(line) < 140 for line in text.splitlines())
    # 目安を外れた値には印が付く。
    base = {"update": 1, "games_total": 1, "rss_gb": 4.5, "push_low_frac": 0.95, "final_clip_frac": 0.5}
    rows = [{**base, "update": i, "early_stop": True, "steps": 0} for i in (1, 2, 3)]
    ev_rows = [{"update": u, "single": _eval_entry([95, 0, 0, 0, 0, 0, 0, 0, 0, 5])} for u in (1, 2, 3)]
    bad = report.build_report(rows, ev_rows, {"max_memory_gb": 5.0}, last=3)
    for mark in ("!P", "!C", "!M", "!K"):
        assert mark in bad, mark
    assert "評価（1局）で、押し度の9割以上が端" in bad
    ok = report.build_report(
        [{**base, "push_low_frac": 0.1, "final_clip_frac": 0.1, "rss_gb": 1.0}], [], {"max_memory_gb": 5.0}
    )
    assert "[注意] なし" in ok
    ev = [{"update": 1, "event": "non_finite", "reason": "損失"}]
    assert "止まった記録" in report.build_report(ev, [], {})


def _eval_entry(hist):
    return {
        "games": 2,
        "delta_mean": 0.1,
        "delta_stderr": 0.2,
        "win_rate": 0.1,
        "tenpai_rate": 0.2,
        "deal_in_rate": 0.1,
        "seconds": 1.0,
        "push": {"mean": 0.1, "histogram": hist},
    }
