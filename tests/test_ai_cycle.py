"""本番のモデルの、網・対局の進め方・読みのモデルの学習・PPO・循環の確かめ（小さな設定で、最低限が動くこと）。"""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv.ai import agent as ag  # noqa: E402
from riichienv.ai import cycle as cy  # noqa: E402
from riichienv.ai import learn as ln  # noqa: E402
from riichienv.ai import nets  # noqa: E402
from riichienv.ai import play as pl  # noqa: E402
from riichienv.ai import reads as rd  # noqa: E402
from riichienv.ai.analysis import AnalysisModel  # noqa: E402
from riichienv.ai.checkpoint import TrainState, save_checkpoint  # noqa: E402
from riichienv.ai.record import RecordWriter, read_records, replay  # noqa: E402
from riichienv.ai.seating import LATEST, MACHINE  # noqa: E402

from .conftest import NORM, cfg_of, small_models  # noqa: E402

TINY = dict(
    brain_width=32,
    brain_layers=1,
    reads_epochs=1,
    reads_batch=64,
    reads_val_ratio=0.5,
    reads_opp_per_game=30,
    analysis_hidden=16,
    analysis_layers=2,
    analysis_epochs=1,
    analysis_val_ratio=0.4,
    learn_games=2,
    learn_east_ratio=1.0,
    learn_minibatch=128,
    learn_eval_games=2,
    learn_eval_every=1,
    learn_gen_every=1,
    learn_high_ratio=0.5,
    cycle_rebuild_every=1,
    cycle_record_games=2,
    cycle_value_warmup_max=1,
    reads_recent_games=2,
    n_envs=4,
    device="cpu",
)


def test_balance_matches_rows_and_columns():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 34, 4, generator=g)
    rows = torch.randint(0, 5, (5, 34), generator=g).float()
    rows[:, 3] = 0  # 見えていない枚数が0の種類
    hands = torch.tensor([[13.0, 10.0, 7.0]] * 5)
    cols = torch.cat([hands, rows.sum(-1, keepdim=True) - hands.sum(-1, keepdim=True)], -1)
    out = nets.balance(logits, rows, cols, 10)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.sum(-1), rows, atol=1e-4)
    assert (out[..., :3].sum(1) - hands).abs().max() < 0.05
    assert (out[..., 3] >= 0).all()


def test_peak_logits_is_one_mountain():
    lp = torch.log_softmax(nets.peak_logits(torch.tensor([0.0]), torch.tensor([0.0]), nets.TOL), -1)[0]
    top = int(lp.argmax())
    assert (lp[: top + 1].diff() >= -1e-6).all() and (lp[top:].diff() <= 1e-6).all()


def test_rule_targets_on_a_fixed_table():
    groups = np.zeros((nets.N_GROUPS, nets.GROUP_DIM), np.float32)
    round_token = np.zeros(80, np.float32)
    round_token[4 + 3] = 1.0  # 自分は4位
    for g in (4, 8, 12):  # 相手が自分からロン：すべて確定、段2以上で自分の順位が下がる（4位のまま＝下がらない）
        rows = groups[g, :-1].reshape(nets.GROUP_ROWS, nets.ROW_DIM)
        rows[:5, 5] = 1.0
        rows[:5, 3] = 1.0
        groups[g, -1] = 5 / nets.GROUP_ROWS
    for t in (1, 2, 3):  # 自分がロン：段3以上で4位を抜ける
        rows = groups[t, :-1].reshape(nets.GROUP_ROWS, nets.ROW_DIM)
        rows[:6, 5] = 1.0
        rows[:3, 3] = 1.0
        rows[3:6, 2] = 1.0
        groups[t, -1] = 6 / nets.GROUP_ROWS
    tol, floor = ln.rule_targets(groups, round_token)
    assert tol.tolist() == [nets.TOL - 1] * 3
    assert floor == 3


def test_high_start_is_a_valid_situation():
    rng = np.random.default_rng(0)
    for n in range(2000):
        learner = n % 4
        s = ln.high_start(rng, learner)
        assert sum(s["scores"]) == 100000 and min(s["scores"]) == s["scores"][learner]
        third = sorted(s["scores"])[1]
        assert 8000 <= third - s["scores"][learner] <= 16000


def test_play_records_replay_and_kl_is_zero_before_update(tmp_path):
    torch.manual_seed(0)
    brain = ag.Brain(32, 1)
    ana = AnalysisModel(16, 2)
    writer = RecordWriter(str(tmp_path / "records"), 10)
    start = ln.high_start(np.random.default_rng(1), 0)
    specs = [
        pl.TableSpec(1, "4p-east", 0, lambda k: (LATEST, MACHINE, LATEST, MACHINE)),
        pl.TableSpec(2, "4p-half", 1, lambda k: (LATEST,) * 4, start),
    ]
    segs = []
    res = pl.play(specs, {LATEST: brain}, ana, "tenhou", "cpu", 2, recorder=writer, on_segment=segs.append)
    assert len(res) == 2 and all(sum(r.payoff) in (-30.0, -45.0) for r in res)
    recs = list(read_records(str(tmp_path / "records" / "records_000000.jsonl.gz")))
    assert any(r.get("start") == start for r in recs)
    for r in recs:
        assert sum(1 for _ in replay(r)) == len(r["steps"])
        assert any("goal" in v for v in r["extra"].values())
    # 対局のときの確率と、学習のときに計算し直した確率が合う（半分の精度で持っても）
    steps = [st for s in segs for st in s.steps][:64]
    x = ag.to_batch([rd._full(rd._half(s.scene)) for s in steps], [s.groups for s in steps], "cpu")
    x2, opp, prog = brain.reads(x)
    la = brain.action_logits(
        x2,
        opp,
        prog,
        torch.tensor([s.choice.goal for s in steps]),
        torch.from_numpy(np.stack([s.choice.tol for s in steps])),
        torch.tensor([s.choice.floor for s in steps]),
    )
    new = la.gather(-1, torch.tensor([s.choice.action for s in steps])[:, None])[:, 0]
    old = torch.tensor([s.choice.logp_action for s in steps])
    assert (new - old).abs().max() < 1e-2


@pytest.mark.slow
def test_cycle_runs_end_to_end(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    stage1 = str(tmp_path / "stage1.pt")
    s1cfg = cfg_of(game_mode="4p-half")
    models = small_models(s1cfg)
    save_checkpoint(
        stage1,
        models,
        torch.optim.Adam(models.parameters()),
        s1cfg,
        NORM,
        TrainState(),
        torch.Generator(),
        np.random.default_rng(0),
    )
    args = ["--run", run, "--updates", "2", "--stage1", stage1, "--boot-east", "3", "--boot-half", "1", "--take-over"]
    for k, v in TINY.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    cy.main(args)
    rows = [json.loads(line) for line in open(os.path.join(run, "cycle_log.jsonl"))]
    stages = [r["stage"] for r in rows if r["stage"] != "config"]
    assert stages[:3] == ["boot_records", "boot_analysis", "boot_reads"]
    assert stages.count("learn") == 2 and "eval" in stages and "rebuild" in stages
    for r in rows:
        if r["stage"] == "learn":
            assert np.isfinite(r["loss_pi"]) and np.isfinite(r["loss_v"])
    assert os.path.exists(os.path.join(run, "gens", "gen_00001.pt"))
    # 続きから：もう1回だけ回る
    cy.main([a if a != "2" else "3" for a in args])
    rows = [json.loads(line) for line in open(os.path.join(run, "cycle_log.jsonl"))]
    assert [r["stage"] for r in rows].count("learn") == 3
