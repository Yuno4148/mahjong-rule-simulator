"""押し引きのモデルの学習（push_learn.py）：同じ配牌を何卓にも配って打ち比べ、押し引きの網だけを学ぶ。網は前の巡までの
押し引きを受け取る。"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv.ai import learn as ln  # noqa: E402
from riichienv.ai import learn_numbers as nb  # noqa: E402
from riichienv.ai import nets  # noqa: E402
from riichienv.ai import play as pl  # noqa: E402
from riichienv.ai import push_learn as pu  # noqa: E402
from riichienv.ai.analysis import AnalysisModel, save_analysis  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.solo_learn import SoloConfig  # noqa: E402
from riichienv.ai.solo_learn import Trainer as SoloTrainer  # noqa: E402


def discard_run(tmp_path, cfg: AiConfig) -> str:
    """打牌選択の学習のフォルダ（学んでいない網を1回保存したもの）を作り、その場所を返す。"""
    evals = tmp_path / "solo"
    SoloTrainer(SoloConfig(), torch.device("cpu")).save(str(evals))
    analysis = tmp_path / "analysis.pt"
    save_analysis(str(analysis), AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers), cfg, 0)
    run = tmp_path / "discard"
    ln.Trainer(str(run), cfg, False, str(evals / "solo.pt"), str(analysis)).save()
    (run / "learn_config.json").write_text(json.dumps({"learn_games": cfg.learn_games}))
    return str(run)


def small_cfg(**kw) -> AiConfig:
    base = dict(device="cpu", learn_games=1, n_envs=1, learn_minibatch=256, learn_chunk=64, learn_repeats=2)
    return AiConfig(**{**base, "push_deals": 1, "push_copies": 2, **kw})


def test_net_orders_add_noise_only_when_exploring():
    """押し引きの網のお題：網は前の巡までの押し引きも受け取る。乱数なしなら、ロジットのシグモイドがそのままお題。
    乱数ありなら、ロジットがずれる。"""
    torch.manual_seed(0)
    mean = torch.tensor([[0.0, 1.0, -1.0, 2.0]])
    seen = []

    def push(_x, history):
        seen.append(history)
        return mean[:, 0], mean[:, 1:4]

    brain = type("B", (), {"push": staticmethod(push)})()
    real = nets.read_inputs
    nets.read_inputs = lambda x, opp, odds: x
    past = torch.ones(1, nets.HISTORY_DIM)
    try:
        g, pull, raw = pu.NetOrders(0.0)({}, None, None, brain=brain, opp={}, history=past)
        assert torch.equal(raw, mean) and seen[-1] is past
        assert torch.allclose(torch.cat([g[:, None], pull], -1), torch.sigmoid(mean))
        _, _, noisy = pu.NetOrders(0.5)({}, None, None, brain=brain, opp={}, history=past)
        assert not torch.equal(noisy, mean) and noisy.shape == mean.shape
    finally:
        nets.read_inputs = real


def test_history_row_keeps_the_turns_in_order():
    """前の巡までの押し引き：巡 i は i 番目の行で、あるかの印が付く。24巡より多ければ、新しい24巡。"""
    assert not nets.history_row([]).any()
    row = nets.history_row([[1.0, 0.0, 0.0, 0.0], [0.5, 0.2, 0.9, 0.0]]).reshape(nets.HISTORY_TURNS, -1)
    assert row[1].tolist() == pytest.approx([0.5, 0.2, 0.9, 0.0, 1.0]) and row[2].sum() == 0
    long = nets.history_row([[i / 30, 0, 0, 0] for i in range(30)]).reshape(nets.HISTORY_TURNS, -1)
    assert long[0, 0] == pytest.approx(6 / 30) and long[:, -1].all()


def test_copies_of_a_deal_share_the_learner_hand_and_redeal_the_rest():
    """同じ配牌の卓：学ぶ側の席の配牌と点数状況は同じで、ほかの3席の手牌と山は卓ごとに違う。"""
    cfg = AiConfig()
    tables = [
        pl._Table(pl.TableSpec(i, "4p-half", 2, pl.against_machines(2), deal=12345), cfg.rule, None, 0)
        for i in range(3)
    ]
    hands = [[sorted(h) for h in t.env.hands] for t in tables]
    assert hands[0][2] == hands[1][2] == hands[2][2]
    assert hands[0][0] != hands[1][0] and list(tables[0].env.wall) != list(tables[1].env.wall)
    assert all(sum(len(h) for h in t.env.hands) + len(t.env.wall) == 136 for t in tables)


def test_one_update_learns_only_the_push_net_and_resumes(tmp_path):
    """押し引きの網のお題で1卓打ち、押し引きの網だけを動かし（打牌選択と相手の読みは固定）、保存から続けられる。"""
    cfg = small_cfg()
    src = discard_run(tmp_path, cfg)
    run = str(tmp_path / "push")
    pu.main(["--fresh", "--updates", "1", "--run", run, "--discard", src, "--device", "cpu", "--n-envs", "1"])
    saved = json.loads(open(f"{run}/learn_config.json").read())
    assert saved["learn_games"] == 1 and saved["push_explore"] == cfg.push_explore
    rows = [json.loads(line) for line in open(f"{run}/learn_log.jsonl")]
    assert rows[-1]["update"] == 1 and rows[-1]["steps"] > 0
    assert all(np.isfinite(rows[-1][k]) for k in ("loss_policy", "adv_abs", "spread"))
    before = torch.load(f"{src}/learn.pt", weights_only=False)["brain"]
    after = torch.load(f"{run}/learn.pt", weights_only=False)["brain"]
    changed = {k for k in after if k not in before or not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("push.") for k in changed)
    again = pu.PushTrainer(run, cfg, True)
    assert again.updates == 1 and again.opt.param_groups[0]["lr"] == cfg.push_lr


def test_steps_keep_the_noisy_logits_and_the_past_turns(tmp_path):
    """学習の対局の場面に、乱数を足した後のロジットと、前の巡までの押し引きが残る。ロジットのシグモイドが打牌選択の網
    に渡したお題で、前の巡までの押し引きは、局の始まりは空で、巡が進むと増える。同じ配牌の回の良し悪しの和は0。"""
    cfg = small_cfg()
    src = discard_run(tmp_path, cfg)
    run = tmp_path / "push"
    run.mkdir()
    for name in ("evals.pt", "analysis.pt"):
        (run / name).write_bytes((tmp_path / "discard" / name).read_bytes())
    tr = pu.PushTrainer(str(run), cfg, False, f"{src}/learn.pt")
    segs, _, _ = tr.collect()
    assert len(segs) == cfg.push_copies and len({s.deal for s in segs}) == 1
    raws = [st.choice.raw for s in segs for st in s.steps]
    assert raws and all(r.shape == (pu.ORDER_WIDTH,) for r in raws)
    c = segs[0].steps[0].choice
    assert np.allclose(c.orders(), 1 / (1 + np.exp(-c.raw)), atol=1e-5)
    for seg in segs:
        filled = [int(st.choice.history.reshape(nets.HISTORY_TURNS, -1)[:, -1].sum()) for st in seg.steps]
        assert filled[0] == 0 and filled == sorted(filled)
    tg = tr.targets(segs)
    per_seg = [tg["adv"][sum(len(s.steps) for s in segs[:i])] for i in range(len(segs))]
    assert sum(per_seg) == pytest.approx(0.0, abs=1e-5)


def test_eval_is_the_discard_learning_eval_with_push_net_orders(tmp_path):
    """評価は打牌選択の学習の評価（`record_evaluation`）そのもので、学ぶ席だけ押し引きの網のお題（乱数なし）で打つ。"""
    cfg = small_cfg(learn_eval_games=2)
    src = discard_run(tmp_path, cfg)
    run = tmp_path / "push"
    run.mkdir()
    for name in ("evals.pt", "analysis.pt"):
        (run / name).write_bytes((tmp_path / "discard" / name).read_bytes())
    tr = pu.PushTrainer(str(run), cfg, False, f"{src}/learn.pt")
    assert tr.eval_seat_orders[pl.LATEST].explore == 0.0 and tr.seat_orders[pl.LATEST].explore == cfg.push_explore
    ev = ln.record_evaluation(tr)
    assert ev["games"] == 2 and 1 <= ev["rank_mean"] <= 4
    with np.load(run / nb.EVALS / "000000.npz") as rec:
        assert len(rec["g_rank"]) == 2
