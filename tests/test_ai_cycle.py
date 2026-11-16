"""本番のモデルの、網・対局の進め方・読みのモデルの学習・PPO・循環の確かめ（小さな設定で、最低限が動くこと）。"""

import json
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv import ActionType, RiichiEnv  # noqa: E402
from riichienv.ai import agent as ag  # noqa: E402
from riichienv.ai import cycle as cy  # noqa: E402
from riichienv.ai import (  # noqa: E402
    inputs,
    nets,
)
from riichienv.ai import learn as ln  # noqa: E402
from riichienv.ai import play as pl  # noqa: E402
from riichienv.ai import reads as rd  # noqa: E402
from riichienv.ai.analysis import AnalysisModel  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.record import GameRecorder, RecordWriter, read_records, replay  # noqa: E402
from riichienv.ai.seating import LATEST, MACHINE  # noqa: E402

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


def test_push_levels_are_free_and_spread_at_start(played):
    # 許容と下限は段ごとに自由な確率：初めは、どの段（両端を含む）も選ばれうる
    brain, steps = played
    _, d, _ = _heads(brain, steps[:20])
    assert set(d) == {"tol", "floor"}  # 押し引きの出力は、相手ごとの放銃の許容と、高打点の下限だけ
    assert d["tol"].shape[-1] == nets.TOL and d["floor"].shape[-1] == nets.FLOOR
    for k in ("tol", "floor"):
        p = d[k].exp()
        assert p.max() < 0.5 and p.min() > 1e-3


def test_reads_reach_push_and_action(played):
    # 押し引きの網は相手の読みと手の進行の読みのすべて、行動の網は手の進行の読みのすべてを受け取る
    brain, steps = played
    x = ag.to_batch([rd._full(s.scene) for s in steps[:4]], [s.groups for s in steps[:4]], "cpu")
    x2, _, prog = brain.reads(x)
    xp = x2["all_reads"]
    assert xp["players"].shape[-1] == x["players"].shape[-1] + nets.PUSH_OPP_EXTRA
    assert xp["kinds"].shape[-1] == x["kinds"].shape[-1] + nets.KIND_EXTRA
    assert xp["cand"].shape[-1] == x["cand"].shape[-1] + nets.PUSH_CAND_EXTRA + nets.PROGRESS_DIM
    assert x2["players"].shape[-1] == x["players"].shape[-1] + nets.OPP_EXTRA
    assert x2["kinds"].shape[-1] == x["kinds"].shape[-1]
    assert x2["cand"].shape[-1] == x["cand"].shape[-1] + nets.CAND_EXTRA + nets.PROGRESS_DIM
    assert set(prog) == set(nets.PROGRESS_HEADS)
    # 手の進行の読みは前からの読みだけ。学習のとき（reads._reads_input）と対局のときで同じ入力
    assert brain.progress.enc.proj["players"].in_features == x["players"].shape[-1] + nets.OPP_EXTRA
    assert brain.progress.enc.proj["kinds"].in_features == x["kinds"].shape[-1]
    p2 = brain.progress(rd._reads_input(brain, x)[0])
    assert all(torch.equal(p2[k], prog[k]) for k in prog)
    # 局の見込み（価値）は、相手の読みの出力すべてを受け取る
    assert brain.value.enc.proj["players"].in_features == x["players"].shape[-1] + nets.PUSH_OPP_EXTRA
    assert brain.value.enc.proj["kinds"].in_features == x["kinds"].shape[-1] + nets.KIND_EXTRA
    assert brain.value_of(x2).shape == (4,)


START = {"oya": 2, "round_wind": 1, "scores": [17000, 12000, 46000, 25000], "honba": 0, "kyotaku": 0}


def test_high_starts_need_mangan():
    rec = {"rule": "tenhou", "game_mode": "4p-half"}
    found = rd.high_starts(rec, [START])
    seats = {h["seat"] for h in found}
    assert 2 not in seats  # 1着は入らない
    assert 3 in seats  # 2着：1着との差 21,000 点。満貫未満では抜けない
    assert 0 not in seats  # 3着：2着との差 8,000 点。満貫未満のロンで抜ける
    assert all(h["start"] == START for h in found)


def test_keep_generations():
    gens = list(range(20, 2001, 20))
    kept = ln.keep_generations(gens, 8, 8, 100)
    assert kept[-8:] == gens[-8:]
    old = kept[:-8]
    assert len(old) == 8 and all(g % 100 == 0 for g in old) and old == sorted(old)
    assert ln.keep_generations([20, 40], 8, 8, 100) == [20, 40]


def _machine_records(folder, games=2):
    w = RecordWriter(folder, 100)
    for seed in range(games):
        env = RiichiEnv(game_mode="4p-east", seed=seed, rule="tenhou")
        obs, r, k = env.reset(), GameRecorder(w, seed, "4p-east", "tenhou"), -1
        while not env.done():
            n = sum(1 for e in env.mjai_log if e["type"] == "start_kyoku")
            if n - 1 != k:
                k = n - 1
                r.kyoku([LATEST] * 4)
            acts = {p: env.zentsuppa_action(o) for p, o in obs.items()}
            r.step(acts, env.rule.aka_dora)
            obs = env.step(acts)
        r.finish(env, "tenhou")
    return os.path.join(folder, "records_000000.jsonl.gz")


def test_yaku_truth_from_win_log(tmp_path):
    path = _machine_records(str(tmp_path))
    wins = 0
    for rec in read_records(path):
        _, prog, _ = rd.game_samples(rec, 0, 200, np.random.default_rng(0))
        for s in prog:
            assert s["shanten_up"] in (0.0, 1.0) and "folded" not in s
            if s["yaku_mask"]:
                wins += 1
                assert s["win_tier"] >= 0 and s["yaku"].sum() >= 1
                assert not s["yaku"][sorted(rd.NOT_YAKU)].any()  # ドラは役に入れない
            else:
                assert s["yaku"].sum() == 0
    assert wins > 0


def test_truths_are_what_happened_in_the_record(tmp_path):
    # 正解は、牌譜に残る出来事そのもの：アガリの点数の段は実際の点数の動きから、流局のテンパイは本体の判定から、
    # 相手がツモでアガったときの点数の段は、その相手が実際にツモでアガった局だけ
    path = _machine_records(str(tmp_path), games=4)
    wins = fitted = draws = tsumo_truths = 0
    for rec in read_records(path):
        points, _, safe, _ = rd._replay_points(rec)
        for q in points:
            for seat, (_, deltas) in (q.wins or {}).items():
                wins += 1
                tsumo = q.actions[seat].action_type == ActionType.TSUMO
                assert sum(deltas) >= 0 and deltas[seat] > 0
                fitted += rd._actual_tier(rec, q, seat, tsumo, deltas) is not None
            if q.draw is not None:
                draws += 1
                assert len(q.draw) == 4
        assert all(len(v) == 3 for v in safe.values())  # 下家・対面・上家のそれぞれに安全か
        opp, _, _ = rd.game_samples(rec, 200, 0, np.random.default_rng(0))
        rd._fill_scenes(rec, points, set(), set(range(len(points))), None)  # 全部の歩を、全部の正解にする
        tsumo_kyokus = set(rd._tsumo_wins(rec, points))
        for s in opp:
            assert s["tsumo_mask"].sum() <= 1
            if s["tsumo_mask"].any():
                tsumo_truths += 1
                assert s["tsumo"][s["tsumo_mask"]].sum() == 1.0
        assert tsumo_kyokus or not any(s["tsumo_mask"].any() for s in opp)
    assert wins > 0 and fitted >= wins * 0.8 and tsumo_truths > 0


def test_winning_is_a_candidate_the_model_chooses():
    # アガれる場面で、「ツモでアガる」「ロンでアガる」が候補に入り（ロンには見送りも並ぶ）、規則では決めない
    env = RiichiEnv(game_mode="4p-east", seed=0, rule="tenhou")
    obs, seen = env.reset(), set()
    while not env.done() and seen != {inputs.TSUMO, inputs.RON}:
        for o in obs.values():
            types = {a.action_type for a in o.legal_actions()}
            if types & {ActionType.TSUMO, ActionType.RON}:
                scene, info = inputs.scene_of(env, o)
                kinds = set(scene.cand_kinds.tolist())
                if ActionType.TSUMO in types:
                    assert inputs.TSUMO in kinds and inputs.DISCARD in kinds
                    seen.add(inputs.TSUMO)
                else:
                    assert inputs.RON in kinds and inputs.PASS in kinds
                    seen.add(inputs.RON)
                i = scene.cand_kinds.tolist().index(inputs.TSUMO if ActionType.TSUMO in types else inputs.RON)
                assert info["first"][i].action_type in (ActionType.TSUMO, ActionType.RON)
        obs = env.step({p: env.zentsuppa_action(o) for p, o in obs.items()})
    assert seen == {inputs.TSUMO, inputs.RON}
    table = SimpleNamespace(pending={}, tick=0, kinds={0: LATEST}, env=env)
    win_obs = SimpleNamespace(
        legal_actions=lambda: [
            SimpleNamespace(action_type=ActionType.RON),
            SimpleNamespace(action_type=ActionType.PASS),
        ]
    )
    assert pl._fixed_action(table, 0, win_obs) is None  # モデルに通す


def test_probe_reports_how_actions_move_with_the_decision(played):
    brain, steps = played
    out = ln.probe(brain, steps[:60], torch.device("cpu"), AiConfig(learn_chunk=32), n=50)
    for k in ("probe_tv_tol", "probe_tv_floor"):
        assert 0.0 <= out[k] <= 1.0
    assert len(out["probe_unsafe_tol"]) == 2 and not any("goal" in k for k in out)


def test_tol0_counts():
    c = inputs.LAYOUT["cand"]["dim"]
    cand = np.zeros((3, c), np.float32)
    for i, k in enumerate((0, 1, 2)):
        cand[i, nets.CAND_DISCARD + k] = 1.0
    cand[0, pl.DANGER : pl.DANGER + 5] = 1.0  # 候補0：相手1に安全でない
    scene = SimpleNamespace(cand=cand)
    ch = lambda tol, a: ag.Choice(np.array(tol), 0, a, 0.0, 0.0, 0.0)  # noqa: E731
    assert pl.tol0_counts(scene, ch([5, 5, 5], 0)) == [0, 0]
    assert pl.tol0_counts(scene, ch([0, 0, 5], 0)) == [2, 1]
    assert pl.tol0_counts(scene, ch([0, 0, 5], 1)) == [2, 0]
    cand[1:, pl.DANGER : pl.DANGER + 5] = 1.0  # どの候補も、相手1に安全でない（安全な牌が候補にない）
    assert pl.tol0_counts(scene, ch([0, 5, 5], 0)) == [1, 0]


def test_play_records_replay_and_kl_is_zero_before_update(tmp_path):
    torch.manual_seed(0)
    brain = ag.Brain(32, 1)
    ana = AnalysisModel(16, 2)
    writer = RecordWriter(str(tmp_path / "records"), 10)
    start = dict(START)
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
        assert any("tol" in v and "floor" in v and "goal" not in v for v in r["extra"].values())
    # 対局のときの確率と、学習のときに計算し直した確率が合う（半分の精度で持っても）
    steps = [st for s in segs for st in s.steps][:64]
    x = ag.to_batch([rd._full(rd._half(s.scene)) for s in steps], [s.groups for s in steps], "cpu")
    x2, opp, prog = brain.reads(x)
    la = brain.action_logits(
        x2,
        opp,
        prog,
        torch.from_numpy(np.stack([s.choice.tol for s in steps])),
        torch.tensor([s.choice.floor for s in steps]),
    )
    new = la.gather(-1, torch.tensor([s.choice.action for s in steps])[:, None])[:, 0]
    old = torch.tensor([s.choice.logp_action for s in steps])
    assert (new - old).abs().max() < 1e-2
    # 押し引きの決定の確率も合う：相手3人の放銃の許容の対数の確率の和と、高打点の下限の対数の確率の和
    d = brain.decide_logits(x2)
    tol = torch.from_numpy(np.stack([s.choice.tol for s in steps]))
    floor = torch.tensor([s.choice.floor for s in steps])
    new_d = d["tol"].gather(-1, tol[..., None])[..., 0].sum(-1) + d["floor"].gather(-1, floor[:, None])[:, 0]
    assert (new_d - torch.tensor([s.choice.logp_decide for s in steps])).abs().max() < 1e-2
    # 卓ごとの集計は、学ぶ側の席の場面から数えたものと同じ
    for r in res:
        mine = [st for g in segs if g.seed == r.seed and g.seat == r.learner for st in g.steps]
        want = [len(mine), sum(float(np.mean(st.choice.tol)) for st in mine), sum(st.choice.floor for st in mine)]
        assert r.decided[0] == want[0] > 0 and np.allclose(r.decided[1:], want[1:])
        counts = np.sum([pl.tol0_counts(st.scene, st.choice) for st in mine], 0)
        assert r.tol0 == counts.tolist()
        # 鳴いた局の数（副露率の分子）は、局の数と鳴いた回数を超えず、鳴いた回数が0のときだけ0
        assert 0 <= r.called <= min(r.calls, r.kyokus) and (r.called > 0) == (r.calls > 0)
        # 過去の世代が座った局の席の数は、局の数×4を超えず、過去の世代の席がなければ最新の席も数えない
        assert r.vs_gen[0] + r.vs_gen[2] <= 4 * r.kyokus and (r.vs_gen[0] > 0) <= (r.vs_gen[2] > 0)
    rates = ln.tol0_rates(res)
    total = np.sum([r.tol0 for r in res], 0)
    assert rates == {"tol0_count": int(total[0]), "tol0_unsafe": float(total[1] / max(total[0], 1))}


def test_evaluation_means_come_from_the_table_sums(monkeypatch):
    # 評価の行の平均は、卓ごとの合計（場面の数、許容の段の合計、下限の段の合計）から出る
    table = SimpleNamespace(
        payoff=[10.0, 0, 0, 0], learner=0, ranks=[1, 2, 3, 4], kyokus=4, win=1, deal_in=0, riichi=0, calls=2,
        called=1, decided=[4, 40.0, 12.0], tol0=[2, 1],
    )  # fmt: skip
    monkeypatch.setattr(pl, "play", lambda *a, **k: [table, table])
    out = ln.evaluate(None, None, AiConfig(), "cpu", 2)
    for row in out.values():
        assert row["tol_mean"] == 10.0 and row["floor_mean"] == 3.0
        assert row["tol0_count"] == 4 and row["tol0_unsafe"] == 0.5
        assert row["calls"] == 0.5 and row["call_rate"] == 0.25  # 鳴いた回数と、鳴いた局の割合（副露率）は別の値


def test_trainer_stops_on_old_learner_weights(tmp_path, monkeypatch):
    # 続きから回すための保存（learn.pt）の重みが網の作りと合わないときも、そのファイルを伝えて止まる
    brain = ag.Brain(32, 1)
    rd.save_brain(str(tmp_path / "brain.pt"), brain)
    old = brain.state_dict()
    old["push.goal.weight"] = torch.zeros(3, 32)
    torch.save({"brain": old, "opt": {}, "updates": 1, "gens": []}, tmp_path / "learn.pt")
    monkeypatch.setattr(ln, "load_analysis", lambda *a, **k: (None, None))
    with pytest.raises(RuntimeError, match="learn.pt の重みは、いまの網の作りと合わない"):
        ln.Trainer(str(tmp_path), AiConfig(device="cpu"), resume=True)


def test_old_weights_stop_with_a_clear_message(tmp_path):
    # 網の作りと合わない重み（押し引きの出力を変える前の重みなど）は、どのファイルかを伝えて止まる
    brain = ag.Brain(32, 1)
    state = brain.state_dict()
    state["push.goal.weight"] = torch.zeros(3, 32)  # 前の作りにあった出力
    path = str(tmp_path / "brain.pt")
    torch.save({"state": state, "width": 32, "layers": 1, "info": {}}, path)
    with pytest.raises(RuntimeError, match="新しいフォルダで始める"):
        rd.load_brain(path)
    with pytest.raises(RuntimeError, match="learn.pt"):
        rd.load_weights(brain, state, "learn.pt")


def test_report_lines_show_missing_values_as_a_dash(tmp_path):
    # 評価の表と短い1行：記録にない値（前の作りの行）は「-」、ある値は数字で出る
    old = {"games": 1, "payoff": -10.0, "ci95": 1.0, "ranks": [0.0, 0.0, 0.0, 1.0], "win": 0.0, "deal_in": 0.1}
    new = {**old, "call_rate": 0.375, "tol_mean": 12.5, "floor_mean": 3.25, "tol0_count": 4, "tol0_unsafe": 0.5}
    with open(tmp_path / "cycle_log.jsonl", "w") as f:
        f.write(json.dumps({"stage": "eval", "update": 0, "4p-east": old}) + "\n")
        f.write(json.dumps({"stage": "eval", "update": 10, "4p-east": new}) + "\n")
    cy.write_report(str(tmp_path))
    rows = [line for line in open(tmp_path / "report.txt").read().splitlines() if line[:6].strip().isdigit()]
    assert rows[0].split()[-3:-1] == ["-", "-"] and rows[1].split()[-3:] == ["12.50", "3.25", "0.500"]
    assert rows[0].split()[-4] == "-" and rows[1].split()[-4] == "0.375"  # 副露率
    line = cy.short_line({"stage": "learn", "update": 1, "call_rate": 0.375, "tol_mean": 12.5, "floor_mean": 3.25})
    assert "副露 0.375" in line and "副露 -" in cy.short_line({"stage": "learn", "update": 1})
    assert "許容の段 12.5 下限の段 3.2" in line and "狙い" not in line and "食い違い" not in line
    assert "方策の動いた量" in line


@pytest.mark.slow
def test_cycle_runs_end_to_end(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    args = ["--run", run, "--updates", "2", "--boot-east", "3", "--boot-half", "1", "--take-over"]
    for k, v in TINY.items():
        args += [f"--{k.replace('_', '-')}", str(v)]
    cy.main(args)
    rows = [json.loads(line) for line in open(os.path.join(run, "cycle_log.jsonl"))]
    stages = [r["stage"] for r in rows if r["stage"] != "config"]
    assert stages[:3] == ["boot_records", "boot_analysis", "boot_reads"]
    # 学習に入る牌譜は、このモデル自身の対局だけ（機械の席はない）
    for path in sorted(os.listdir(os.path.join(run, "records"))):
        for rec in read_records(os.path.join(run, "records", path)):
            assert all(k["seats"] == [LATEST] * 4 for k in rec["kyokus"])
    learn_rows = [r for r in rows if r["stage"] == "learn"]
    assert all("probe_tv_tol" in r and "goal_share" not in r and r["kl"] >= 0 for r in learn_rows)
    # 最新と過去の世代の成績差：世代がまだない更新では測れず（None）、過去の世代が座った更新では数になる
    assert learn_rows[0]["gens_used"] == [] and learn_rows[0]["vs_gen"] is None
    assert all((r["vs_gen"] is None) == (r["vs_gen_seats"] == 0) for r in learn_rows)
    assert stages.count("learn") == 2 and "eval" in stages and "rebuild" in stages
    for r in rows:
        if r["stage"] == "learn":
            assert np.isfinite(r["loss_pi"]) and np.isfinite(r["loss_v"])
    assert os.path.exists(os.path.join(run, "gens", "gen_00001.pt"))
    # 続きから：もう1回だけ回る
    cy.main([a if a != "2" else "3" for a in args])
    rows = [json.loads(line) for line in open(os.path.join(run, "cycle_log.jsonl"))]
    assert [r["stage"] for r in rows].count("learn") == 3


# ---- MPS のメモリの決まり（docs/ai_mps_memory_notes.md）。どれも CPU で確かめられる形にしてある ----


@pytest.fixture(scope="module")
def played():
    """小さな網で東風戦を1回打った、判断の場面の並びと網。"""
    torch.manual_seed(0)
    brain, ana = ag.Brain(32, 1), AnalysisModel(16, 2)
    segs = []
    spec = pl.TableSpec(3, "4p-east", 0, lambda k: (LATEST, MACHINE, LATEST, MACHINE))
    pl.play([spec], {LATEST: brain}, ana, "tenhou", "cpu", 1, on_segment=segs.append)
    return brain, [st for s in segs for st in s.steps]


def _heads(brain, steps):
    x = ag.to_batch([rd._full(s.scene) for s in steps], [s.groups for s in steps], "cpu")
    x2, opp, prog = brain.reads(x)
    tol = torch.from_numpy(np.stack([s.choice.tol for s in steps]))
    floor = torch.tensor([s.choice.floor for s in steps])
    n = len(steps)
    la = brain.action_logits(x2, opp, prog, tol, floor)[:n]
    d = {k: v[:n] for k, v in brain.decide_logits(x2).items()}
    return la, d, brain.value_of(x2)[:n]


def test_linear_inputs_are_contiguous_and_no_tensor_indexing(played, monkeypatch):
    # MPS：連続でない入力の線形の層は形ごとに計算グラフを作り、テンソルでの索引は命令の入れ物を残す
    brain, steps = played
    seen, linear = [], torch.nn.functional.linear

    def spy(x, *a, **k):
        seen.append(x.is_contiguous())
        return linear(x, *a, **k)

    monkeypatch.setattr(torch.nn.functional, "linear", spy)
    with torch.autograd.profiler.profile() as prof:
        ag.choose(brain, [s.scene for s in steps[:5]], [s.groups for s in steps[:5]], [], "cpu", True)
        la, d, v = _heads(brain, steps[:20])
        (la.logsumexp(-1).sum() + v.sum() + d["tol"].sum()).backward()
    assert seen and all(seen)
    names = {e.name for e in prof.function_events}
    assert not names & {"aten::index", "aten::index_put_", "aten::nonzero"}


def test_sequence_first_encoder_matches_batch_first():
    # 列を先にした Transformer は、同じ重みの batch_first=True の層と同じ出力（古い保存がそのまま使える）
    enc = nets.Encoder(width=32, layers=1)
    old = torch.nn.TransformerEncoder(
        torch.nn.TransformerEncoderLayer(32, 4, 128, dropout=0.0, batch_first=True), 1, enable_nested_tensor=False
    )
    old.load_state_dict(enc.tf.state_dict())
    seq, mask = torch.randn(3, 7, 32), torch.tensor([[1] * 7, [1] * 4 + [0] * 3, [1] + [0] * 6], dtype=torch.bool)
    new = enc.tf(seq.transpose(0, 1).contiguous(), src_key_padding_mask=~mask).transpose(0, 1)
    assert torch.allclose(new, old(seq, src_key_padding_mask=~mask), atol=1e-5)


def test_padding_steps(played, monkeypatch):
    _, steps = played
    assert inputs.fill([1, 2], "cpu") == [1, 2]  # 既定（CPU）では詰めない
    monkeypatch.setattr(inputs, "pad_shapes", True)
    assert [len(inputs.fill(list(range(n)), "cpu")) for n in (1, 9, 65)] == [8, 16, 128]
    assert len(inputs.fill([0] * 5, "cpu", 128)) == 128 and inputs.fill([3, 4], "cpu")[-1] == 4
    x = inputs.batch([rd._full(s.scene) for s in steps[:5]], "cpu")
    for kind, step in inputs.PAD_TOKEN_STEPS.items():
        assert x[kind].shape[1] % step == 0
    assert x["blocks"].shape[1] == x["cand"].shape[1]
    monkeypatch.setattr(inputs, "pad_shapes", False)
    y = inputs.batch([rd._full(s.scene) for s in steps[:5]], "cpu")
    for kind in inputs.PAD_TOKEN_STEPS:
        n = y[kind].shape[1]
        assert torch.equal(x[kind][:, :n], y[kind]) and not x[f"{kind}_mask"][:, n:].any()


def test_padding_keeps_outputs_and_choices(played, monkeypatch):
    brain, steps = played
    brain.eval()
    outs = []
    for pad in (False, True):
        monkeypatch.setattr(inputs, "pad_shapes", pad)
        la, d, v = _heads(brain, steps[:9])
        ch = ag.choose(brain, [s.scene for s in steps[:9]], [s.groups for s in steps[:9]], [], "cpu", True)
        outs.append((la, d, v, [(tuple(c.tol), c.floor, c.action) for c in ch]))
    (la0, d0, v0, c0), (la1, d1, v1, c1) = outs
    n = la0.shape[1]
    assert torch.allclose(la0, la1[:, :n], atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
    assert all(torch.allclose(d0[k], d1[k], atol=1e-5) for k in d0)
    assert c0 == c1


def test_padding_keeps_ppo_gradients(played, monkeypatch):
    # 端数のミニバッチを写しで埋めて切っても、最初に重みを動かす直前の勾配と記録の値は、詰めないときと同じ
    brain0, steps = played
    steps = steps[:40]
    rng = np.random.default_rng(0)
    adv, ret = rng.standard_normal(len(steps)).astype(np.float32), rng.standard_normal(len(steps)).astype(np.float32)
    results = []
    for pad in (False, True):
        monkeypatch.setattr(inputs, "pad_shapes", pad)
        brain = ag.Brain(32, 1)
        brain.load_state_dict(brain0.state_dict())
        grads = []
        opt = SimpleNamespace(
            zero_grad=lambda b=brain, **_: b.zero_grad(set_to_none=True),
            step=lambda b=brain, g=grads: g.append(
                {k: p.grad.clone() for k, p in b.named_parameters() if p.grad is not None}
            ),
        )
        tr = SimpleNamespace(
            cfg=AiConfig(learn_minibatch=64, learn_epochs=1),
            device=torch.device("cpu"),
            brain=brain,
            opt=opt,
            updates=0,
        )
        stats = ln.Trainer.ppo(tr, steps, adv, ret)
        results.append((grads[0], stats))
    (g0, s0), (g1, s1) = results
    assert g0.keys() == g1.keys() and all(torch.allclose(g0[k], g1[k], atol=1e-5) for k in g0)
    assert all(s0[k] == pytest.approx(s1[k], rel=1e-4, abs=1e-6) for k in s0)


def test_ppo_stop_freezes_policy(played):
    # 方策の動きが基準を超えた後は、押し引き・行動の網が動かない（Adam の勢いでも）
    brain0, steps = played
    steps = steps[:40]
    brain = ag.Brain(32, 1)
    brain.load_state_dict(brain0.state_dict())
    rng = np.random.default_rng(0)
    adv, ret = rng.standard_normal(len(steps)).astype(np.float32), rng.standard_normal(len(steps)).astype(np.float32)
    cfg = AiConfig(learn_minibatch=8, learn_epochs=2, learn_target_kl=-1.0, learn_lr=1e-2)
    params = [p for k in ln.POLICY_PARTS for p in getattr(brain, k).parameters()]
    tr = SimpleNamespace(
        cfg=cfg, device=torch.device("cpu"), brain=brain, opt=torch.optim.Adam(params, lr=1e-2), updates=0
    )
    before = {k: [p.detach().clone() for p in getattr(brain, k).parameters()] for k in ln.POLICY_PARTS}
    stats = ln.Trainer.ppo(tr, steps, adv, ret)
    assert stats["policy_steps"] == 0 and stats["stopped_at"] == 0
    for k in ("push", "action"):
        assert all(torch.equal(a, b) for a, b in zip(before[k], getattr(brain, k).parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(before["value"], brain.value.parameters()))


def test_win_log_is_cleared_on_reset():
    env = RiichiEnv(game_mode="4p-east", seed=0, rule="tenhou")
    obs = env.reset()
    while not env.win_log and not env.done():
        obs = env.step({p: env.zentsuppa_action(o) for p, o in obs.items()})
    assert env.win_log and len(env.win_log[0]) == 3 and sum(env.win_log[0][2]) >= 0
    env.reset()
    assert env.win_log == [] and env.draw_log == []


def test_ppo_stop_after_moving_keeps_policy_still(played):
    # 方策を何歩か動かして Adam に勢いができた後で打ち切っても、打ち切った後は押し引き・行動の網が動かない
    brain0, steps = played
    steps = steps[:40]
    brain = ag.Brain(32, 1)
    brain.load_state_dict(brain0.state_dict())
    rng = np.random.default_rng(0)
    adv, ret = rng.standard_normal(len(steps)).astype(np.float32), rng.standard_normal(len(steps)).astype(np.float32)
    cfg = AiConfig(learn_minibatch=8, learn_epochs=3, learn_target_kl=1e-4, learn_lr=1e-2)
    # 1e-9 では、float32 の丸め（最初の歩の前の動き 約1e-7）で、重みを1回も動かす前に打ち切ってしまう
    params = [p for k in ln.POLICY_PARTS for p in getattr(brain, k).parameters()]
    snaps = []

    class Opt(torch.optim.Adam):
        def step(self, *a, **k):
            out = super().step(*a, **k)
            snaps.append([p.detach().clone() for k2 in ("push", "action") for p in getattr(brain, k2).parameters()])
            return out

    tr = SimpleNamespace(cfg=cfg, device=torch.device("cpu"), brain=brain, opt=Opt(params, lr=1e-2), updates=0)
    stats = ln.Trainer.ppo(tr, steps, adv, ret)
    k = int(stats["policy_steps"])
    assert 1 <= k < len(snaps)
    for later in snaps[k:]:
        assert all(torch.equal(a, b) for a, b in zip(snaps[k - 1], later))


def test_generations_survive_a_stop_before_saving(tmp_path):
    run = str(tmp_path)
    os.makedirs(os.path.join(run, "gens"))
    tr = SimpleNamespace(run=run, gens=[20, 40])
    for g in (20, 40, 60):
        open(os.path.join(run, "gens", f"gen_{g:05d}.pt"), "w").close()
    open(os.path.join(run, "gens", "gen_00020 (1).pt"), "w").close()
    tr.gens = [40, 60]
    ln.Trainer.prune_generations(tr)
    assert sorted(os.listdir(os.path.join(run, "gens"))) == ["gen_00020 (1).pt", "gen_00040.pt", "gen_00060.pt"]


def test_chunked_ppo_matches_one_pass(played):
    # ミニバッチを小分けに通して勾配を足しても、重みを動かす直前の勾配と記録の値は、1回で通すときと同じ
    brain0, steps = played
    steps = steps[:40]
    rng = np.random.default_rng(0)
    adv, ret = rng.standard_normal(len(steps)).astype(np.float32), rng.standard_normal(len(steps)).astype(np.float32)
    results = []
    for chunk in (0, 7):
        brain = ag.Brain(32, 1)
        brain.load_state_dict(brain0.state_dict())
        grads = []
        opt = SimpleNamespace(
            zero_grad=lambda b=brain, **_: b.zero_grad(set_to_none=True),
            step=lambda b=brain, g=grads: g.append(
                {k: p.grad.clone() for k, p in b.named_parameters() if p.grad is not None}
            ),
        )
        cfg = AiConfig(learn_minibatch=32, learn_chunk=chunk, learn_epochs=1)
        tr = SimpleNamespace(cfg=cfg, device=torch.device("cpu"), brain=brain, opt=opt, updates=0)
        stats = ln.Trainer.ppo(tr, steps, adv, ret)
        results.append((grads, stats))
    (g0, s0), (g1, s1) = results
    assert len(g0) == len(g1) == 2
    for a, b in zip(g0, g1):
        assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert all(s0[k] == pytest.approx(s1[k], rel=1e-4, abs=1e-6) for k in s0)


def test_decision_entropy_is_the_tolerance_and_floor_entropies(played):
    # 押し引きの決定のエントロピーの値は、放銃の許容（相手3人の平均）と高打点の下限のエントロピーの和。
    # 学習率0で1回だけ通し、網の出力から別に計算した値と比べる
    brain, steps = played
    steps = steps[:32]
    cfg = AiConfig(learn_minibatch=32, learn_chunk=0, learn_epochs=1, learn_lr=0.0)
    opt = SimpleNamespace(zero_grad=lambda **_: brain.zero_grad(set_to_none=True), step=lambda: None)
    tr = SimpleNamespace(cfg=cfg, device=torch.device("cpu"), brain=brain, opt=opt, updates=0)
    zeros = np.zeros(len(steps), np.float32)
    stats = ln.Trainer.ppo(tr, steps, zeros, zeros)
    _, d, _ = _heads(brain, steps)
    ent = lambda lp: float(-(lp.exp() * lp).sum(-1).mean().detach())  # noqa: E731
    assert stats["ent_tol"] == pytest.approx(ent(d["tol"]), abs=1e-4)
    assert stats["ent_floor"] == pytest.approx(ent(d["floor"]), abs=1e-4)
    assert stats["ent_decide"] == pytest.approx(ent(d["tol"]) + ent(d["floor"]), abs=1e-4)
    assert "ent_goal" not in stats


def test_evaluation_reports_the_decision_levels(played):
    # 評価の行に、放銃の許容の段の平均と高打点の下限の段の平均が入る（段の範囲の中の値）
    brain, _ = played
    cfg = AiConfig(n_envs=2, learn_draw_max_shanten=1)
    out = ln.evaluate(brain, AnalysisModel(16, 2), cfg, torch.device("cpu"), 1)
    assert set(out) == {"4p-east", "4p-half", "4p-east/sample", "4p-half/sample"}
    for row in out.values():
        assert 0.0 <= row["tol_mean"] <= nets.TOL - 1 and 0.0 <= row["floor_mean"] <= nets.FLOOR - 1
        assert "goal_share" not in row and "goal2_unsafe" not in row and row["tol0_count"] >= 0


def test_chunked_ppo_with_stop_matches_one_pass(played):
    # 本物の Adam で途中で打ち切っても、小分けありとなしで同じ学習になる
    brain0, steps = played
    rng = np.random.default_rng(1)
    adv, ret = rng.standard_normal(len(steps)).astype(np.float32), rng.standard_normal(len(steps)).astype(np.float32)
    outs = []
    for chunk in (0, 7):
        torch.manual_seed(0)
        brain = ag.Brain(32, 1)
        brain.load_state_dict(brain0.state_dict())
        params = [p for k in ln.POLICY_PARTS for p in getattr(brain, k).parameters()]
        cfg = AiConfig(learn_minibatch=32, learn_chunk=chunk, learn_epochs=2, learn_target_kl=0.02, learn_lr=1e-3)
        tr = SimpleNamespace(
            cfg=cfg, device=torch.device("cpu"), brain=brain, opt=torch.optim.Adam(params, 1e-3), updates=0
        )
        stats = ln.Trainer.ppo(tr, steps, adv, ret)
        assert all(p.grad is None for k in ("opp", "progress") for p in getattr(brain, k).parameters())
        outs.append((brain, stats))
    (b0, s0), (b1, s1) = outs
    assert s0["policy_steps"] == s1["policy_steps"] and s0.get("stopped_at") == s1.get("stopped_at")
    assert 0 < s0["policy_steps"] < 2 * (len(steps) // 32)  # 途中で打ち切っている
    assert all(s0[k] == pytest.approx(s1[k], rel=1e-3, abs=1e-5) for k in s0)
    # 重み：本来の勾配が0の重み（丸めの差を Adam が大きくする）は除いて比べる
    skip = ("score.bias", "norm2.bias", "in_proj_bias")
    for (name, p0), (_, p1) in zip(b0.named_parameters(), b1.named_parameters()):
        if not name.endswith(skip):
            assert torch.allclose(p0, p1, atol=1e-4), name


def test_last_discard_of_a_round_is_not_compared_with_the_next_deal(tmp_path):
    # 切った後の向聴数は、同じ局の次の歩から取る（局の最後の打牌を、次の局の配牌と比べない）
    path = _machine_records(str(tmp_path), games=2)
    for rec in read_records(path):
        points, _, _, _ = rd._replay_points(rec)
        for seat_discards in rd._next_discards(points).values():
            assert all(points[step + 1].kyoku == points[step].kyoku for step, _, _ in seat_discards)


def _deals(seed: int, rounds: int = 3) -> set:
    """本体の seed `seed` の対局の、最初の `rounds` 局の配牌（4人の手牌。席の並びは問わない）。"""
    env = RiichiEnv(game_mode="4p-half", seed=seed, rule="tenhou")
    obs, out, seen = env.reset(), set(), 0
    while not env.done() and len(out) < rounds:
        n = sum(1 for e in env.mjai_log if e["type"] == "start_kyoku")
        if n != seen:
            seen = n
            start = [e for e in env.mjai_log if e["type"] == "start_kyoku"][-1]
            out.add(frozenset(tuple(h) for h in start["tehais"]))
        obs = env.step({p: env.zentsuppa_action(o) for p, o in obs.items()})
    return out


def test_engine_shares_deals_between_consecutive_seeds():
    # 本体は「seed ＋ 局の通し番号」で山を作るので、seed が1つ違う対局は、配牌が1局ずれて重なる。
    # 本番のモデルの対局は、卓の番号を本体に渡さず、山の種をその場で引く（下のテスト）
    assert _deals(100) & _deals(101)


def test_greedy_play_also_gives_segments_and_records_keep_the_table_and_candidate(tmp_path):
    torch.manual_seed(0)
    brain, ana = ag.Brain(32, 1), AnalysisModel(16, 2)
    writer = RecordWriter(str(tmp_path / "records"), 10)
    segs = []
    spec = pl.TableSpec(7, "4p-east", 0, lambda k: (LATEST,) * 4)
    pl.play([spec], {LATEST: brain}, ana, "tenhou", "cpu", 1, greedy=True, recorder=writer, on_segment=segs.append)
    assert segs  # いちばん確率の高いものを選ぶ対局でも、局ごとの場面が渡る
    rec = next(read_records(str(tmp_path / "records" / "records_000000.jsonl.gz")))
    assert rec["table"] == 7 and 0 <= rec["seed"] < 2**62
    assert sum(1 for _ in replay(rec)) == len(rec["steps"])
    assert all("cand" in v for v in rec["extra"].values())
    assert cy.recorded_tables(str(tmp_path / "records")) == {7}


def test_every_game_draws_its_wall_at_random(tmp_path):
    # 学習・牌譜・評価のどの対局も、山の種をその場で引く（同じ卓の番号でも、回すたびに違う山）。再生はできる
    torch.manual_seed(0)
    brain, ana = ag.Brain(32, 1), AnalysisModel(16, 2)
    seeds = []
    for n in range(2):
        folder = str(tmp_path / str(n))
        spec = pl.eval_tables(5, 1, "4p-east")[0] if n else pl.TableSpec(5, "4p-east", 0, lambda k: (LATEST,) * 4)
        pl.play([spec], {LATEST: brain}, ana, "tenhou", "cpu", 1, keep=False, recorder=RecordWriter(folder, 10))
        rec = next(read_records(os.path.join(folder, "records_000000.jsonl.gz")))
        assert rec["table"] == 5 and sum(1 for _ in replay(rec)) == len(rec["steps"])
        seeds.append(rec["seed"])
    assert seeds[0] != seeds[1]


def test_second_winner_of_a_double_ron_is_matched_without_honba_and_sticks():
    # ダブロンの2人目は、本場も供託も取らない。本場1の場面でも、本場なしの一覧の段に当てる
    rec = {"rule": "tenhou", "game_mode": "4p-east"}
    sit = ((25000, 25000, 25000, 25000), 0, 0, 1, 1)  # 本場1・供託1
    rows = {}
    for honba, sticks in ((1, 1), (0, 0)):
        c = rd.core.ai_conditions(list(sit[0]), 0, 0, honba, sticks, 1, rd.GameRule.preset("tenhou"))
        cols = {n: j for j, n in enumerate(c["columns"])}
        t = np.frombuffer(c["table"], "<i4").reshape(c["rows"], len(cols))
        pick = t[(t[:, cols["kind"]] == 0) & (t[:, cols["winner"]] == 1) & (t[:, cols["loser"]] == 3)]
        rows[(honba, sticks)] = [(int(r[cols["tier"]]), [int(r[cols[f"delta{s}"]]) for s in range(4)]) for r in pick]
    for tier, deltas in rows[(1, 1)][:8]:  # 1人目（または1人だけ）：その場面の本場と供託
        q = SimpleNamespace(situation=sit, wins={1: ([], deltas)})
        assert rd._actual_tier(rec, q, 1, False, deltas) == tier
    for tier, deltas in rows[(0, 0)][:8]:  # 2人目：本場なし・供託なし
        q = SimpleNamespace(situation=sit, wins={2: ([], [0, 0, 0, 0]), 1: ([], deltas)})
        assert rd._actual_tier(rec, q, 1, False, deltas) == tier


def test_read_model_data_is_kept_per_game_and_only_new_games_are_replayed(tmp_path, monkeypatch):
    # 相手の読みのモデルと手の進行の読みのモデルのデータ：前に取り出した対局は、たどり直さない
    run = str(tmp_path)
    monkeypatch.setenv("MJ_READS_DIR", str(tmp_path / "reads"))
    _machine_records(os.path.join(run, "records"), games=3)
    cfg = AiConfig(reads_opp_per_game=5, reads_prog_per_game=5, reads_games_per_shard=2, reads_workers=1)
    meta = rd.build_data(run, cfg)
    assert meta["games"] == 3 and meta["new_games"] == 3 and meta["shards"] == 2
    groups = list(rd.shards(run))
    assert [len(g["games"]) for g in groups] == [2, 1] and all(g["opp"] and g["prog"] for g in groups)
    seeds = [s for g in groups for s in g["games"]]
    monkeypatch.setattr(rd, "game_samples", lambda *a, **k: pytest.fail("取り出し済みの対局をたどり直した"))
    again = rd.build_data(run, cfg)
    assert again["new_games"] == 0 and again["games"] == 3 and again["high_starts"] == meta["high_starts"]
    recent = rd.build_data(run, cfg, max_games=2, recent=True)  # 新しい方から2対局。外れた対局の分は消える
    assert recent["games"] == 2 and recent["new_games"] == 0
    assert [s for g in rd.shards(run) for s in g["games"]] == seeds[::-1][:2]
    assert len(os.listdir(tmp_path / "reads" / "games")) == 4
    # 壊れた控えは、まだ取り出していない対局として、たどり直す
    monkeypatch.undo()
    monkeypatch.setenv("MJ_READS_DIR", str(tmp_path / "reads"))
    note = next(p for p in sorted(os.listdir(tmp_path / "reads" / "games")) if p.endswith(".json"))
    open(tmp_path / "reads" / "games" / note, "w").close()
    assert rd.build_data(run, cfg, max_games=2, recent=True)["new_games"] == 1


def test_parallel_extraction_writes_the_same_data(tmp_path, monkeypatch):
    # 対局を複数のプロセスに分けて取り出しても、1つのプロセスで取り出したものと、ファイルの中身まで同じ
    run = str(tmp_path)
    _machine_records(os.path.join(run, "records"), games=3)
    out = {}
    for workers in (1, 2):
        monkeypatch.setenv("MJ_READS_DIR", str(tmp_path / f"reads{workers}"))
        cfg = AiConfig(reads_opp_per_game=5, reads_prog_per_game=5, reads_workers=workers)
        meta = rd.build_data(run, cfg)
        games = tmp_path / f"reads{workers}" / "games"
        out[workers] = (meta, {p: (games / p).read_bytes() for p in sorted(os.listdir(games))})
    assert out[1] == out[2] and len(out[1][1]) == 6


def test_full_truth_only_at_needed_steps_gives_the_same_samples(tmp_path, monkeypatch):
    # ロンとツモの正解を、要る歩だけで数えても、全部の歩で数えたときと、取り出すデータは同じ。
    # 本体の記録は、歩ごとに増えた分だけを足しても、本体の記録の全部と同じ
    path = _machine_records(str(tmp_path), games=3)
    for rec in read_records(path):
        light = rd.game_samples(rec, 40, 60, np.random.default_rng(1))
        with monkeypatch.context() as m:
            m.setattr(rd, "_full_truth_steps", lambda points, *_: set(range(len(points))))
            full = rd.game_samples(rec, 40, 60, np.random.default_rng(1))
        assert pickle.dumps(light) == pickle.dumps(full)
        _, kyoku_events, _, _ = rd._replay_points(rec)
        env = None
        for st in replay(rec):
            env = st.env
        whole = env.mjai_log  # 再生を終えた本体の記録の全部（局ごとの記録は、最初の局の始まりから）
        first = next(i for i, e in enumerate(whole) if e["type"] == "start_kyoku")
        assert [e for k in kyoku_events for e in k] == whole[first:]
        assert env.mjai_log_from(len(whole)) == [] and env.mjai_log_from(3) == whole[3:]


def test_light_truth_equals_the_full_truth_except_ron_and_tsumo_at_every_step(tmp_path):
    # 軽い正解（ロンとツモを数えない）の向聴数・手牌・安全な牌の数・山は、全部の歩で、全部の正解と同じ
    path = _machine_records(str(tmp_path), games=2)
    steps = 0
    for rec in read_records(path):
        for st in replay(rec):
            light, full = rd.Truth.of(st.env, full=False), rd.Truth.of(st.env)
            for name in ("shanten", "hand", "wall", "safe", "unsafe"):
                a, b = getattr(light, name), getattr(full, name)
                assert a.dtype == b.dtype and np.array_equal(a, b), name
            assert light.ron is None and light.ron_tier is None and light.tsumo_tier is None
            steps += 1
    assert steps > 500


def test_next_table_number_is_found_from_the_newest_record_files(tmp_path):
    # 作り直しのとき、続きの卓の番号は、新しい方のファイルだけから分かる（全部の牌譜を読まない）
    folder = str(tmp_path / "records")
    writer = RecordWriter(folder, 2)  # 1つのファイルに2対局
    for table in (0, 1, 2, 4, 3):  # 打ち終わる順は、番号の順とは限らない
        rec = GameRecorder(writer, 1000 + table, "4p-east", "tenhou")
        rec.rec["table"] = table
        rec.rec["final"] = {}
        writer.write(rec.rec)
    assert len(os.listdir(folder)) == 3
    assert max(cy.recorded_tables(folder, 2)) == max(cy.recorded_tables(folder)) == 4
    assert cy.recorded_tables(folder, 1) == {3}


def test_vs_gen_row_is_latest_mean_minus_generation_mean():
    """最新の重みと過去の世代の成績差は、過去の世代が座った局での、席ごとの平均の差。"""

    def result(vs_gen):
        return pl.Result(0, "4p-east", 0, [], [], [], 1, vs_gen=vs_gen)

    # 最新の席3つの合計 +6（平均 +2）、過去の世代の席2つの合計 −6（平均 −3）→ 差は +5
    row = ln.vs_gen_row([result([2, 5.0, 1, -4.0]), result([1, 1.0, 1, -2.0])])
    assert row == {"vs_gen": 5.0, "vs_gen_seats": 2}
    # 過去の世代が1席も座らなかったら、差は測れない（0 とは書かない）
    assert ln.vs_gen_row([result([0, 0.0, 0, 0.0])]) == {"vs_gen": None, "vs_gen_seats": 0}
    assert ln.vs_gen_row([]) == {"vs_gen": None, "vs_gen_seats": 0}
    assert "対前世代 +5.0" in cy.short_line({"stage": "learn", "update": 1, "vs_gen": 5.0})
    assert "対前世代 -" in cy.short_line({"stage": "learn", "update": 1})
