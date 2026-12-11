"""一人麻雀の評価モデルの学習（solo_nets.py・solo_learn.py）：網の出力の形、相手が関わる入力を見ないこと、
試行を並べて打つこと、1巡が通ること、保存と読み込み。"""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv import parse_hand  # noqa: E402
from riichienv.ai import runs, solo  # noqa: E402
from riichienv.ai import solo_check as sc  # noqa: E402
from riichienv.ai import solo_goal as sg  # noqa: E402
from riichienv.ai import solo_learn as sl  # noqa: E402
from riichienv.ai.inputs import DISCARD, PASS, PON, group_slices  # noqa: E402
from riichienv.ai.solo_nets import REACH_DIM, SOLO_DROP, SoloBrain, to_unit, to_value  # noqa: E402

CPU = torch.device("cpu")


def first_allowed(asks):
    return [allowed[0] for _, allowed, _ in asks]


def scenes(n=3):
    """最初の判断の場面を、いくつか集める。"""
    out = []

    def grab(scene, allowed, ctx):
        out.append(scene)
        return allowed[0]

    for seed in range(n):
        solo.run(solo.Start(me=seed % 4), seed, 0, grab)
    return out[:n] if len(out) >= n else out


def tiny():
    return sl.SoloConfig(
        hands=2,
        walls=2,
        chunk=8,
        width=32,
        layers=1,
        batch=32,
        check_hands=1,
        check_walls=2,
        skew_share=0.0,
        doras="all",
        teach=0,
    )


def test_values_are_one_per_candidate_within_the_range_of_the_aim():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    sc = scenes(3)
    for aims in ([0, 0, 0], [1, 2, 3], [0, 2, 0]):
        vals = brain.values(sc, aims, CPU)
        assert [len(v) for v in vals] == [s.n_cands for s in sc]
        assert all(((v >= solo.value_low(a)) & (v <= 1)).all() for v, a in zip(vals, aims))
    assert to_unit(-1.0, 2) == 0.0 and to_unit(0.5, 2) == 0.75 and to_unit(0.5, 0) == 0.5
    assert to_value(0.75, 3) == 0.5 and to_value(0.75, 0) == 0.75


def test_forms_are_one_chance_per_candidate_and_form():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    sc = scenes(2)
    for aim in (0, 3):
        logits, forms, shapes, _ = brain.outputs(sc, [aim] * 2, CPU)
        assert forms.shape == (*logits.shape, len(solo.FORM_NAMES))
        assert shapes.shape == (*logits.shape, solo.SHAPE_DIM)
        chances = brain.forms(sc, aim, CPU)
        assert [c.shape for c in chances] == [(s.n_cands, len(solo.FORM_NAMES)) for s in sc]
        assert all(((c >= 0) & (c <= 1)).all() for c in chances)
    # 役は、まとめずに1つずつ。一人麻雀で数えない役（偶然役・一発・裏ドラなど）は入れない
    names = solo.FORM_NAMES
    assert len(set(names)) == len(names) and {"国士無双", "七対子", "断幺九", "役牌 白", "立直"} <= set(names)
    assert not {"一発", "裏ドラ", "海底摸月", "嶺上開花"} & set(names)
    assert [names[i] for i in solo.win_forms([2, 1, 31, 32, 16], [1, 1, 2, 1, 2])] == [
        "門前清自摸和", "立直", "一気通貫", "ドラ1枚以上", "ドラ2枚以上", "ドラ3枚以上",
    ]  # fmt: skip
    # 最終形の印：一萬が3枚（0〜2）、九萬が1枚（8 * 4）、和了牌が九萬（34 * 4 + 8）
    assert solo.win_shape([0, 1, 2, 32], 32) == (0, 1, 2, 32, 144)


def test_a_net_saved_before_the_forms_output_still_loads(tmp_path):
    tr = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    tr.round()
    tr.save(str(tmp_path))
    path = tmp_path / "solo.pt"
    d = torch.load(path, weights_only=False)
    d["brain"] = {k: v for k, v in d["brain"].items() if ".shape." not in k}  # 最終形の印の出力がなかった頃の網
    torch.save(d, path)
    other = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    other.load(str(tmp_path))
    sc = scenes(2)
    for x, y in zip(tr.brain.values(sc, [0, 2], CPU), other.brain.values(sc, [0, 2], CPU)):
        assert np.allclose(x, y)  # 値は、そのまま
    assert other.round()["round"] == 2  # 続けて学べる
    d["brain"].pop(next(k for k in d["brain"] if ".head." in k))
    torch.save(d, path)
    with pytest.raises(SystemExit):
        sl.Trainer(tiny(), CPU, log=lambda *_: None).load(str(tmp_path))


def test_a_net_saved_before_the_reach_marks_still_loads(tmp_path):
    tr = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    tr.round()
    name = "points.enc.proj.cand.weight"
    with torch.no_grad():  # 足した入力の列が0の網は、印がなかった頃の網と同じ答えを出す
        tr.brain.points.enc.proj.cand.weight[:, -REACH_DIM:] = 0
    tr.save(str(tmp_path))
    path = tmp_path / "solo.pt"
    d = torch.load(path, weights_only=False)
    at = [n for n, _ in tr.brain.named_parameters()].index(name)
    d["brain"][name] = d["brain"][name][:, :-REACH_DIM].clone()  # 届く区分の印がなかった頃の網
    for key in ("exp_avg", "exp_avg_sq"):
        d["opt"]["state"][at][key] = d["opt"]["state"][at][key][:, :-REACH_DIM].clone()
    torch.save(d, path)
    other = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    other.load(str(tmp_path))
    sc = scenes(2)
    for s in sc:
        s.reach = np.full((s.n_cands, 2), 3, dtype=np.int8)
    for x, y in zip(tr.brain.values(sc, [0, 2], CPU), other.brain.values(sc, [0, 2], CPU)):
        assert np.allclose(x, y)  # 値は、そのまま
    assert other.round()["round"] == 2  # 続けて学べる（Adam の状態も、広げてある）


def test_the_reach_marks_feed_the_points_model_only():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    (s,) = scenes(1)
    before = brain.values([s, s], [0, 2], CPU)
    s.reach = np.full((s.n_cands, 2), -1, dtype=np.int8)
    for x, y in zip(before, brain.values([s, s], [0, 2], CPU)):
        assert np.allclose(x, y)  # 印のない場面は、どの区分にも届かない扱い
    s.reach[0] = (1, 3)  # その形のままで3900以上、リーチ込みで跳満に届く
    speed, points = brain.values([s, s], [0, 2], CPU)
    assert np.allclose(speed, before[0]) and not np.allclose(points, before[1])
    low = np.array(s.reach)
    low[0] = (1, 2)  # 区分が違えば、入力が違う（届く・届かないの0・1ではない）
    s.reach = low
    assert not np.allclose(points, brain.values([s], [2], CPU)[0])


def test_the_aim_changes_the_points_model_only():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    sc = scenes(1)
    a, b = brain.values(sc, [1], CPU)[0], brain.values(sc, [3], CPU)[0]
    assert not np.allclose(a, b)  # 打点評価モデルは、狙いで値が変わる


def test_opponent_related_inputs_are_not_used():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    s = scenes(1)[0]
    before = [brain.values([s], [aim], CPU)[0] for aim in (0, 2)]
    for name in SOLO_DROP:
        kind, group = name.split(".", 1)
        arr = getattr(s, kind)
        for sl_ in group_slices(kind, {group}):
            arr[..., sl_] = arr[..., sl_] + 7.0  # 相手が関わるまとまりを書き換える
    after = [brain.values([s], [aim], CPU)[0] for aim in (0, 2)]
    for x, y in zip(before, after):
        assert np.allclose(x, y, atol=1e-6)


def test_specs_share_walls_across_aims():
    starts = [solo.start_of(1, me=0), solo.start_of(2, me=1)]
    specs = sl.specs_of(starts, 3, 10**6)
    assert len(specs) == 2 * 3 * 4
    by_aim = {aim: sorted(s.wall_seed for s in specs if s.aim == aim) for aim in range(4)}
    assert by_aim[0] == by_aim[1] == by_aim[2] == by_aim[3] and len(set(by_aim[0])) == 6


def test_run_many_matches_playing_one_by_one():
    starts = [solo.start_of(11, me=1), solo.start_of(12, me=2)]
    specs = sl.specs_of(starts, 2, 10**6)
    many = sl.run_many(specs, first_allowed, threads=4)
    for spec, t in zip(specs, many):
        one = solo.run(spec.start, spec.wall_seed, spec.aim, lambda scene, allowed, ctx: allowed[0])
        assert (t.won, t.klass, t.value, t.short, t.n_decisions) == (
            one.won, one.klass, one.value, one.short, one.n_decisions,
        )  # fmt: skip


def test_a_round_runs_and_saves(tmp_path):
    tr = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    row = tr.round()
    assert row["round"] == 1 and tr.rounds == 1
    assert all(math.isfinite(v) and v > 0 for v in row["loss"].values())
    for name in solo.AIMS:
        assert row["all"]["deal"][name]["trials"] == 2 * 2 and row["all"]["deal"][name]["decisions"] > 0
        r = row["all"]["deal"][name]
        assert -1.0 <= r["value"] <= 1.0 and r["win"] + r["short"] <= r["tenpai"] <= 1.0
        assert 0.0 <= r["miss"] <= 1.0 - r["win"] - r["short"]
        assert 0.0 <= r["riichi"] <= 1.0 and r["ankan"] >= 0 and sum(r["classes"]) == round(r["win"] * 4)
        assert (r["win_draws_left"] is None) == (r["win"] == 0)
        assert len(r["forms"]) == len(solo.FORM_NAMES) and r["forms"][0] == round(r["win"] * 4)  # 門前ツモは、和了の数
    parts = ("", "_form", "_shape", "_win", "_grad", "_grad_max")
    # 流局したときのテンパイの確率は、速度評価モデルだけが、流局で終わった試行があったときに学ぶ
    assert set(row["loss"]) - {"points_teach", "speed_tenpai"} == {
        f"{n}{p}" for n in ("speed", "points") for p in parts
    } | {"points_own"}
    assert len(row["starts"]) == 2 and all(s.startswith("席") and "ドラ表示" in s for s in row["starts"])
    assert "テンパイ" in sl._line(row)
    check = tr.check()
    assert check["stage"] == "check" and check["all"]["deal"]["speed"]["trials"] == 2 and "record" not in check
    for name in ("speed", "points"):  # 網の中の様子：層ごとに、4つの大きさ
        n = check["nets"][name]
        assert n["spread"] >= 0 and 0 <= n["ties"] <= 1 and math.isfinite(n["head_bias"]) and len(n["layers"]) == 1
        assert all(math.isfinite(v) and v >= 0 for d in n["layers"] for v in d.values())
    assert "候補の値の幅" in sl._line(check)
    tr.save(str(tmp_path))
    tr.cfg.keep_every, tr.cfg.keep_range = 0, "1-1"  # 別の名前で残すのは、当たる巡だけ
    tr.keep(str(tmp_path))
    assert (tmp_path / "solo_0001.pt").exists()
    tr.cfg.keep_range = "2-3"
    tr.keep(str(tmp_path / "x"))  # 当たらない巡では、何もしない（無いフォルダでも落ちない）
    sc = scenes(2)
    before = tr.brain.values(sc, [0, 2], CPU)
    other = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    other.load(str(tmp_path))
    assert other.rounds == 1
    for x, y in zip(before, other.brain.values(sc, [0, 2], CPU)):
        assert np.allclose(x, y)


def test_picker_explores_only_among_allowed():
    torch.manual_seed(0)
    brain = SoloBrain(32, 1)
    sc = scenes(2)
    asks = [(s, [0, 1], {"aim": a, "guided": False}) for s, a in zip(sc, (0, 3))]
    for explore in (0.0, 1.0):
        pick = sl.picker(brain, CPU, explore, random.Random(1))
        assert all(c in (0, 1) for _ in range(5) for c in pick(asks))


@pytest.mark.parametrize("dealer", [False, True])
def test_check_builds_the_first_draw_scene(dealer):
    tiles, _ = parse_hand("123456789m123p5s9p")
    env, obs, me = sc.scene_for(tiles, 116, dealer)
    assert me == (0 if dealer else 1) and env.oya == 0
    assert sorted(env.hands[me]) == sorted(tiles) and env.drawn_tile == tiles[13]
    assert env.dora_indicators == [116]
    torch.manual_seed(0)
    rows = sc.table(SoloBrain(32, 1), env, obs, CPU)
    names = [r["name"] for r in rows]
    assert "9p（ツモ切り）" in names and any(n.startswith("リーチして") for n in names)
    assert all(len(r["values"]) == 4 and 0 <= r["values"][0] <= 1 for r in rows)
    assert all(-1 <= v <= 1 for r in rows for v in r["values"][1:])
    assert solo.tile_name(16) == "赤5m" and solo.tile_name(17) == "5m" and solo.tile_name(124) == "白"


def test_midpoints_from_trials_become_later_starts():
    cfg = tiny()
    cfg.mid_keep, cfg.mid_share, cfg.hands = 1.0, 1.0, 2
    tr = sl.Trainer(cfg, CPU, log=lambda *_: None)
    first = tr.round()
    assert "mid" not in first["all"]  # 最初の巡は、まだ途中の場面がない
    assert len(tr.pool) >= cfg.hands and all(s.kind == "mid" and s.scene is not None for s in tr.pool)
    second = tr.round()
    assert second["all"]["mid"]["speed"]["trials"] == 2 * 2 and "deal" not in second["all"]  # 出発点2つとも、途中の場面
    start = tr.pool[0]
    env, obs = solo.deal(start, 5)
    assert list(env.hands[start.me]) == list(start.scene.hands[start.me]) and list(obs) == [start.me]


def test_replay_plays_the_same_deals_and_walls_without_learning(tmp_path):
    cfg = tiny()
    cfg.hands, cfg.mid_share, cfg.explore = 1, 0.0, 0.0
    tr = sl.Trainer(cfg, CPU, log=lambda *_: None)
    assert [s.hand for s in tr._deals(0, 1)] == [s.hand for s in tr._deals(0, 1)]
    assert tr._deals(0, 1)[0].hand != tr._deals(1, 1)[0].hand
    assert [tr._deals(r, 1)[0].me for r in range(5)] == [0, 1, 2, 3, 0]  # 出発点が1つの巡でも、席が回る
    assert [s.me for s in tr._deals(2, 4)] == [2, 3, 0, 1]
    tr.round()
    before = {k: v.clone() for k, v in tr.brain.state_dict().items()}
    a, b = tr.replay(1), tr.replay(1)
    assert a["stage"] == "replay" and a["of"] == 1 and "loss" not in a
    assert a["all"] == b["all"] and a["all"]["deal"]["speed"]["trials"] == 2  # 同じ手牌・同じ山なので、同じ結果
    assert all(torch.equal(v, before[k]) for k, v in tr.brain.state_dict().items())  # 学ばせていない


def test_cli_runs_saves_and_replays(tmp_path, capsys):
    args = ["--run", str(tmp_path), "--device", "cpu", "--hands", "1", "--walls", "2", "--chunk", "8"]
    args += ["--width", "32", "--layers", "1", "--check-hands", "1", "--check-walls", "2"]
    sl.main([*args, "--rounds", "1"])
    assert (tmp_path / "solo.pt").exists()
    sl.main([*args, "--replay", "1"])
    assert "1巡目の打ち直し" in capsys.readouterr().out


def test_a_round_plays_every_dora_setting_on_the_same_walls_and_adds_teacher_trials():
    cfg = tiny()
    cfg.hands, cfg.walls, cfg.chunk, cfg.teach, cfg.doras = 1, 16, 64, 4, "all,no_red,none"
    tr = sl.Trainer(cfg, CPU, log=lambda *_: None)
    specs = sl.specs_of(tr._deals(0, 1), 16, 10**6, tr.doras)
    by_dora = {d: sorted((s.wall_seed, s.aim) for s in specs if s.start.doras == d) for d in solo.DORAS}
    assert by_dora["all"] == by_dora["no_red"] == by_dora["none"] and len(by_dora["all"]) == 16 * 4
    assert len({(s.start.hand, s.start.dora, s.start.me) for s in specs}) == 1  # 手牌も、ドラ表示牌の位置の牌も、同じ
    extra = tr._teach(specs, 0)
    assert extra and all(s.kind == "teach" and s.aim for s in extra)
    assert all((s.guide.klass >= solo.AIM_CLASS[s.aim]).any() for s in extra)  # 狙いに届く最終形のある山だけ
    for doras in solo.DORAS:  # 狙いごと・ドラの出し方ごとに、`teach` 個まで。山1つにつき、1回
        for aim in (1, 2, 3):
            mine = [s for s in extra if s.start.doras == doras and s.aim == aim]
            assert len(mine) <= 4 and len({s.wall_seed for s in mine}) == len(mine)
    row = tr.round()
    assert len(row["starts"]) == 1 and "ドラなし 教師" in sl._line(row) and "教師 speed" not in sl._line(row)
    for doras in solo.DORAS:
        assert all(row[doras]["deal"][name]["trials"] == 16 for name in solo.AIMS)  # ふつうの回は、そのまま
        taught = row[doras]["teach"]
        assert taught["speed"]["trials"] == 0  # 速度の狙いには、足さない
        for name in solo.AIMS[1:]:
            # 教師の回は、ほとんど和了る（最後のツモの直前のテンパイで、リーチを打てずに届かない回が、少しある）
            assert taught[name]["trials"] <= 4 and (not taught[name]["trials"] or taught[name]["win"] >= 0.5)
    assert row["none"]["teach"]["3900"]["forms"][-3:] == [0, 0, 0]  # ドラなしの局の和了に、ドラはない
    assert all(sum(row["none"][k][n]["forms"][-3:]) == 0 for k in ("deal", "teach") for n in solo.AIMS)
    check = tr.check()
    assert set(check) >= set(solo.DORAS) and all("teach" not in check[d] for d in solo.DORAS)  # 確かめには、足さない
    with pytest.raises(SystemExit):
        sl.Trainer(sl.SoloConfig(doras="all,some"), CPU, log=lambda *_: None)


def test_teacher_trials_can_be_mixed_with_own_trials():
    cfg = tiny()
    cfg.hands, cfg.walls, cfg.chunk, cfg.teach, cfg.teach_first = 1, 16, 64, 4, 0
    row = sl.Trainer(cfg, CPU, log=lambda *_: None).round()
    taught = row["all"]["teach"]
    assert any(taught[n]["trials"] for n in solo.AIMS) and all(0.0 <= taught[n]["win"] <= 1.0 for n in solo.AIMS)
    assert row["all"]["deal"]["speed"]["trials"] == 16
    assert "points_teach" in row["loss"] and "points_own" in row["loss"]  # 混ぜても、分けて記録する


def test_probing_each_chunk_measures_before_and_after_every_fit():
    cfg = tiny()
    cfg.chunk, cfg.probe_chunks = 4, 1
    row = sl.Trainer(cfg, CPU, log=lambda *_: None).round()
    probes = row["chunk_probes"]
    assert probes[0]["teach"] is None and len(probes) == 1 + 4  # 学ばせる前と、まとまり4つのあと
    assert all(p["spread"] >= 0 and len(p["layers"]) == 1 for p in probes)


# ---- 副露付き一人麻雀（卓）


def test_run_many_plays_a_table_as_four_trials():
    start = solo.table_of(21)
    specs = sl.specs_of([start], 2, 10**6)
    results = sl.run_many(specs, first_allowed, threads=2)
    assert all(len(r) == 4 for r in results)
    flat, trials = sl.seat_trials(specs, results)
    assert len(flat) == len(trials) == len(specs) * 4


def test_seat_trials_drop_teacher_seats_without_a_goal_and_mark_only_the_skewed_seat():
    skewed = solo.table_of(22, solo.skewed_start(random.Random(1), me=3, skew="pairs"))
    spec = sl.Spec(skewed, 5, 0, "skew")
    flat, _ = sl.seat_trials([spec], [[solo.Trial() for _ in range(4)]])
    assert [s.kind for s in flat] == ["deal", "deal", "deal", "skew"]
    guides = tuple(sg.table_guides(skewed, 5))
    need = solo.AIM_CLASS[3]  # 跳満以上：届く最終形のある席だけが残る
    kept, _ = sl.seat_trials([sl.Spec(skewed, 5, 3, "teach", guides=guides)], [[solo.Trial() for _ in range(4)]])
    assert len(kept) == sum(bool((g.klass >= need).any()) for g in guides)


def test_a_table_round_learns_from_all_four_seats_and_adds_teacher_tables(tmp_path):
    cfg = sl.SoloConfig(**{**sl.asdict(tiny()), "table": 1, "hands": 1, "walls": 4, "teach": 2, "check_hands": 4})
    tr = sl.Trainer(cfg, CPU, log=lambda *_: None)
    row = tr.round()
    assert all(math.isfinite(v) for v in row["loss"].values())
    assert row["starts"][0].startswith("卓 ")
    for name in solo.AIMS:
        r = row["all"]["deal"][name]
        assert r["trials"] == 4 * 4 and 0.0 <= r["called"] <= 1.0  # 卓1つ × 山4 × 4席
    teach = row["all"].get("teach", {})
    assert all(teach[name]["trials"] <= 2 * 4 for name in solo.AIMS[1:] if name in teach)
    check = tr.check()
    assert check["all"]["deal"]["speed"]["trials"] == 2 * 2 * 4  # 確かめ：決まった2卓（4席ずつ）× 山2


def test_random_pick_decides_call_or_pass_first():
    rng = random.Random(0)
    claim = SimpleNamespace(cand_kinds=np.array([PON] * 10 + [PASS]))
    picks = [sl.at_random(claim, list(range(11)), rng) for _ in range(2000)]
    assert 0.45 < sum(p == 10 for p in picks) / len(picks) < 0.55  # 見送りは、候補の数によらず、半々
    assert len({p for p in picks if p != 10}) == 10  # 鳴くときは、どの候補も選ばれる
    own = SimpleNamespace(cand_kinds=np.array([DISCARD] * 5))
    assert {sl.at_random(own, [1, 3], rng) for _ in range(50)} == {1, 3}


def test_report_data_is_built_from_the_checks_of_one_run(tmp_path):
    from riichienv.ai import solo_report  # noqa: PLC0415

    tr = sl.Trainer(tiny(), CPU, log=lambda *_: None)
    with open(tmp_path / "solo_log.jsonl", "w", encoding="utf-8") as f:
        for row in (tr.round(), tr.check(), tr.round(), tr.check()):
            f.write(sl.json.dumps(row, ensure_ascii=False) + "\n")
    board = solo_report.load(str(tmp_path))  # 並べるモデルを書いた設定がなければ、この学習だけ
    assert len(board.models) == 1 and board.current.current
    assert (board.base, board.per, board.now) == (0, 1, 2)  # 卓の形でなければ、1巡が1セット
    got = solo_report.data(str(tmp_path))  # 画面に出す数字の全部（列がまだないので、行も表もない）
    assert got["name"] == board.current.label and got["answer"] == [] and got["forms"] == []
    assert [g["title"] for g in got["graphs"]] == ["和了", "空振り", "条件のないリーチ"]
    text = sl.json.dumps(got, ensure_ascii=False)  # 画面が読む形（JSON）にできる
    assert "セット" in text and "巡" not in text
    with open(solo_report.__file__.replace(".py", ".html"), encoding="utf-8") as f:
        screen = f.read()  # 画面（見た目と描き方だけ）は、数字のファイルを読んで描く
    assert 'fetch("data.json"' in screen and "巡" not in screen


def test_report_best_column_is_taken_from_every_model():
    from riichienv.ai import solo_report as sr  # noqa: PLC0415

    def rows(base, values):  # 100セットごとに1回の確かめ（和了の割合）
        return [(base + 100 * (i + 1), {"deal": {"3900": {"win": v}}}) for i, v in enumerate(values)]

    old = sr.Model("前の確かめ", rows(0, [0.5, 0.9]), 0, "1人麻雀", True)
    join = sr.Model("つなぎ目", rows(200, [0.2]), 200, "副露付き1人麻雀", True)
    now = sr.Model("いま", rows(300, [0.25, 0.3]), 300, "副露付き1人麻雀", True, current=True)
    board = sr.Board([old, join, now], [], [], 300, 1)
    latest, prev, best = sr.compare(board, "all", "3900", lambda cell: cell["win"] * sr.TRIALS)
    assert (latest.x, prev.x, best.x) == (500, 400, 200)  # 最高は、全部のモデルの中から（測った形が違う0.9も相手）
    assert round(best.mean) == round(0.9 * sr.TRIALS)


def test_report_graphs_of_one_kind_carry_one_peak():
    from riichienv.ai import solo_report as sr  # noqa: PLC0415

    rows = [(100 * (i + 1), {"deal": {"3900": {"win": 0.5}, "7700": {"win": 0.1}}}) for i in range(2)]
    board = sr.Board([sr.Model("いま", rows, 0, "副露付き1人麻雀", True, current=True)], [{"round": 200}], [], 0, 1)
    got = sr.graph(board, "和了", "win")
    assert got["peak"] == 128 and len(got["rows"]) == 2  # 画面は、どの行の縦の目盛りも、多い行（128回）に合わせる
    assert got["rows"][1]["lines"] == [[[100, 25.6], [200, 25.6]]] and got["rows"][1]["now"] == 25.6


def test_odds_learn_only_from_own_trials():
    """確率の出力は、評価モデルが自分で打った回の場面だけから学ぶ。教師の回の場面は、損失に入らない。"""
    me = SimpleNamespace(device="cpu")
    odds = torch.tensor([[0.0, 0.0], [5.0, 0.0]])  # 1行目：自分で打った回、2行目：教師の回
    trials = [
        SimpleNamespace(won=False, drawn=False, drawn_tenpai=False),
        SimpleNamespace(won=False, drawn=True, drawn_tenpai=True),
    ]
    win, tenpai = sl.Trainer._odds_losses(me, odds, trials, [True, False], True)
    assert win.item() == pytest.approx(math.log(2.0), abs=1e-6)  # 自分で打った回の1行だけ（ロジット0、正解0）
    assert tenpai.item() == 0.0  # 流局で終わった試行は教師の回だけなので、学ばせる行がない


def test_cli_fresh_moves_the_old_run_and_reset_odds_keeps_the_rest(tmp_path, monkeypatch, capsys):
    """`--fresh` は前の中身を archive に移して始め直す。`--reset-odds` は、その網の確率の出力の重みだけを
    初めの値に戻す。"""
    monkeypatch.setattr(runs, "ROOT", str(tmp_path))
    run = tmp_path / "solo"
    args = ["--run", str(run), "--device", "cpu", "--hands", "1", "--walls", "2", "--chunk", "8"]
    args += ["--width", "32", "--layers", "1", "--check-hands", "1", "--check-walls", "2", "--check-every", "100"]
    sl.main([*args, "--rounds", "1", "--fresh"])
    assert (run / "solo.pt").exists() and (run / "out.log").exists()
    with pytest.raises(SystemExit):
        sl.main([*args, "--rounds", "2"])  # 前の回があるのに、--resume も --fresh もない
    tr = sl.Trainer(sl.SoloConfig(width=32, layers=1), CPU, log=lambda *_: None)
    tr.load(str(run))
    before = {k: v.clone() for k, v in tr.brain.state_dict().items()}
    tr.reset_odds("points")
    after = tr.brain.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and all(k.startswith("points.odds.") for k in changed)
    sl.main([*args, "--rounds", "1", "--fresh"])
    assert len(list((tmp_path / runs.ARCHIVE).iterdir())) == 1  # 前の中身は archive に1つ
    capsys.readouterr()
