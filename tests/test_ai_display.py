"""学習中の表示（設計メモ版161）と、警報（設計メモ版160）のテスト。PyTorch が入っていないときは飛ばす。

- 更新ごとの1行が短い（スマートフォンの画面幅でも折り返さない）。
- 評価のたびに、比べる表（(a) 評価の一覧、(b) 10回ずつの平均）が出て、RUN/report.txt に上書きされる。
- report の表が、評価の記録から正しい行を作る。前の名前の記録（docs/ai_handover/logs/）でも作れる。
- 日本語と数字が混ざっても、列がそろう（全角を2として数える）。
"""

import mimetypes
import os
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from riichienv.ai import report  # noqa: E402
from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.features import Normalizer  # noqa: E402

SMALL = dict(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=6,
    minibatch_turns=64,
    epochs=1,
    batch_decisions=150,
    eval_every=1,
    eval_games=4,
    eval_multi_games=2,
    save_every=1000,
    snapshot_every=0,
    gen_every=1,
    outcome_hidden=16,
    outcome_layers=2,
)
NORM = Normalizer(riichi_sticks=1.0, honba=1.0, score=10000.0)
LOGS = os.path.join(os.path.dirname(__file__), "..", "docs", "ai_handover", "logs")
LINE_LIMIT = train_mod.LINE_WIDTH  # 更新ごとの1行の、表示の幅の目安


def prepare(folder, cfg):
    os.makedirs(folder, exist_ok=True)
    NORM.save(os.path.join(folder, "normalization.json"))
    return str(folder)


def eval_entry(mean, err, win, tenpai, deal_in, push=0.25, points=False):
    out = {
        "games": 512,
        "win_rate": win,
        "tenpai_rate": tenpai,
        "deal_in_rate": deal_in,
        "seconds": 1.0,
        "push": {"mean": push, "histogram": [1] * 10},
    }
    out.update({"points_mean": mean, "points_stderr": err} if points else {"delta_mean": mean, "delta_stderr": err})
    return out


def sample_eval_rows():
    """設計メモ版161の表の例（更新30までの実際の値）。"""
    data = {
        10: ((-1.249, 0.133, 0.020, 0.059, 0.129), (-12.09, 0.51), (-18.90, 0.71)),
        20: ((-1.244, 0.120, 0.023, 0.078, 0.143), (-10.95, 0.60), (-16.35, 0.65)),
        30: ((-1.381, 0.124, 0.021, 0.086, 0.160), (-11.00, 0.49), (-16.55, 0.66)),
    }
    rows = []
    for update, (one, east, half) in data.items():
        rows.append(
            {
                "update": update,
                "single": eval_entry(*one),
                "east": eval_entry(*east, 0.01, 0.02, 0.15, points=True),
                "half": eval_entry(*half, 0.01, 0.02, 0.15, points=True),
            }
        )
    return rows


def update_rows(n, **extra):
    return [
        {
            "update": i,
            "games_total": i * 10,
            "mean_score_delta": 0.0,
            "final_approx_kl": 0.001 * i,
            "final_clip_frac": 0.1,
            "push_mean": 0.2 + 0.001 * i,
            "entropy": 2.0,
            "rss_gb": 1.0,
            **extra,
        }
        for i in range(1, n + 1)
    ]


# ---- 表の部品 ----


def test_display_width_counts_full_width_as_two():
    assert report.display_width("abc") == 3 and report.display_width("更新") == 4
    assert report.display_width("1局 素点") == 1 + 2 + 1 + 4 and report.display_width("±") == 1


def test_table_columns_line_up_with_japanese_and_numbers():
    lines = report.format_table(
        [["更新"], ["1局 素点", "和了"], ["東風戦"]],
        [["10", "-1.249±0.133", "2.0%", "-12.09±0.51"], ["1000", "3.5", "12.9%", "-"]],
    )
    assert len({report.display_width(x) for x in lines}) == 1  # 全部の行の幅が同じ
    bars = [[i for i, c in enumerate(x) if c == "|"] for x in lines]
    # 「|」の位置を表示の幅で数えると、全部の行で同じ
    widths = [[report.display_width(x[:i]) for i in b] for x, b in zip(lines, bars)]
    assert all(w == widths[0] for w in widths) and len(widths[0]) == 2


# ---- (a) 評価の表 ----


def test_eval_table_makes_one_row_per_evaluation_from_the_records():
    lines = report.eval_compare_table(sample_eval_rows())
    assert len(lines) == 1 + 3
    assert lines[0].startswith("更新")
    assert "1局 素点" in lines[0] and "東風戦" in lines[0] and "半荘戦" in lines[0] and "押し度" in lines[0]
    first, last = lines[1], lines[3]
    for text in ("10", "-1.249±0.133", "2.0%", "5.9%", "12.9%", "-12.09±0.51", "-18.90±0.71", "0.250"):
        assert text in first, text
    for text in ("30", "-1.381±0.124", "2.1%", "8.6%", "16.0%", "-11.00±0.49", "-16.55±0.66"):
        assert text in last, text
    assert len({report.display_width(x) for x in lines}) == 1
    # 新しい評価の行は、下に増える
    more = report.eval_compare_table(sample_eval_rows() + [{**sample_eval_rows()[0], "update": 40}])
    assert more[:4] == lines and more[4].lstrip().startswith("40")
    assert report.eval_compare_table([]) == ["（評価の記録がまだない）"]


def test_eval_table_without_multi_games_shows_dashes():
    rows = [{"update": 5, "single": eval_entry(0.5, 0.1, 0.1, 0.2, 0.1)}]
    line = report.eval_compare_table(rows)[1]
    assert "0.500±0.100" in line and line.count("-") == 2  # 東風戦・半荘戦は「-」


# ---- (b) 学習中の表 ----


def test_learning_table_averages_by_ten_updates():
    rows = update_rows(25, entropy_discard=2.0, entropy_call=1.0, draw_rate=0.4, win_rate=0.05, delta_latest=0.5)
    for r in rows[10:20]:
        r["delta_latest"] = 1.5
        r["delta_gen"] = -1.0
    lines = report.learn_compare_table(rows)
    assert len(lines) == 1 + 3
    labels = [x.split("|")[0].strip() for x in lines[1:]]
    assert labels == ["1〜10", "11〜20", "21〜25"]
    assert "0.50" in lines[1] and "1.50" in lines[2] and "-1.00" in lines[2]  # 素点（最新・過去）の平均
    assert "0.0055" in lines[1]  # kl の平均（0.001×(1〜10)の平均）
    assert "40.0%" in lines[1] and "5.0%" in lines[1]  # 流局率・和了率
    assert "E打牌" in lines[0] and "E九種" in lines[0]
    assert report.learn_compare_table([]) == ["（更新の記録がまだない）"]


def test_learning_table_falls_back_to_total_score_and_single_entropy_for_old_records():
    rows = update_rows(3)
    rows[0]["mean_score_delta"] = -3.0
    lines = report.learn_compare_table(rows)
    assert "全体" in lines[0] and "E打牌" not in lines[0]
    assert "-1.00" in lines[1]  # 混ざった卓の記録がなければ、全体の素点の増減（3回の平均）
    assert lines[1].count(" - ") >= 1  # 記録にない値は「-」


# ---- 前の名前の記録（docs/ai_handover/logs/）でも表が作れる ----


@pytest.mark.parametrize("name", ["stage1_run1", "stage1_run1_ext", "audit_trial_a5fe671", "audit_lr0_a5fe671"])
def test_report_tables_are_made_from_old_named_logs(name):
    folder = os.path.join(LOGS, name)
    if not os.path.exists(os.path.join(folder, "log.jsonl")):
        pytest.skip("記録がない")
    text = report.run_tables(folder)
    assert "評価（全ツッパの機械3人が相手）" in text and "学習中（10回ずつの平均）" in text
    evals = report.read_jsonl(os.path.join(folder, "eval.jsonl"))
    updates = [r for r in report.read_jsonl(os.path.join(folder, "log.jsonl")) if "event" not in r]
    if not updates:
        pytest.skip("更新の記録がない")
    table = report.eval_compare_table(evals)
    assert len(table) == 1 + len(evals)  # 評価1回につき1行
    assert len(report.learn_compare_table(updates)) == 1 + len({(r["update"] - 1) // 10 for r in updates})
    assert "全体" in text  # 前の記録には、判断の種類ごとのエントロピーがない
    full = report.run_tables(folder, detail=True)  # report コマンドの表（詳しい表つき）も作れる
    assert "[更新ごと]" in full and "[注意]" in full


# ---- 学習の途中の表示 ----


def run_training(tmp_path, updates=3, **kw):
    cfg = AiConfig(**{**SMALL, **kw})
    run = prepare(tmp_path / "run", cfg)
    lines: list[str] = []
    texts: list[str] = []
    orig = report.write_report_file

    def spy(folder, text):
        texts.append(text)
        return orig(folder, text)

    report.write_report_file = spy
    try:
        train_mod.train(cfg, run, max_updates=updates, log=lines.append)
    finally:
        report.write_report_file = orig
    return run, lines, texts


def test_update_line_is_short_and_has_only_the_listed_values(tmp_path):
    run, lines, _ = run_training(tmp_path, updates=3)
    update_lines = [x for x in lines if re.match(r"^更新\d+ ", x)]
    assert len(update_lines) == 3
    for x in update_lines:
        assert report.display_width(x) <= LINE_LIMIT, (report.display_width(x), x)
        for part in ("素点", "kl", "clip", "打切", "押", "判/秒", "G"):
            assert part in x
        for gone in ("損失", "価値", "報酬", "局/秒", "止めた対局", "エントロピー"):
            assert gone not in x  # ほかの値は log.jsonl にだけ残す
    # 長い行は、表だけ
    assert max(report.display_width(x) for x in update_lines) < 70
    assert os.path.exists(os.path.join(run, "log.jsonl"))


def test_evaluation_prints_tables_not_lines_between_update_lines(tmp_path):
    _, lines, _ = run_training(tmp_path, updates=3)
    assert not any(x.lstrip().startswith("評価 ") for x in lines)
    heads = [i for i, x in enumerate(lines) if x == "評価（全ツッパの機械3人が相手）"]
    assert len(heads) == 3  # 評価のたびに表が出る
    # 2つの表：評価の一覧は、評価のたびに1行ずつ増える
    rows_after = [len(re.findall(r"^ *\d+ \|", "\n".join(lines[h : h + 8]), re.M)) for h in heads]
    assert rows_after[0] >= 1
    assert any(x == "学習中（10回ずつの平均）" for x in lines)


def test_report_txt_is_overwritten_at_every_evaluation_and_is_plain_text(tmp_path):
    run, _, texts = run_training(tmp_path, updates=3)
    assert len(texts) == 3
    path = os.path.join(run, "report.txt")
    with open(path, "rb") as f:
        raw = f.read()
    assert not raw.startswith(b"\xef\xbb\xbf")  # BOM なし
    body = raw.decode("utf-8")
    assert body == texts[-1] + "\n"  # 最後の表で上書きされている
    counts = [len(report.eval_compare_table(report.read_jsonl(os.path.join(run, "eval.jsonl")))) - 1]
    assert counts == [3]
    assert [t.count("\n") for t in texts] == sorted(t.count("\n") for t in texts) and texts[0] != texts[-1]
    assert not [n for n in os.listdir(run) if n.endswith(".tmp")]  # 書きかけが残らない
    assert mimetypes.guess_type(path)[0] == "text/plain"
    assert body == report.run_tables(run) + "\n"  # report コマンドの比べる表と同じ


def test_report_txt_write_leaves_the_old_file_if_writing_fails(tmp_path, monkeypatch):
    run = str(tmp_path)
    report.write_report_file(run, "古い表")
    real_replace = os.replace

    def broken(src, dst):
        raise OSError("途中で止まった")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        report.write_report_file(run, "新しい表")
    monkeypatch.setattr(os, "replace", real_replace)
    with open(os.path.join(run, "report.txt"), encoding="utf-8") as f:
        assert f.read() == "古い表\n"  # 書きかけの表に置き換わらない


def test_report_command_prints_the_same_tables(tmp_path, capsys):
    run, _, _ = run_training(tmp_path, updates=2)
    capsys.readouterr()
    report.main(["--run", run])
    out = capsys.readouterr().out
    head = report.run_tables(run).split("\n\n[注意]")[0]
    assert out.startswith(head)  # 同じ表（評価の一覧・10回ずつの平均）が、先頭に出る
    assert "[更新ごと]" in out and "[評価ごと]" in out and "[注意]" in out
    with open(os.path.join(run, "report.txt"), encoding="utf-8") as f:
        assert f.read().split("\n\n[注意]")[0] == head


# ---- 警報（設計メモ版160） ----


def test_row_alerts():
    assert report.row_alerts({"update": 5, "entropy_discard": 1.0, "entropy_kyushu": 0.01}) == [
        "!E 九種のエントロピーが 0.05 を下回った（0.010）"
    ]
    assert report.row_alerts({"update": 201, "win_rate": 0.03})[0].startswith("!W")
    assert report.row_alerts({"update": 200, "win_rate": 0.03}) == []  # 更新200を過ぎてから
    assert report.row_alerts({"update": 300, "win_rate": 0.06}) == []
    assert report.row_alerts({"update": 3, "outcome_nmse": 0.2}, outcome_val=0.1)[0].startswith("!O")
    assert report.row_alerts({"update": 3, "outcome_nmse": 0.15}, outcome_val=0.1) == []  # 1.5倍まで
    assert report.row_alerts({"update": 3, "outcome_nmse": 0.2}) == []  # 検証の損失が分からないときは出さない


def test_trend_alerts_draw_rate_win_rate_and_entropy():
    flat = update_rows(250, draw_rate=0.40, win_rate=0.04, entropy_discard=2.0, entropy_call=0.01)
    notes = report.trend_alerts(flat, [])
    assert any(n.startswith("!D") for n in notes)  # 更新200を過ぎても、流局率が下がらない
    assert any(n.startswith("!W") for n in notes)  # 和了率が5%に届かない
    assert any(n.startswith("!E 鳴き") for n in notes)
    falling = update_rows(250, win_rate=0.08, entropy_discard=2.0)
    for r in falling:
        r["draw_rate"] = 0.5 - r["update"] * 0.0006
    assert report.trend_alerts(falling, []) == []
    early = update_rows(150, draw_rate=0.4, win_rate=0.01)
    assert report.trend_alerts(early, []) == []  # 更新200までは出さない


def test_trend_alert_for_prediction_error():
    rows = update_rows(30, outcome_nmse=0.20)
    assert report.trend_alerts(rows, [], outcome_val=0.1)[0].startswith("!O")
    assert report.trend_alerts(rows, [], outcome_val=0.2) == []


def self_play_case(machine, gaps, n_evals=6):
    """評価 n_evals 回（10回ごと）。区間ごとの点差（最新−過去）と、機械相手の評価。"""
    updates, evals = [], []
    for i in range(n_evals + 1):
        for j in range(10):
            n = i * 10 + j + 1
            updates.append({"update": n, "delta_latest": gaps[i] / 2, "delta_gen": -gaps[i] / 2})
        if i >= 1:
            evals.append({"update": i * 10, "single": eval_entry(machine[i - 1], 0.1, 0.1, 0.1, 0.1)})
    return updates, evals


def test_self_play_alert_when_only_self_play_improves():
    # 区間0〜5の点差は良くなる。機械相手の評価は、最初の評価を超えないまま5回続く
    gaps = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    updates, evals = self_play_case([-1.0, -1.1, -1.2, -1.1, -1.05, -1.0], gaps)
    notes = report.trend_alerts(updates, evals)
    assert any(n.startswith("!S") for n in notes)
    # 機械相手の評価も良くなっていれば、出ない
    updates, evals = self_play_case([-1.0, -0.9, -0.8, -0.7, -0.6, -0.5], gaps)
    assert not any(n.startswith("!S") for n in report.trend_alerts(updates, evals))
    # 自分どうしの点差が良くならなければ、出ない
    updates, evals = self_play_case([-1.0, -1.1, -1.2, -1.1, -1.05, -1.0], [1.0] * 7)
    assert not any(n.startswith("!S") for n in report.trend_alerts(updates, evals))
    # 評価が6回に満たない・混ざった卓の記録がないときは、出さない
    updates, evals = self_play_case([-1.0] * 4, gaps[:5], n_evals=4)
    assert not any(n.startswith("!S") for n in report.trend_alerts(updates, evals))
    plain = [{k: v for k, v in u.items() if not k.startswith("delta_")} for u in updates]
    assert report.trend_alerts(plain, evals) == []


def test_alerts_are_written_to_the_note_section_and_the_log(tmp_path):
    rows = update_rows(250, draw_rate=0.4, win_rate=0.04, entropy_discard=2.0)
    text = report.build_tables(rows, [], {}, run_name="x")
    assert "!D" in text and "!W" in text and "[注意] \n" in text + "\n"
    run, _, _ = run_training(tmp_path, updates=2)
    logged = [r for r in report.read_jsonl(os.path.join(run, "log.jsonl")) if "event" not in r]
    assert all(isinstance(r["alerts"], list) for r in logged)
