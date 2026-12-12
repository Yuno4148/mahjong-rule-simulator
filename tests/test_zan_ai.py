"""ザンルールの対局AI（docs/sanma_zan_ai_design.md）の試験。短時間で済む範囲だけ。"""

import json
from collections import Counter

import numpy as np
import torch

from riichienv import SanmaRule
from riichienv.zan_ai.model import ZanNet, adapt_state
from riichienv.zan_ai.play import Decision, gae
from riichienv.zan_ai.progress import build
from riichienv.zan_ai.progress import main as main_progress
from riichienv.zan_ai.stats import _wins
from riichienv.zan_ai.train import main


def _d(kyoku: int, vb: float, vs: float) -> Decision:
    return Decision(inputs={}, choice=0, logp=0.0, values=(vb, vs), progress=0.0, kyoku=kyoku, bonus_before=0)


def test_gae_cuts_the_bonus_stream_at_the_end_of_each_round():
    # 局0に2つ、局1に1つの判断。祝儀の報酬は局0の2つ目に+1、精算は最後に+2。lam=1・価値0なら、
    # 祝儀の有利さは局0の2つが1、局1は0（次の局の報酬を含めない）。精算の有利さは、どれも2。
    ds = [_d(0, 0, 0), _d(0, 0, 0), _d(1, 0, 0)]
    rr = [(0.0, 0.0, True, False), (1.0, 0.0, False, False), (0.0, 2.0, False, True)]
    adv_b, adv_s, tb, ts = gae(ds, rr, 1.0)
    assert np.allclose(adv_b, [1, 1, 0])
    assert np.allclose(adv_s, [2, 2, 2])


def test_a_tiny_run_trains_evaluates_and_resumes(tmp_path):
    args = [
        "--run",
        str(tmp_path),
        "--updates",
        "1",
        "--n_envs",
        "1",
        "--batch_decisions",
        "30",
        "--minibatch",
        "32",
        "--eval_every",
        "1",
        "--gen_every",
        "1",
        "--eval_walls",
        "1",
        "--device",
        "cpu",
    ]
    main(args)
    main(["--run", str(tmp_path), "--updates", "1", "--device", "cpu"])
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == [1, 2]
    assert "chips" in rows[0] and "win" in rows[0]
    ev = [json.loads(x) for x in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert ev and "chips_per_new_seat" in ev[0]


def test_stats_count_nagashi_yakuman_but_not_as_a_win():

    s = Counter()
    rule = SanmaRule.preset("zan")
    nagashi = {
        "round": 0,
        "winner": 0,
        "loser": None,
        "yaku": [60],
        "yakuman": True,
        "ippatsu": False,
        "ura": 0,
        "pocchi": False,
        "flowers": 4,
    }
    double_ron = [
        {
            "round": 1,
            "winner": 1,
            "loser": 0,
            "yaku": [1],
            "yakuman": False,
            "ippatsu": False,
            "ura": 0,
            "pocchi": False,
            "flowers": 0,
        },
        {
            "round": 1,
            "winner": 2,
            "loser": 0,
            "yaku": [1],
            "yakuman": False,
            "ippatsu": False,
            "ura": 0,
            "pocchi": False,
            "flowers": 0,
        },
    ]
    _wins(s, [nagashi, *double_ron], 0, rule)
    assert s["win"] == 0 and s["yakuman_n"] == 1 and s["flowers4_n"] == 0
    assert s["deal_in"] == 1


def test_saved_weights_carry_over_when_inputs_grow():
    old = ZanNet([5, 4, 3, 3, 3, 3, 3], width=8, layers=1, heads=2, ff=16)
    new = ZanNet([5, 6, 3, 3, 3, 3, 3], width=8, layers=1, heads=2, ff=16)
    weights, changed = adapt_state(old.state_dict(), new)
    new.load_state_dict(weights)
    assert changed
    w = new.proj[1].weight
    assert torch.equal(w[:, :4], old.proj[1].weight) and torch.all(w[:, 4:] == 0)


def test_progress_columns_average_each_ten_updates_and_mark_clear_changes(tmp_path):
    # 更新1〜25。win は、1〜10 が 0.1 と 0.3 の交互、11〜20 が 0.5 と 0.7 の交互、21〜25 は区切りの途中（列にしない）。
    # call_r0 は、更新15からの記録（局ごとの数字の、途中からの記録）。
    rows = []
    for u in range(1, 26):
        base = 0.1 if u <= 10 else 0.5
        row = {"update": u, "games": 9, "win": base + (0.2 if u % 2 else 0.0)}
        if u >= 15:
            row["call_r0"] = 0.25
        rows.append(row)
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "eval.jsonl").write_text(
        json.dumps(
            {
                "update": 20,
                "against": "gen_0000010.pt",
                "walls": 4,
                "chips_per_new_seat": 1.5,
                "ci95_low": -1.0,
                "ci95_high": 4.0,
            }
        )
        + "\n"
    )
    d = build(tmp_path)
    items = {it["key"]: it for g in d["groups"] for it in g["items"]}
    win = items["win"]["cols"]
    assert [c[0] for c in win] == [10, 20]
    assert np.allclose([c[1] for c in win], [0.2, 0.6])
    assert items["win"]["change"]["clear"] is True
    assert np.isclose(items["win"]["change"]["diff"], 0.4)
    assert [c[0] for c in items["call_r0"]["cols"]] == [20]
    assert items["call_r0"]["change"] is None
    assert items["chips"]["cols"] == []
    assert d["last_update"] == 25 and d["games"] == 9
    assert d["evals"] == [{"update": 20, "against": 10, "mean": 1.5, "low": -1.0, "high": 4.0}]


def test_progress_writes_no_nan_when_an_evaluation_has_one_wall(tmp_path):
    (tmp_path / "log.jsonl").write_text(json.dumps({"update": 10, "games": 3, "win": 0.3}) + "\n")
    ev = {"update": 10, "against": "gen_0000000.pt", "walls": 1, "chips_per_new_seat": 2.0}
    (tmp_path / "eval.jsonl").write_text(json.dumps({**ev, "ci95_low": float("nan"), "ci95_high": float("nan")}) + "\n")
    out = tmp_path / "data.json"
    main_progress(["--run", str(tmp_path), "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["evals"][0]["low"] is None and d["evals"][0]["high"] is None
