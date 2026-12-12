"""ザンルールの対局AI（docs/sanma_zan_ai_design.md）の試験。短時間で済む範囲だけ。"""

import json
from collections import Counter

import numpy as np
import torch

from riichienv import SanmaRule
from riichienv.zan_ai.model import KINDS, ZanNet, adapt_state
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


def test_saved_weights_carry_over_when_declaration_inputs_are_removed():
    # 流局時のテンパイの宣言を取り除く前の重み（局59・各者89・候補1341）を、いまの幅（58・86・1339）に合わせる。
    # 宣言の場面以外の入力（各者の宣言は「まだ」、局の場面の「宣言」は0、候補の種類の宣言2つは0）で、出力が同じになる。
    torch.manual_seed(0)
    old_dims, new_dims = [59, 89, 3, 3, 3, 3, 1341], [58, 86, 3, 3, 3, 3, 1339]
    old = ZanNet(old_dims, width=8, layers=1, heads=2, ff=16).eval()
    new = ZanNet(new_dims, width=8, layers=1, heads=2, ff=16).eval()
    weights, changed = adapt_state(old.state_dict(), new)
    new.load_state_dict(weights)
    assert changed
    counts = {"round": 1, "players": 3, "discards": 2, "melds": 1, "kinds": 2, "hand": 1, "cands": 4}
    batch_new = {}
    for k, d in zip(KINDS, new_dims):
        x = torch.rand(1, counts[k], d)
        if k == "cands":
            x[..., :14] = 0
            x[0, torch.arange(4), torch.tensor([0, 5, 11, 13])] = 1  # 候補の種類（打牌・見送り・続ける・白ポッチ）
        batch_new[k], batch_new[k + "_mask"] = x, torch.ones(1, counts[k], dtype=torch.bool)
    batch_old = dict(batch_new)
    r = batch_new["round"]
    batch_old["round"] = torch.cat([r[..., :57], torch.zeros(1, 1, 1), r[..., 57:]], dim=-1)
    p_ = batch_new["players"]
    decl = torch.tensor([0.0, 0.0, 1.0]).expand(1, 3, 3)
    batch_old["players"] = torch.cat([p_[..., :18], decl, p_[..., 18:]], dim=-1)
    c = batch_new["cands"]
    batch_old["cands"] = torch.cat([c[..., :11], torch.zeros(1, 4, 2), c[..., 11:]], dim=-1)
    with torch.no_grad():
        lo, vo = old(batch_old)
        ln, vn = new(batch_new)
    assert torch.allclose(lo, ln, atol=1e-5) and torch.allclose(vo, vn, atol=1e-5)
    # いまの幅の重みには、何もしない。
    again, changed = adapt_state(new.state_dict(), new)
    assert not changed and all(torch.equal(again[k], v) for k, v in new.state_dict().items())


def test_progress_points_average_each_full_ten_updates(tmp_path):
    # 更新1〜25。win は、1〜10 が平均0.2、11〜20 が平均0.6、21〜25 は区切りの途中（点にしない）。
    # call_r0 は、更新15からの記録（区切り11〜20は途中から始まったので点にしない）。
    rows = []
    for u in range(1, 26):
        base = 0.1 if u <= 10 else 0.5
        row = {"update": u, "games": 9, "win": base + (0.2 if u % 2 else 0.0)}
        if u >= 15:
            row["call_r0"] = 0.25
        rows.append(row)
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ev = {"update": 20, "against": "gen_0000010.pt", "walls": 4, "chips_per_new_seat": 1.5}
    (tmp_path / "eval.jsonl").write_text(json.dumps({**ev, "ci95_low": float("nan"), "ci95_high": 4.0}) + "\n")
    out = tmp_path / "data.json"
    main_progress(["--run", str(tmp_path), "--out", str(out)])
    d = json.loads(out.read_text())
    assert d == build(tmp_path)
    items = {it["key"]: it for g in d["groups"] for it in g["items"]}
    win = items["win"]["cols"]
    assert [c[0] for c in win] == [10, 20]
    assert np.allclose([c[1] for c in win], [0.2, 0.6])
    assert items["call_r0"]["cols"] == []
    assert items["chips"]["cols"] == []
    assert d["last_update"] == 25
    assert d["evals"] == [[20, 1.5]]
    assert max(len(g["items"]) for g in d["groups"]) <= 6  # 画面の線の色は6つ


def test_progress_uses_the_last_row_when_an_update_is_recorded_twice(tmp_path):
    # 止めて再開すると、同じ更新が2行になることがある。後の行を使い、区切りの10更新がそろっているかで点にする。
    rows = [{"update": u, "win": 0.2} for u in range(1, 11)] + [{"update": 10, "win": 1.2}]
    rows += [{"update": u, "call_r0": 0.1} for u in (12, 13, 14, 15, 15, 16, 17, 18, 19, 20)]
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    items = {it["key"]: it for g in build(tmp_path)["groups"] for it in g["items"]}
    assert len(items["win"]["cols"]) == 1 and np.isclose(items["win"]["cols"][0][1], 0.3)
    assert items["call_r0"]["cols"] == []
