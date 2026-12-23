"""ザンルールの対局AI（docs/sanma_zan_ai_design.md）の試験。短時間で済む範囲だけ。"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from riichienv import SanmaRule, zan_inputs_batch, zan_step_batch
from riichienv.zan_ai import play
from riichienv.zan_ai.model import KINDS, ZanNet, adapt_state
from riichienv.zan_ai.play import Decision, gae
from riichienv.zan_ai.stats import _wins
from riichienv.zan_ai.train import input_dims, main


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
    # 評価でも成績を記録する。chips は、打ち比べの平均チップと同じ値。山1つは、新しい世代の席が9つ（3 + 6）。
    assert np.isclose(ev[0]["chips"], ev[0]["chips_per_new_seat"])
    assert np.isclose(ev[0]["rank1"] + ev[0]["rank2"] + ev[0]["rank3"], 1.0)
    assert ev[0]["games"] == 9 and "win" in ev[0] and "tenpai" in ev[0]
    # 進み具合の画面（progress.html）が読む項目は、評価が記録する項目だけ。1つの見出しの項目は、線の色の数（6つ）まで。
    html = (Path(__file__).parents[1] / "src/riichienv/zan_ai/progress.html").read_text()
    groups = json.loads(re.search(r'<script type="application/json" id="groups">(.*?)</script>', html, re.S)[1])
    for title, kind, items, *scale in groups:
        assert kind in ("rate", "num") and 1 <= len(items) <= 6 and len(scale) <= 1, title
        assert all(key in ev[0] and name for key, name in items), title
    keys = [key for _, _, items, *_ in groups for key, _ in items]
    assert len(keys) == len(set(keys)) == 34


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


def _net(dims: list[int]) -> ZanNet:
    torch.manual_seed(0)
    return ZanNet(dims, 32, 1, 2, 64).eval()


def _play(record: bool, greedy: bool, n: int, seed: int = 777) -> tuple[list, dict]:
    """同じ山・同じ重みで半荘を打つ。チップと、対局の進め方の計測の値を返す。"""
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", seed + i, [0, 0, 0], record, greedy) for i in range(n)]
    meter: dict = {}
    play.play(tables, [_net(dims)], dims, torch.device("cpu"), None, 2, meter)
    return [t.env.chips() for t in tables], meter


def test_table_seeds_are_not_consecutive_numbers():
    # 本体は、半荘の種に局の通し番号を足して局ごとの山を作る。種が近い半荘は同じ山を使うので、種は続き番号にしない。
    seeds = [play.table_seed(0, i) for i in range(2000)] + [play.table_seed(1_000_000_000_000, i) for i in range(2000)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= x < 2**64 for x in seeds)
    ordered = sorted(seeds)
    assert min(b - a for a, b in zip(ordered, ordered[1:])) > 1000  # 1半荘の局の数より、ずっと離れている
    assert play.table_seed(0, 5) == play.table_seed(0, 5)


def test_inputs_computed_together_equal_inputs_computed_one_by_one():
    # 対局の途中のいろいろな場面で、まとめて（並列に）計算した入力が、1件ずつ計算した入力と同じ。
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", 4242 + i, [0, 0, 0], True, False) for i in range(3)]
    net = _net(dims)
    seen = 0
    for _ in range(60):
        waiting = [(t, pid) for t in tables if not t.done for pid in sorted(t.obs) if t.obs[pid].legal_actions()]
        envs, obs = [t.env for t, _ in waiting], [t.obs[pid] for t, pid in waiting]
        one = [t.env.zan_inputs(t.obs[pid]) for t, pid in waiting]
        for threads in (1, 4):
            got = zan_inputs_batch(envs, obs, threads)
            assert len(got) == len(one)
            for x, y in zip(got, one):
                assert x.keys() == y.keys()
                for k in x:
                    if k == "candidates":
                        assert [(c[0], c[2]) for c in x[k]] == [(c[0], c[2]) for c in y[k]]
                        assert [c[1].to_dict() for c in x[k]] == [c[1].to_dict() for c in y[k]]
                    else:
                        assert x[k] == y[k], k
        seen += len(one)
        chosen = play._infer(play._gather(tables, 2), [net], dims, torch.device("cpu"))
        play._advance(tables, chosen, 2)
    assert seen > 60
    assert zan_inputs_batch([], [], 0) == []


def test_tables_advanced_together_equal_tables_advanced_one_by_one():
    # 卓をまとめて（並列に）進めた結果が、対局の写しを1卓ずつ進めた結果と同じ。
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", 5151 + i, [0, 0, 0], False, True) for i in range(3)]
    net = _net(dims)

    def view(env, obs) -> tuple:
        legal = {pid: [a.to_dict() for a in o.legal_actions()] for pid, o in obs.items()}
        return legal, env.done(), play._key(env), env.zan_chips()

    for _ in range(80):
        chosen = play._infer(play._gather(tables, 2), [net], dims, torch.device("cpu"))
        live = [t for t in tables if not t.done]
        actions = [play._actions(t, chosen) for t in live]
        assert all(actions)
        one = []
        for t, a in zip(live, actions):
            copy = t.env.clone()
            one.append(view(copy, copy.step(a)))
        together = zan_step_batch([t.env for t in live], actions, 3)
        assert [view(t.env, obs) for t, obs in zip(live, together)] == one
        for t, obs in zip(live, together):
            t.obs = obs
            play._after_step(t)
    assert zan_step_batch([], [], 0) == []


def test_skipping_forced_decisions_does_not_change_the_game():
    # 選べる行動が1つしかない判断は、残さない卓では推論せずに打つ。値の最も高い候補を選ぶ打ち方なら、残す卓
    # （すべての判断を推論する）と、結果が同じ。
    chips_skip, meter_skip = _play(record=False, greedy=True, n=2)
    chips_all, meter_all = _play(record=True, greedy=True, n=2)
    assert chips_skip == chips_all
    assert "forced" not in meter_all
    assert {"inputs", "collate", "forward", "pick", "step"} <= set(meter_skip)


def test_forced_decisions_are_played_without_inference():
    # 確率で選ぶ打ち方では、学習前の重みでもリーチが起こり、その後のツモ切りは選べる行動が1つになる
    # （起こるまで、山を替えて打つ）。残す卓では、その判断も推論する。
    forced = 0
    for k in range(6):
        _, meter = _play(record=False, greedy=False, n=4, seed=777 + 10 * k)
        forced = meter.get("forced", 0)
        if forced:
            break
    assert forced > 0
    _, meter = _play(record=True, greedy=False, n=1)
    assert "forced" not in meter


def test_pick_takes_the_best_candidate_when_greedy_and_a_legal_one_otherwise():
    logits = torch.tensor([[0.1, 2.0, float("-inf")], [3.0, float("-inf"), float("-inf")], [0.0, 0.0, 5.0]])
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    cs, lps, vs = play.pick(logits, values, torch.tensor([True, True, True]))
    assert cs == [1, 0, 2]
    assert np.allclose(lps, torch.log_softmax(logits, -1)[[0, 1, 2], [1, 0, 2]].tolist())
    assert vs == values.tolist()
    torch.manual_seed(0)
    for _ in range(20):  # 確率で選ぶときも、選べない候補（-inf）は選ばない。greedy の行は、値の最も高い候補のまま
        cs, _, _ = play.pick(logits, values, torch.tensor([False, False, True]))
        assert cs[0] in (0, 1) and cs[1] == 0 and cs[2] == 2
