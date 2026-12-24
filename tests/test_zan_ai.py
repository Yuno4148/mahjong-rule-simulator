"""ザンルールの対局AI（docs/sanma_zan_ai_design.md）の試験。短時間で済む範囲だけ。"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from riichienv import ActionType, RiichiEnv, SanmaRule, zan_inputs_batch, zan_step_batch
from riichienv.zan_ai import collect, endval, fit, iterate, luck, play
from riichienv.zan_ai import model as zm
from riichienv.zan_ai.model import KINDS, ZanNet, ZanValueNet, adapt_state, best, collate, compose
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
    assert len(keys) == len(set(keys)) == 15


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


def test_decisions_are_grouped_by_the_number_of_tokens_for_inference():
    # 推論は、入力のトークンの数が近い判断どうしをまとめて行う。組は、決めた数（INFER_ROWS）より小さくしない。
    def job(n: int) -> tuple:
        return None, 0, {"n_discards": n, "n_melds": 0, "n_cands": 1}

    jobs = [job(n) for n in (30, 5, 60, 1, 45, 12)]
    assert play._groups(list(range(6)), jobs) == [[3, 1, 5, 0, 4, 2]]  # 少ないときは、1組（トークンの数の順）
    many = [job(n % 97) for n in range(3 * play.INFER_ROWS + 10)]
    groups = play._groups(list(range(len(many))), many)
    assert len(groups) == 3 and sorted(j for g in groups for j in g) == list(range(len(many)))
    assert all(len(g) >= play.INFER_ROWS for g in groups)
    tops = [max(many[j][2]["n_discards"] for j in g) for g in groups]
    lows = [min(many[j][2]["n_discards"] for j in g) for g in groups]
    assert tops[0] <= lows[1] and tops[1] <= lows[2]  # 組の中は、トークンの数が近いものどうし
    # 組の数は、決めた数（INFER_GROUPS）まで。
    lots = [job(n % 97) for n in range(10 * play.INFER_ROWS * play.INFER_GROUPS)]
    assert len(play._groups(list(range(len(lots))), lots)) == play.INFER_GROUPS


def test_grouping_decisions_for_inference_does_not_change_outputs():
    # 同じ判断の並びを「まとめずに1回で推論」した場合と「トークンの数の順に組に分けて推論」した場合で、出力が一致する。
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", play.table_seed(11, i), [0, 0, 0], False, False) for i in range(4)]
    net, items = _net(dims), []
    for _ in range(40):
        jobs = play._gather(tables, 2)
        items += [inp for _, _, inp in jobs]
        play._advance(tables, play._infer(jobs, [net], dims, torch.device("cpu")), 2)
    assert len(items) >= 32
    idx = list(range(len(items)))
    groups = play._groups(idx, [(None, None, x) for x in items], most=4, rows=8)
    assert len(groups) >= 2

    def run(chunks: list[list[int]]) -> dict[int, torch.Tensor]:
        out = {}
        with torch.no_grad():
            for group in chunks:
                logits, _ = net(collate([items[i] for i in group], dims, torch.device("cpu")))
                logp = torch.log_softmax(logits.float(), dim=-1)
                for row, i in enumerate(group):
                    out[i] = logp[row, : items[i]["n_cands"]]
        return out

    plain = run([idx])
    grouped = run(groups)
    for i in idx:
        assert torch.allclose(plain[i], grouped[i], atol=1e-5)
        assert int(plain[i].argmax()) == int(grouped[i].argmax())


def test_collate_writes_every_decision_at_its_own_place():
    # 入力をまとめる処理（全件のデータをつなげて1回で書き込む）が、判断を1件ずつ書き込んだ場合と同じ結果になる。
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", play.table_seed(5, i), [0, 0, 0], False, False) for i in range(4)]
    net, items = _net(dims), []
    for _ in range(60):
        jobs = play._gather(tables, 2)
        items += [inp for _, _, inp in jobs]
        play._advance(tables, play._infer(jobs, [net], dims, torch.device("cpu")), 2)
    assert len({(x["n_discards"], x["n_melds"], x["n_cands"]) for x in items}) > 10  # 長さの違う判断が混ざっている
    batch = collate(items, dims, torch.device("cpu"))
    counts = {"round": 1, "players": 3, "kinds": 35, "hand": 1}
    for i, it in enumerate(items):
        for k, d in zip(KINDS, dims):
            rows = np.frombuffer(it[k], dtype="<f4").reshape(-1, d)
            c = counts.get(k, len(rows))
            assert len(rows) == c == it.get("n_" + k, c)
            assert np.array_equal(batch[k][i, :c].numpy(), rows), k
            assert not batch[k][i, c:].any(), k  # 足した分は、値が0
            seen = batch[k + "_mask"][i].tolist()
            # 本当のトークンがある所だけが見える。捨て牌・副露がない判断は、1つ目だけを見える所にする。
            assert seen == [j < max(c, 1) for j in range(len(seen))], k
        n = it["n_cands"]
        assert batch["cand_kind"][i, :n].tolist() == list(it["cand_kind"])
        assert batch["cand_base"][i, :n].tolist() == np.frombuffer(it["cand_base"], dtype="<i2").tolist()
        assert batch["cand_tie"][i, :n].tolist() == np.frombuffer(it["cand_tie"], dtype="<u2").tolist()
        assert (batch["cand_kind"][i, n:] == -1).all() and (batch["cand_base"][i, n:] == -1).all()


def test_fast_hand_evaluation_matches_reference():
    # 4色の表引き番号を使い回してまとめて出す手の値（向聴数・受け入れ・待ち・好形・好形テンパイ率）が、
    # 確かめ用の元の計算とすべて同じ値になることを、対局の判断で確かめる。
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", play.table_seed(7, i), [0, 0, 0], False, False) for i in range(4)]
    net = _net(dims)
    checked = mismatch = 0
    for _ in range(120):
        jobs = play._gather(tables, 2)
        for t, pid, _ in jobs:
            got = t.env.zan_inputs_profile(t.obs[pid], True)
            checked += got["good_rate_checked"]
            mismatch += got["good_rate_mismatch"]
        play._advance(tables, play._infer(jobs, [net], dims, torch.device("cpu")), 2)
    assert checked > 500
    assert mismatch == 0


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
    # 牌効率で進めてリーチできるときは必ずリーチする打ち手なら、リーチ後のツモ切りで選べる行動が1つだけの
    # 判断が必ず起こる。記録を残さない卓ではそれを推論せず、残す卓では推論する。
    class _RiichiNet:
        def __call__(self, batch):
            logits = -batch["cand_tie"].float()
            is_riichi = (batch["cand_kind"] == zm.RIICHI) | (batch["cand_kind"] == zm.OPEN_RIICHI)
            logits = torch.where(is_riichi, torch.full_like(logits, 1000.0), logits)
            logits = logits.masked_fill(~batch["cands_mask"], float("-inf"))
            values = torch.zeros((logits.shape[0], 2), device=logits.device)
            return logits, values

    rule = play.make_rule("zan")
    dims = input_dims(rule)
    net = _RiichiNet()
    tables_skip = [
        play.new_table(rule, "3p-red-half", play.table_seed(777, i), [0, 0, 0], False, True) for i in range(2)
    ]
    meter_skip: dict = {}
    play.play(tables_skip, [net], dims, torch.device("cpu"), None, 2, meter_skip)
    assert meter_skip.get("forced", 0) > 0

    tables_rec = [play.new_table(rule, "3p-red-half", play.table_seed(777, 0), [0, 0, 0], True, True)]
    meter_rec: dict = {}
    play.play(tables_rec, [net], dims, torch.device("cpu"), None, 2, meter_rec)
    assert "forced" not in meter_rec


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


def test_values_are_built_from_the_direct_number_and_the_gap_by_candidate_kind():
    # 設計書 4.2。1行目：自分の番（打牌2つ、同じ牌のリーチ、オープンリーチ、暗槓、ツモ、華牌）。2行目：応答（見送り、
    # ロン、ポンして打牌、大明槓）。3行目：白ポッチのアガリ牌2つ。4行目：オーラスの終える・続ける。
    k = zm
    kind = torch.tensor(
        [
            [k.DISCARD, k.DISCARD, k.RIICHI, k.OPEN_RIICHI, k.ANKAN, k.TSUMO, k.KITA],
            [k.PASS, k.RON, k.PON, k.DAIMINKAN, -1, -1, -1],
            [k.POCCHI, k.POCCHI, -1, -1, -1, -1, -1],
            [k.END, k.CONTINUE, -1, -1, -1, -1, -1],
        ]
    )
    valid = kind >= 0
    base = torch.full_like(kind, -1)
    base[0, 2], base[0, 3] = 1, 0  # リーチは2つ目の打牌、オープンリーチは1つ目の打牌と同じ牌を切る
    direct = torch.tensor([[0.3, 0.1, 9.0, 9.0, 9.0, 9.0, 9.0]]).repeat(4, 1)
    gap = torch.tensor([[7.0, 7.0, 0.5, -0.2, 0.01, 1.0, -1.0]]).repeat(4, 1)
    s = compose(direct, gap, kind, base, valid)
    # 打牌は直接の数。リーチは同じ牌の打牌 + 差。暗槓・ツモ・華牌は、打牌とリーチの中で最も高い数（0.1 + 0.5）+ 差。
    assert torch.allclose(s[0], torch.tensor([0.3, 0.1, 0.6, 0.1, 0.61, 1.6, -0.4]))
    # 見送りは 0。ロン・ポンして打牌・大明槓は、差そのもの。
    assert torch.allclose(s[1, :4], torch.tensor([0.0, 7.0, 0.5, -0.2]))
    assert torch.allclose(s[2, :2], torch.tensor([0.3, 0.1]))  # 白ポッチのアガリ牌は、直接の数
    assert torch.allclose(s[3, :2], torch.tensor([0.0, 7.0]))  # 終えるは 0、続けるは差
    assert torch.isinf(s[~valid]).all()


def test_base_values_do_not_move_unless_the_base_candidate_was_measured():
    kind = torch.tensor([[zm.DISCARD, zm.DISCARD, zm.RIICHI, zm.TSUMO]])
    valid = kind >= 0
    base = torch.tensor([[-1, -1, 0, -1]])

    def grads(measured):
        direct = torch.tensor([[0.2, 0.5, 0.0, 0.0]], requires_grad=True)
        gap = torch.zeros(1, 4, requires_grad=True)
        s = compose(direct, gap, kind, base, valid, torch.tensor([measured]))
        (s[0, 2] + s[0, 3]).backward()  # リーチ（もとは打牌0）と、ツモ（もとは最も高い打牌1）
        return direct.grad[0].tolist()

    assert grads([True, True, True, True])[:2] == [1.0, 1.0]
    assert grads([False, True, True, True])[:2] == [0.0, 1.0]  # 打牌0を測っていない：リーチのもとの数は動かさない
    assert grads([True, False, True, True])[:2] == [1.0, 0.0]  # 最も高い打牌1を測っていない：ツモのもとの数は動かさない


def test_best_takes_the_highest_number_and_then_the_tie_order():
    inf = float("-inf")
    s = torch.tensor([[0.0, 0.0, 0.0, inf], [0.1, 0.3, 0.3, inf], [0.5, 0.2, 0.1, 0.0]])
    tie = torch.tensor([[2, 0, 1, 0], [0, 2, 1, 0], [3, 2, 1, 0]])
    assert best(s, tie).tolist() == [1, 2, 0]


def test_the_value_net_starts_at_zero_and_plays_by_the_tie_order():
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    tables = [play.new_table(rule, "3p-red-half", play.table_seed(9, i), [0, 0, 0], False, True) for i in range(2)]
    torch.manual_seed(0)
    net = ZanValueNet(dims, 32, 1, 2, 64).eval()
    seen = 0
    for _ in range(40):
        jobs = play._gather(tables, 2)
        if jobs:
            inputs = [inp for _, _, inp in jobs]
            batch = collate(inputs, dims, torch.device("cpu"))
            with torch.no_grad():
                s = net(batch)
            assert (s[batch["cands_mask"]] == 0).all() and torch.isinf(s[~batch["cands_mask"]]).all()
            chosen = best(s, batch["cand_tie"])
            for inp, kinds, bases, ties, c in zip(
                inputs, batch["cand_kind"], batch["cand_base"], batch["cand_tie"], chosen.tolist()
            ):
                n = inp["n_cands"]
                assert kinds[:n].tolist() == [cand[0] for cand in inp["candidates"]]
                assert sorted(ties[:n].tolist()) == list(range(n))  # 同点のときの順位は、候補に1つずつ
                assert ties[c] == 0  # 学習前は全て同点なので、順位が最も上の候補を選ぶ
                for i in range(n):
                    if kinds[i] in (zm.RIICHI, zm.OPEN_RIICHI):  # もとになる候補は、同じ種類の牌を切るだけの候補
                        b = int(bases[i])
                        assert kinds[b] == zm.DISCARD
                        assert inp["candidates"][b][1].tile // 4 == inp["candidates"][i][2] // 4
                    else:
                        assert bases[i] == -1
                seen += 1
        # 対局は、いまの進め方（確率で選ぶ PPO のネット）で進める。ここで確かめるのは、入力と、新しいネットの出力だけ。
        chosen = play._infer(jobs, [_net(dims)], dims, torch.device("cpu"))
        play._advance(tables, chosen, 2)
    assert seen > 40


def test_the_error_is_smallest_when_differences_match_the_teaching_values():
    # 設計書 5.8。測った候補の間で、ネットが出す数の差が、教える値の差と同じなら、誤差は 0（高さを留める項を除く）。
    kind = torch.tensor([[zm.DISCARD, zm.DISCARD, zm.DISCARD, zm.RIICHI], [zm.PASS, zm.RON, -1, -1]])
    measured = torch.tensor([[True, True, True, False], [True, True, False, False]])
    teach = torch.tensor([[0.25, 0.125, -0.5, 0.0], [0.0, 0.25, 0.0, 0.0]])
    lam = torch.tensor([fit.LAMBDA_DISCARD, fit.LAMBDA_OTHER])
    inf = float("-inf")
    same = torch.tensor([[1.25, 1.125, 0.5, 5.0], [-0.5, -0.25, inf, inf]], requires_grad=True)
    value = fit.loss(same, teach, measured, lam, 0.0, kind)
    value.backward()
    assert value.item() < 1e-9 and same.grad.abs().max().item() < 1e-6
    # ずれがあれば、ネットが出す数を、教える値の差に近づける向きに直す。測っていない候補は、直さない。
    s = torch.tensor([[0.0, 0.0, 0.0, 5.0], [0.0, 0.0, inf, inf]], requires_grad=True)
    fit.loss(s, teach, measured, lam, 0.0, kind).backward()
    g = s.grad
    assert g[0, 0] < 0 < g[0, 2] and g[0, 3] == 0
    assert g[1, 1] < 0 < g[1, 0]
    # 測った候補が1つ以下のデータは、誤差に入れない。
    one = torch.tensor([[True, False, False, False], [False, False, False, False]])
    assert fit.loss(s.detach(), teach, one, lam, 1.0, kind).item() == 0.0


def test_the_height_term_holds_the_mean_of_measured_discards_at_zero():
    kind = torch.tensor([[zm.DISCARD, zm.DISCARD, zm.TSUMO]])
    measured = torch.tensor([[True, True, True]])
    teach = torch.tensor([[0.4, 0.2, 0.9]])
    lam = torch.tensor([fit.LAMBDA_DISCARD])
    s = torch.tensor([[0.4, 0.2, 0.9]])
    assert fit.loss(s, teach, measured, lam, 0.0, kind).item() < 1e-9
    assert np.isclose(fit.loss(s, teach, measured, lam, 0.5, kind).item(), 0.5 * 0.3**2)  # 打牌の平均 0.3 の2乗 × K


def test_the_share_of_measured_values_falls_with_the_iteration():
    assert np.isclose(fit.gain(1), 0.9)
    assert np.isclose(fit.gain(5), 0.9 * 2 ** (-2 / 3))
    assert fit.gain(17) < fit.gain(5) < fit.gain(1)
    assert fit.gain(5, 0.5) > fit.gain(5)  # 運の分を引いた効き目が大きいほど、実測の割合を上げる
    assert torch.allclose(fit.teaching(torch.tensor([1.0]), torch.tensor([0.0]), 0.25), torch.tensor([0.75]))


def test_rounds_ended_and_settlement_now_work_through_a_game():
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    t = play.new_table(rule, "3p-red-half", play.table_seed(3, 0), [0, 0, 0], False, True)
    assert t.env.zan_rounds_ended() == 0
    s0 = t.env.zan_settlement_now()
    assert s0 is not None and len(s0) == 3 and sum(s0) == 0
    play.play([t], [_net(dims)], dims, torch.device("cpu"), None, 2)
    assert t.env.done()
    assert t.env.zan_rounds_ended() >= 1
    assert t.env.zan_settlement_now() == t.env.zan_chips()["settle"]


def test_classify_decision_and_select_candidates_follow_the_design():
    class _A:
        def __init__(self, tile: int | None = None):
            self.tile = tile

    def make_inp(kinds: list[int], **kw) -> dict:
        cands = [(k, _A(i), None) for i, k in enumerate(kinds)]
        base = {
            "n_cands": len(kinds),
            "candidates": cands,
            "all_last": False,
            "attacked": False,
            "wall_remaining": 50,
            "safest_discard": None,
            "scene": 0,
        }
        return base | kw

    assert collect.classify_decision(make_inp([zm.DISCARD])) is None
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.DISCARD], wall_remaining=46)) == "discard_early"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.DISCARD], wall_remaining=45)) == "discard_mid"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.DISCARD], wall_remaining=22)) == "discard_late"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.DISCARD], attacked=True)) == "discard_attacked"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.RIICHI, zm.KITA])) == "riichi"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.TSUMO, zm.RIICHI])) == "win"
    assert collect.classify_decision(make_inp([zm.DISCARD, zm.TSUMO], all_last=True)) == "win_all_last"
    assert collect.classify_decision(make_inp([zm.PASS, zm.PON])) == "call"
    assert collect.classify_decision(make_inp([zm.PASS, zm.DAIMINKAN, zm.PON])) == "kan"
    assert collect.classify_decision(make_inp([zm.POCCHI, zm.POCCHI])) == "pocchi"
    assert collect.classify_decision(make_inp([zm.END, zm.CONTINUE])) == "all_last"

    # 打牌（序盤）は、選べる打牌の全てを比べる。
    inp = make_inp([zm.DISCARD] * 8)
    got = collect.select_candidates(inp, [0.0] * 8, list(range(8)), 0, "discard_early", __import__("random").Random(0))
    assert got == list(range(8))
    # 攻められているときは最大6つ＋打った候補で、最も安全な打牌も含まれる。
    inp_att = make_inp([zm.DISCARD] * 10, attacked=True, safest_discard=9)
    got_att = collect.select_candidates(
        inp_att,
        [float(10 - i) for i in range(10)],
        list(range(10)),
        8,
        "discard_attacked",
        __import__("random").Random(0),
    )
    assert 0 in got_att and 9 in got_att and 8 in got_att and len(got_att) <= 7


def test_collect_chunks_saves_measured_values_and_resumes(tmp_path):
    rule = play.make_rule("zan")
    dims = input_dims(rule)
    torch.manual_seed(0)
    net = ZanValueNet(dims, 32, 1, 2, 64).eval()
    rates = {k: 0.25 for k in collect.SAMPLE_RATES}
    summary1 = collect.collect_chunks(
        tmp_path,
        net,
        rule,
        dims,
        torch.device("cpu"),
        iteration=1,
        n_games=2,
        chunk_size=1,
        train_seed=123,
        workers=2,
        max_active=64,
        half=False,
        sample_rates=rates,
    )
    assert summary1["chunks"] == 2 and summary1["completed_chunks"] == 2 and summary1["skipped_chunks"] == 0
    assert summary1["records"] > 0 and summary1["rollouts"] > 0
    recs = collect.load_chunks(tmp_path)
    assert len(recs) == summary1["records"]
    for rec in recs:
        assert sum(rec["measured"]) >= 2
        assert rec["measured"][rec["played"]]
    # 集めたデータがそのまま collate → ZanValueNet → fit.loss に通る。
    batch = collate([r["inputs"] for r in recs[:8]], dims, torch.device("cpu"))
    n_c = batch["cands"].shape[1]
    measured = torch.zeros(len(recs[:8]), n_c, dtype=torch.bool)
    teach = torch.zeros(len(recs[:8]), n_c, dtype=torch.float32)
    for i, r in enumerate(recs[:8]):
        m = len(r["measured"])
        measured[i, :m] = torch.tensor(r["measured"], dtype=torch.bool)
        teach[i, :m] = torch.tensor(r["values"], dtype=torch.float32) / fit.SCALE
    s = net(batch, measured)
    lam = torch.full((len(recs[:8]),), fit.LAMBDA_DISCARD)
    val = fit.loss(s, teach, measured, lam, 0.9, batch["cand_kind"])
    assert torch.isfinite(val)
    # 再開：終わった印のある塊は飛ばす。1塊だけ消せば、その塊だけ作り直す。
    summary2 = collect.collect_chunks(
        tmp_path,
        net,
        rule,
        dims,
        torch.device("cpu"),
        iteration=1,
        n_games=2,
        chunk_size=1,
        train_seed=123,
        workers=2,
        half=False,
        sample_rates=rates,
    )
    assert summary2["skipped_chunks"] == 2 and summary2["completed_chunks"] == 0
    collect.chunk_paths(tmp_path, 1)[1].unlink()
    summary3 = collect.collect_chunks(
        tmp_path,
        net,
        rule,
        dims,
        torch.device("cpu"),
        iteration=1,
        n_games=2,
        chunk_size=1,
        train_seed=123,
        workers=2,
        half=False,
        sample_rates=rates,
    )
    assert summary3["skipped_chunks"] == 1 and summary3["completed_chunks"] == 1


def test_iteration_runs_all_four_stages_and_resumes(tmp_path):
    cfg = iterate.IterConfig(
        width=32,
        layers=1,
        heads=2,
        ff=64,
        seed=5,
        workers=2,
        max_active=64,
        half=False,
        chunk_size=1,
        games_override=2,
        batch_size=16,
        eval_walls=1,
        device="cpu",
    )
    runner = iterate.IterRunner(tmp_path, cfg)
    assert runner.next_iteration() == 1
    rates = {k: 0.25 for k in collect.SAMPLE_RATES}
    row1 = runner.run_iteration(1, sample_rates=rates)
    assert row1["iteration"] == 1 and row1["steps"] >= 1
    assert runner.version_path(1).exists() and runner.version_path(2).exists()
    assert runner.next_iteration() == 2

    ev_rows = [json.loads(x) for x in (tmp_path / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ev_rows) == 1 and ev_rows[0]["update"] == 1 and ev_rows[0]["games"] == 3
    assert np.isclose(ev_rows[0]["chips"], ev_rows[0]["chips_per_new_seat"])
    # 進み具合の画面（progress.html）が読む全項目がそろっている。
    html = (Path(__file__).parents[1] / "src/riichienv/zan_ai/progress.html").read_text(encoding="utf-8")
    groups = json.loads(re.search(r'<script type="application/json" id="groups">(.*?)</script>', html, re.S)[1])
    for title, _, items, *_ in groups:
        assert all(key in ev_rows[0] for key, _ in items), title

    # 反復1の4段目の印だけ消して再開すると、1〜3段目を飛ばして4段目からやり直せる。
    (tmp_path / "iter_000001" / "stage4_eval.done").unlink()
    assert runner.next_iteration() == 1
    runner.run_iteration(1, sample_rates=rates)
    assert runner.next_iteration() == 2


def _step_plain(env: RiichiEnv, obs: dict) -> dict:
    acts = {}
    for pid, o in obs.items():
        la = o.legal_actions()
        if la:
            acts[pid] = next((a for a in la if a.action_type in (ActionType.PASS, ActionType.DISCARD)), la[0])
    return env.step(acts)


def test_seat_draw_order_matches_normal_without_calls():
    # 鳴き・カンがない局では、席ごとの並びと普通の山の順で、3席とも全く同じツモ牌になる。
    rule = play.make_rule("zan")
    seed = play.table_seed(99, 0)
    e_norm = RiichiEnv(game_mode="3p-red-half", seed=seed, rule=rule)
    e_seat = RiichiEnv(game_mode="3p-red-half", seed=seed, rule=rule)
    assert not e_norm.zan_seat_draw_order()
    e_seat.set_zan_seat_draw_order(True)
    obs_n, obs_s = e_norm.reset(), e_seat.reset()
    assert e_seat.zan_seat_draw_order()
    for _ in range(80):
        if e_norm.zan_rounds_ended() > 0 or e_norm.done():
            break
        obs_n, obs_s = _step_plain(e_norm, obs_n), _step_plain(e_seat, obs_s)
    tsumo_n = [(e["actor"], e["pai"]) for e in e_norm.mjai_log if e["type"] == "tsumo"]
    tsumo_s = [(e["actor"], e["pai"]) for e in e_seat.mjai_log if e["type"] == "tsumo"]
    assert len(tsumo_n) > 10 and tsumo_n == tsumo_s


def test_seat_draw_order_preserves_each_seats_draws_across_pon():
    # ポンが起きたとき、他家のツモ牌の並びは、見送った枝とポンした枝で変わらない。
    rule = play.make_rule("zan")
    for k in range(30):
        env = RiichiEnv(game_mode="3p-red-half", seed=play.table_seed(2026, k), rule=rule)
        env.set_zan_seat_draw_order(True)
        obs = env.reset()
        for _ in range(40):
            if env.done() or env.zan_rounds_ended() > 0:
                break
            pon_seat = next(
                (pid for pid, o in obs.items() if any(a.action_type == ActionType.PON for a in o.legal_actions())),
                None,
            )
            if pon_seat is None:
                obs = _step_plain(env, obs)
                continue
            e_pon, e_pass = env.clone(), env.clone()
            a_pon, a_pass = {}, {}
            for pid, o in obs.items():
                la = o.legal_actions()
                if not la:
                    continue
                if pid == pon_seat:
                    a_pon[pid] = next(a for a in la if a.action_type == ActionType.PON)
                    a_pass[pid] = next(a for a in la if a.action_type == ActionType.PASS)
                else:
                    p = next((a for a in la if a.action_type == ActionType.PASS), la[0])
                    a_pon[pid] = a_pass[pid] = p
            for branch_env, b_obs in ((e_pon, e_pon.step(a_pon)), (e_pass, e_pass.step(a_pass))):
                cur = b_obs
                for _ in range(6):
                    if branch_env.done() or branch_env.zan_rounds_ended() > 0:
                        break
                    cur = _step_plain(branch_env, cur)
            for other in range(3):
                if other == pon_seat:
                    continue
                d_pon = [e["pai"] for e in e_pon.mjai_log if e["type"] == "tsumo" and e["actor"] == other]
                d_pass = [e["pai"] for e in e_pass.mjai_log if e["type"] == "tsumo" and e["actor"] == other]
                common = min(len(d_pon), len(d_pass))
                assert d_pon[:common] == d_pass[:common]
            return
    raise AssertionError("ポンできる場面が見つからなかった")


def test_luck_adjustment_reduces_variance_by_cross_fit():
    # 合成データで、偶数・奇数半荘の交差最小二乗が運の分を引いてぶれを減らすことを確かめる（設計書 5.7）。
    rng = np.random.default_rng(0)
    true_w = np.zeros(luck.LUCK_DIM, dtype=np.float64)
    true_w[0], true_w[4] = 3.0, -2.0
    recs = []
    for gid in range(600):
        x = rng.normal(0.0, 1.0, size=(3, luck.LUCK_DIM))
        y = x @ true_w + rng.normal(0.0, 0.2, size=3)
        recs.append(
            {
                "game_id": gid,
                "kind": "discard_mid",
                "measured": [True, True, True],
                "values": y.tolist(),
                "luck": x.tolist(),
            }
        )
    adjusted, eff_r = luck.apply_luck_adjustment(recs)
    assert len(adjusted) == len(recs)
    assert eff_r > 0.8


def test_rollin_endval_and_aux_work_end_to_end(tmp_path):
    # 5〜8番目（手を替えた続き・局の終わりの値の学習と切り替え・運の引き算・補助出力）を通して確かめる。
    cfg = iterate.IterConfig(
        width=32,
        layers=1,
        heads=2,
        ff=64,
        seed=11,
        workers=2,
        max_active=64,
        half=False,
        chunk_size=2,
        games_override=2,
        keep_data_iters=1,
        endval_min_games=2,
        batch_size=16,
        eval_walls=1,
        device="cpu",
    )
    runner = iterate.IterRunner(tmp_path, cfg)
    rates = {k: 0.2 for k in collect.SAMPLE_RATES}
    r_rates = {k: 0.25 for k in collect.ROLLIN_RATES}
    row = runner.run_iteration(1, sample_rates=rates, rollin_rates=r_rates)
    assert row["steps"] >= 1 and "luck_r" in row
    recs = collect.load_chunks(tmp_path / "iter_000001" / "data")
    assert any(r["source"] == "rollin_root" for r in recs)
    assert all("luck" in r and "opp" in r and "outcomes" in r for r in recs)

    # 局の終わりの値のネットは3席の和が常に0になり、1段目の学習・切り替えが動く。
    states = torch.load(tmp_path / "iter_000001" / "end_states.pt", map_location="cpu", weights_only=False)
    assert len(states) > 0
    ev_net = endval.train_end_value_net([(3, states)], current_iter=4, device=torch.device("cpu"), seed=0)
    preds = endval.predict_states(ev_net, states[:4], torch.device("cpu"))
    assert np.allclose(preds.sum(axis=1), 0.0, atol=1e-4)
    rate_mono = endval.monotonicity_violation_rate(ev_net, states[:8], torch.device("cpu"))
    assert 0.0 <= rate_mono <= 1.0
