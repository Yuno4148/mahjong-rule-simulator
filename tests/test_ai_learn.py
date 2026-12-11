"""本番のモデル（設計書9章「本番のモデルの再設計・第2版」）：学ぶ正解、線、区分ごとの表、同じ局の打ち直し、
相手の読みと打牌選択の正解、集計、学習の1回。"""

import json
import os
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv.ai import agent as ag  # noqa: E402
from riichienv.ai import inputs as inp  # noqa: E402
from riichienv.ai import learn as ln  # noqa: E402
from riichienv.ai import learn_numbers as nb  # noqa: E402
from riichienv.ai import nets  # noqa: E402
from riichienv.ai import play as pl  # noqa: E402
from riichienv.ai import reward as rw  # noqa: E402
from riichienv.ai.analysis import AnalysisModel, save_analysis  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.round_table import outcome_table  # noqa: E402
from riichienv.ai.solo_learn import SoloConfig  # noqa: E402
from riichienv.ai.solo_learn import Trainer as SoloTrainer  # noqa: E402


def scene_at() -> SimpleNamespace:
    """局のトークンだけを持つ場面。"""
    return SimpleNamespace(round=np.zeros(inp.DIMS["round"], np.float32))


def step(push: float = 1.0, pull=None) -> pl.Step:
    choice = ag.Choice(push, 0, 1.0, np.zeros((1, nets.ODDS_DIM)), pull=pull)
    return pl.Step(scene_at(), None, None, choice)


def test_end_labels_come_from_the_kyoku_events():
    """相手の読みのモデルの局の結末の見込みの正解：相手ごとの、その局で和了したかと、和了したときの区分（本場の分を
    除いた手の点数で決める）と、その局が牌山が尽きた流局で終わったか。自分の和了は、相手の和了に数えない。"""
    other = {"type": "hora", "actor": 2, "target": 1, "deltas": [0, -8300, 8300, 0]}  # 対面が、下家から満貫（1本場）
    mine = {"type": "hora", "actor": 0, "target": 3, "deltas": [3900, 0, 0, -3900]}
    seg = pl.Segment([step(), step()], 0.0, 0, 0, events=[other, mine], oya=3, honba_paid=300)
    won, klass, drawn = rw.end_labels(seg)
    assert won.tolist() == [0.0, 1.0, 0.0] and klass.tolist() == [-1, 2, -1] and drawn == 0.0
    draw = pl.Segment([step()], 0.0, 0, 0, events=[{"type": "ryukyoku", "reason": "exhaustive_draw"}])
    tg = ln.Trainer.targets(None, [seg, draw])
    assert len(tg["steps"]) == 3 and tg["drawn"].tolist() == [0.0, 0.0, 1.0]
    assert tg["won"][:, 1].tolist() == [1.0, 1.0, 0.0] and tg["klass"][2].tolist() == [-1, -1, -1]


def test_score_parts_follow_the_formula(monkeypatch):
    """候補ごとの点数の材料：狙いごとの和了の確率 P_k（和了の候補は、満たせば1）、W_k − B（B は、相手の和了と流局の
    見込み）、相手ごとの当たる確率 H_o、当たったときの最終成績の変わり方 L_o。"""
    c = nets.CLASSES
    view = torch.zeros(1, nets.VIEW_DIM)
    view[0, nets.E_WIN : nets.E_DEAL] = (torch.arange(c, dtype=torch.float32) * 0.1 + 0.1).repeat(nets.SOURCES)
    view[0, nets.E_TSUMO : nets.E_RON] = -0.2  # 相手のツモは、どれも −0.2
    view[0, nets.E_RON : nets.E_DRAW] = -0.1  # 相手どうしのロンは、どれも −0.1
    view[0, nets.E_DRAW], view[0, nets.E_DRAW + 1] = 0.05, -0.05  # 流局：テンパイ、ノーテン
    view[0, nets.E_DEAL + 0 * c + 2] = -0.5  # 下家への区分2の放銃
    opp = {"end": torch.zeros(1, 3, 1 + c), "draw": torch.zeros(1)}  # 相手はどれも 0.5 で和了、区分は均等。流局 0.5
    odds = torch.zeros(1, 3, nets.ODDS_DIM)
    odds[0, 0] = torch.tensor([0.5, 0.2, 0.1, 0.0, 1.0])  # 候補0：流局したら必ずテンパイ
    odds[0, 1] = torch.tensor([0.4, 0.0, 0.0, 0.0, 0.0])  # 候補1：流局したら必ずノーテン
    odds[0, 2, 4] = 0.5
    win = torch.zeros(1, 3, nets.WIN_DIM)
    win[0, 2, 0], win[0, 2, 3 + 2] = 1.0, 1.0  # 候補2：下家からの区分2のロン
    reads = torch.zeros(1, 3, nets.CAND_READ)
    reads[0, 1, 0] = 0.4  # 候補1は、下家に 0.4 で当たり、当たれば区分2
    reads[0, 1, 3 + 0 * c + 2] = 1.0
    monkeypatch.setattr(nets, "cand_ron_read", lambda x, o: reads)
    x = {"view": view, "cand": torch.zeros(1, 3, 1), "cand_mask": torch.ones(1, 3, dtype=torch.bool)}
    parts = ag.score_parts(x, opp, odds, win)[0]
    others = 3 * 0.5 * (-0.15)  # Σ 相手 Q_o × E_o（E_o ＝（ツモ −0.2 ＋ ロン −0.1）÷ 2）
    w = [0.1, 0.2, 0.3, 0.4]
    for i, (chance, f) in enumerate(((odds[0, 0, :4].tolist(), 0.05), ([0.4, 0, 0, 0], -0.05), ([1, 1, 1, 0], 0.0))):
        base = others + 0.5 * f
        assert parts[i, :4].tolist() == pytest.approx(chance)
        assert parts[i, 4:8].tolist() == pytest.approx([v - base for v in w])
    assert parts[1, 8:].tolist() == pytest.approx([0.4, 0.0, 0.0, -0.5, 0.0, 0.0])
    assert parts[0, 8:].tolist() == pytest.approx([0.0] * 6)


def test_candidate_scores_follow_the_formula():
    """S(c) ＝（1 ＋（w − 1）× g）×［P_1 ×（W_1 − B）＋ Σ_k min(P_k, P_1) ×（W_k − W_{k−1}）］
    ＋ Σ 相手（1 ＋（w − 1）× f_o）× H_o × L_o。w は既定で8。和了することの価値と上がり幅は、負でもそのまま。"""
    parts = torch.zeros(1, 2, nets.PARTS)
    parts[0, :, 0:4] = torch.tensor([[0.5, 0.3, 0.2, 0.1], [0.4, 0.5, 0.0, 0.0]])  # P_k（候補1は P_2 > P_1）
    parts[0, :, 4:8] = torch.tensor([0.3, 0.4, 0.6, 0.7])  # W_k − B
    parts[0, 1, 8], parts[0, 1, 11] = 0.4, -0.5  # 候補1：下家に 0.4 で当たり、当たれば −0.5
    parts[0, 1, 9], parts[0, 1, 12] = 0.2, -0.5  # 候補1：対面に 0.2 で当たり、当たれば −0.5
    # 押しの度合い 0.5、引く度合いは下家 1・対面 0・上家 0
    orders = torch.tensor([[0.5, 1.0, 0.0, 0.0]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    s = rw.candidate_scores(parts, orders, mask)[0].tolist()
    r0 = 0.5 * 0.3 + 0.3 * 0.1 + 0.2 * 0.2 + 0.1 * 0.1
    r1 = 0.4 * 0.3 + 0.4 * 0.1  # min(P_2, P_1) ＝ P_1
    # 押し 0.5 で 4.5倍、下家への引き1で8倍、対面への引き0で1倍
    assert s == pytest.approx([4.5 * r0, 4.5 * r1 + 8 * 0.4 * -0.5 + 1 * 0.2 * -0.5])
    assert rw.ORDER_WEIGHT == AiConfig().learn_order_weight
    old = rw.candidate_scores(parts, orders, mask, 2.0)[0].tolist()
    assert old == pytest.approx([1.5 * r0, 1.5 * r1 + 2 * 0.4 * -0.5 + 1 * 0.2 * -0.5])  # w ＝ 2 は前の式
    # 和了することの価値と上がり幅は、負でもそのまま
    one = torch.zeros(1, 1, nets.PARTS)
    one[0, 0, 0:4] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    one[0, 0, 4:8] = torch.tensor([-0.2, 0.4, 0.3, 0.6])  # 満貫への上がり幅が −0.1
    got = rw.candidate_scores(one, torch.zeros(1, nets.ORDERS), torch.ones(1, 1, dtype=torch.bool))[0, 0].item()
    assert got == pytest.approx(0.5 * -0.2 + 0.5 * 0.6 + 0.5 * -0.1 + 0.5 * 0.3)


def test_push_orders_follow_the_number_of_riichi():
    """押し引きのお題：押しの度合いは、リーチしている相手がいなければ1、1人ならその局の乱数、2人以上なら0。"""
    players = torch.zeros(3, 4, inp.DIMS["players"])
    players[1, 2, nets.RIICHI] = 1.0  # 1つ目の場面：対面がリーチ
    players[2, 1:3, nets.RIICHI] = 1.0  # 2つ目の場面：下家と対面がリーチ
    u = torch.tensor([[0.3]]).repeat(3, 1)
    push, _ = rw.PushOrders()(order_scene(players), u, torch.zeros(3, 1, nets.ODDS_DIM))
    assert push.tolist() == pytest.approx([1.0, 0.3, 0.0])
    # 決め方は設定（learn_push_rule）から：0人なら乱数、1人なら0.5、2人以上なら乱数
    rule = rw.PushOrders.parse_rule("rand,0.5,rand")
    assert rule == (None, 0.5, None)
    assert rw.PushOrders.parse_rule(AiConfig().learn_eval_push_rule) == rw.PushOrders.PUSH_RULE
    assert rw.PushOrders.parse_rule(AiConfig().learn_push_rule) == rw.PushOrders.WALK  # 学習は足し引きで作る
    push, _ = rw.PushOrders(push_rule=rule)(order_scene(players), u, torch.zeros(3, 1, nets.ODDS_DIM))
    assert push.tolist() == pytest.approx([0.3, 0.5, 0.3])
    with pytest.raises(ValueError):
        rw.PushOrders(push_rule=(1.0, 2.0, 0.0))


def order_scene(players, melds=None) -> dict:
    """押し引きのお題が見る場面の入力（各者のトークンと、副露のトークン。候補は1つ）。"""
    b = players.shape[0]
    melds = torch.zeros(b, 1, inp.DIMS["melds"]) if melds is None else melds
    return {
        "players": players,
        "melds": melds,
        "melds_mask": melds.abs().sum(-1) > 0,
        "cand_mask": torch.ones(b, 1, dtype=torch.bool),
    }


def meld(owner: int, ankan: bool = False) -> torch.Tensor:
    """副露のトークン（`owner` は自分から見た席。1が下家）。"""
    t = torch.zeros(inp.DIMS["melds"])
    t[rw.MELD_OWNER + owner] = 1.0
    t[4 + (3 if ankan else 1)] = 1.0  # 暗槓か、ポン
    return t


def test_pulls_follow_riichi_and_melds():
    """相手ごとの引く度合い：リーチしている相手には1、副露のない相手には0、副露のある相手には、副露1つ（暗槓は
    数えない）ごとに脅威0.25で、脅威 ×（1 − 自分の手の良さ）。自分の手の良さは、手牌価値モデルの狙いごとの届く
    見込み（全部の候補の平均）の平均。"""
    players = torch.zeros(1, 4, inp.DIMS["players"])
    players[0, 1, nets.RIICHI] = 1.0  # 下家がリーチ（副露もある）
    melds = torch.stack([meld(1), meld(2), meld(2), meld(3, ankan=True)])[None]  # 対面は2副露、上家は暗槓だけ
    x = order_scene(players, melds)
    x["cand_mask"] = torch.tensor([[True, True, False]])
    odds = torch.zeros(1, 3, nets.ODDS_DIM)
    odds[0, :2, 0] = torch.tensor([0.6, 0.2])  # 速度の届く見込みは 0.4
    odds[0, :2, 1] = torch.tensor([0.1, 0.1])  # 3900以上の届く見込みは 0.1
    good = (0.4 + 0.1 + 0.0 + 0.0) / 4
    assert rw.pulls(x, odds)[0].tolist() == pytest.approx([1.0, 0.5 * (1 - good), 0.0])


def test_trials_fix_only_their_own_orders():
    """性能試験のお題：全ツッパはリーチしている相手にも押し1・引き0、ベタオリは押し0・引き1。"""
    cfg = AiConfig()
    players = torch.zeros(2, 4, inp.DIMS["players"])
    players[1, 2, nets.RIICHI] = 1.0  # 2つ目の場面：対面がリーチ
    x, odds = order_scene(players), torch.zeros(2, 1, nets.ODDS_DIM)
    trials = {t.key: t for t in rw.TRIALS}

    def orders(key):
        made = rw.PushOrders.from_config(cfg, True, trials.get(key))
        u = torch.from_numpy(np.stack(made.draws(np.random.default_rng(0))[:2]))
        return made, made(x, u, odds)

    _, (g, pull) = orders("zentsuppa")
    assert g.tolist() == [1.0, 1.0] and pull[1].tolist() == [0.0, 0.0, 0.0]
    _, (g, pull) = orders("betaori")
    assert g.tolist() == [1.0, 0.0] and pull[1].tolist() == [0.0, 1.0, 0.0]
    assert len({t.key for t in rw.TRIALS}) == len(rw.TRIALS)


def test_walked_orders_start_at_full_push_and_no_pull():
    """足し引きで作る押しと引き：局の始まりは押し1・引き0。1巡ごとに量が積み上がり、相手のリーチと副露の数だけ、
    局の始まりに引いておいた量を使う。結果は0〜1に収める。"""
    po = rw.PushOrders
    orders = po(push_rule=po.WALK)
    rng = np.random.default_rng(0)
    d = orders.draws(rng)[0]
    players = torch.zeros(1, 4, inp.DIMS["players"])
    push, pull = orders(order_scene(players), torch.from_numpy(d)[None], None)
    assert push.item() == 1.0 and pull.tolist() == [[0.0, 0.0, 0.0]]
    for _ in range(10):
        d = orders.walk(d, rng)
    turn = d[po.AT_TURN : po.AT_DROP]
    players[0, 2, nets.RIICHI] = 1.0  # 対面がリーチ
    melds = torch.stack([meld(1), meld(1), meld(3, ankan=True)])[None]  # 下家が2副露、上家は暗槓だけ
    push, pull = orders(order_scene(players, melds), torch.from_numpy(d)[None], None)
    drop, riichi, mel = d[po.AT_DROP], d[po.AT_RIICHI : po.AT_MELD], d[po.AT_MELD :].reshape(3, 4)
    clip = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
    assert push.item() == pytest.approx(clip(1 - turn[0] - drop), abs=1e-6)
    want = [clip(turn[1] + mel[0, 0] + mel[0, 1]), clip(turn[2] + riichi[1]), clip(turn[3])]
    assert pull[0].tolist() == pytest.approx(want, abs=1e-6)
    # 乱数の並びが短い（足し引きの量を持たない）場面は、局の始まりと同じ
    push, pull = orders(order_scene(torch.zeros(1, 4, inp.DIMS["players"])), torch.zeros(1, 1), None)
    assert push.item() == 1.0 and pull.abs().sum().item() == 0.0


def test_walked_amounts_reverse_at_the_chosen_share():
    """足し引きの量はラプラス分布で、中心は今の決まりの値の `scale` 倍、逆向きになる割合は `reverse`。"""
    po = rw.PushOrders
    orders = po(push_rule=po.WALK)
    rng = np.random.default_rng(1)
    draws = np.stack([d for _ in range(20000) for d in orders.draws(rng)])
    drop = draws[:, po.AT_DROP : po.AT_RIICHI].ravel()
    riichi = draws[:, po.AT_RIICHI : po.AT_MELD].ravel()
    assert np.median(drop) == pytest.approx(0.7 * 0.5, abs=0.01)
    assert np.median(riichi) == pytest.approx(0.7 * 1.0, abs=0.01)
    assert np.median(draws[:, po.AT_MELD :]) == pytest.approx(0.7 * 0.25, abs=0.005)
    assert (drop < 0).mean() == pytest.approx(0.087, abs=0.005)
    assert (riichi < 0).mean() == pytest.approx(0.087, abs=0.005)
    cfg = AiConfig()
    assert (cfg.learn_order_scale, cfg.learn_order_turn, cfg.learn_order_reverse) == (po.SCALE, po.TURN, po.REVERSE)
    for bad in ({"scale": 0.0}, {"turn": -0.1}, {"reverse": 0.5}):
        with pytest.raises(ValueError):
            po(**bad)


def test_tiles_with_no_possible_wait_are_never_hit():
    """当たりうる形が1つも残っていない牌（現物など。本体のコンボ数が全部0）は、相手の読みのモデルの出力に関係なく、
    当たる確率を0にする。形が残っている牌は、モデルの出力のまま。"""
    kinds = torch.zeros(1, 34, inp.DIMS["kinds"])
    kinds[0, 3, nets.KIND_DANGER : nets.KIND_DANGER + 15] = 1.0  # 3の牌：相手3人とも、どの待ちの形も残っている
    kinds[0, 7, nets.KIND_DANGER + 5] = 1.0  # 7の牌：対面にだけ、両面の形が残っている（下家・上家には現物）
    cand = torch.zeros(1, 3, inp.DIMS["cand"])
    cand[0, 0, nets.CAND_DISCARD + 3] = cand[0, 1, nets.CAND_DISCARD + 7] = cand[0, 2, nets.CAND_DISCARD + 9] = 1.0
    x = {"kinds": kinds, "cand": cand}
    out = {"wait": torch.zeros(1, 3, 34)}  # モデルは、どの牌も 0.5 と読んだ
    hit = nets.cand_wait_read(x, nets.wait_prob(x, out))[0]
    assert hit.tolist() == [[0.5, 0.5, 0.5], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]]


def test_one_kyoku_task_is_kept_and_the_next_start_is_left():
    """1局勝負：お題は局の始まりの表から作って持ち続け、リーチ棒が出ても、作り直すのは席ごとに task_redraw の確率だけ。
    局が終わったら、次の局の始まり（点数・親・場風・本場・供託）を残す。"""
    seats = lambda _k: (pl.LATEST,) * 4  # noqa: E731
    start = {"oya": 1, "round_wind": 0, "scores": [30000, 22000, 25000, 23000], "honba": 1, "kyotaku": 0}
    t = pl._Table(pl.TableSpec(0, "4p-half", 0, seats, start, one_kyoku=True), "tenhou", None, 0)
    model = AnalysisModel(16, 1)
    t.start_kyoku(model, "cpu")
    t.groups_for(0, model, "cpu")
    first = t.task_for(0)
    assert t.task_for(0) is first and t.env.honba == 1 and list(t.env.scores()) == start["scores"]
    t.rng = SimpleNamespace(random=lambda: 0.5)  # 作り直さない
    t.table_key = ("前の表",)
    t.groups_for(0, model, "cpu")
    assert t.task_for(0) is first
    t.rng = SimpleNamespace(random=lambda: 0.05)  # 作り直す
    t.table_key = ("前の表",)
    t.groups_for(0, model, "cpu")
    assert t.task_for(0) is not first
    while t.key() == t._key and not t.env.done():
        t.obs = t.env.step({p: o.legal_actions()[0] for p, o in t.obs.items() if o.legal_actions()})
    r = pl._close(t, "tenhou")
    assert r.next_start is not None and sum(r.next_start["scores"]) + 1000 * r.next_start["kyotaku"] == 100000
    assert (r.next_start["oya"], r.next_start["round_wind"], r.next_start["honba"]) == (
        t.env.oya,
        t.env.round_wind,
        t.env.honba,
    )


def test_task_view_is_the_change_of_the_final_result():
    """局情報：終わり方ごとの、そのあとの最終成績 − 点数が動かなかったときの最終成績（1着とラスの差で割る）。"""
    final = np.full(nets.N_EVENTS, 60.0)
    final[nets.E_WIN], final[nets.E_DEAL] = 66.0, 20.0
    v = ag.Task(60.0, final, 0, 270.0).view()
    assert v.shape == (nets.VIEW_DIM,)
    assert (v[nets.E_WIN], v[nets.E_DEAL], v[nets.E_TSUMO]) == pytest.approx((6 / 270, -40 / 270, 0.0))


def test_table_task_comes_from_the_table():
    """実際の点数状況の表から作る局情報：最終成績は表の成績の見込み。点数が動かなかったときは、全員ノーテンの流局の行。"""
    table = outcome_table(AnalysisModel(16, 1), [30000, 25000, 25000, 20000], 0, 0, 0, 0, "half", "tenhou")
    t = ag.table_task(table, 3, 0, "tenhou", 270.0, 7)
    cond = table["conditions"]
    rows = np.frombuffer(cond["table"], "<i4").reshape(cond["rows"], len(cond["columns"]))
    col = {name: i for i, name in enumerate(cond["columns"])}
    still = next(i for i in range(len(rows)) if rows[i, col["kind"]] == 2 and rows[i, col["tenpai"]] == 0)
    assert t.base == pytest.approx(table["payoff"][still, 3]) and np.isfinite(t.final).all()


def test_the_same_kyoku_start_is_played_again_with_others_redealt():
    """同じ局の始まりにもどして、学ぶ側の席の配牌と点数状況はそのまま、ほかの3席の手牌と山を配り直す。"""
    seats = lambda _k: (pl.LATEST,) * 4  # noqa: E731
    for learner in (0, 2):  # 親の席と、子の席
        t = pl._Table(pl.TableSpec(0, "4p-east", learner, seats, repeats=3), "tenhou", None, 0)
        t.start_kyoku(AnalysisModel(16, 1), "cpu")
        hand, others, key = sorted(t.env.hands[learner]), [sorted(h) for h in t.env.hands], t.key()
        t.obs = t.env.step({p: o.legal_actions()[0] for p, o in t.obs.items() if o.legal_actions()})
        t.again()
        assert t.left == 1 and t.key() == key and sorted(t.env.hands[learner]) == hand
        assert [sorted(h) for h in t.env.hands] != others and t.env.drawn_tile in t.env.hands[t.env.oya]
        assert all(o.legal_actions() for o in t.obs.values())


def test_pick_follows_the_weights():
    assert [ag._pick(np.array([1.0, 0.0, 3.0]), u) for u in (0.0, 0.2, 0.3, 0.99)] == [0, 0, 2, 2]


def test_tier_classes_follow_the_class_lines():
    t = ag.tier_classes("tenhou")
    assert t.shape == (2, 2, nets.TIERS)
    assert t.min() == 0 and t.max() == nets.CLASSES - 1
    for part in t.reshape(-1, nets.TIERS):  # 段が上がれば、区分は下がらない
        assert (np.diff(part) >= 0).all()


def test_eval_numbers_come_from_the_eval_record(tmp_path):
    """評価の記録（対局ごとの着順・成績と、このAIの席の局ごとの結果）から、平均着順と、局の数で割った率を出す。"""
    ron = {"type": "hora", "actor": 1, "target": 0, "deltas": [-8000, 8000, 0, 0]}  # 席0（このAI）が子の満貫を放銃
    tsumo = {"type": "hora", "actor": 0, "target": 0, "deltas": [6000, -2000, -2000, -2000]}  # 席0の親の2000点オール
    draw = {"type": "ryukyoku", "reason": "exhaustive_draw"}
    a = pl.Result(0, "4p-half", 0, [10.0, 0, 0, 0], [1, 2, 3, 4], [])
    a.kyoku_log = [pl.KyokuEnd(0, 0, 0, True, False, False, [tsumo]), pl.KyokuEnd(0, 2, 0, False, True, True, [draw])]
    b = pl.Result(1, "4p-half", 0, [-20.0, 0, 0, 0], [4, 1, 2, 3], [])
    b.kyoku_log = [pl.KyokuEnd(0, 3, 0, False, False, False, [ron]), pl.KyokuEnd(0, 0, 0, False, False, False, [])]
    with np.load(nb.record_eval(str(tmp_path), 10, [a, b])) as rec:
        s = nb.eval_numbers(rec)
    assert s["games"] == 2 and s["rank_mean"] == 2.5 and s["ranks"] == [0.5, 0, 0, 0.5] and s["payoff"] == -5.0
    assert s["win"] == s["deal_in"] == 0.25 and s["riichi"] == s["call_rate"] == 0.25 and s["draw_tenpai"] == 1.0
    assert s["win_points"] == 6000 and s["deal_in_points"] == 8000
    assert s["win_classes"] == [0, 0.25, 0, 0, 0] and s["deal_in_classes"] == [0, 0, 0.25, 0, 0]
    assert nb.eval_series(str(tmp_path)) == [{k: ({"update": 10} | s)[k] for k in nb.REPORT_KEYS}]


def test_one_update_plays_learns_and_resumes(tmp_path):
    """このAI1人と全ツッパの機械3人の対局を1卓打ち、打牌選択と、相手の読みのモデルの局の結末の見込みの出力を1回学ばせて
    （相手の読みのモデルのほかの重みと押し引きの網は動かさない）、保存から続けられる。"""
    evals = tmp_path / "solo"
    SoloTrainer(SoloConfig(), torch.device("cpu")).save(str(evals))  # 学んでいない評価モデル
    cfg = AiConfig(device="cpu", learn_games=1, n_envs=1, learn_minibatch=256, learn_chunk=64)
    cfg.learn_repeats = 2
    run = str(tmp_path / "run")
    analysis = tmp_path / "analysis.pt"
    save_analysis(str(analysis), AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers), cfg, 0)
    tr = ln.Trainer(run, cfg, False, str(evals / "solo.pt"), str(analysis))
    before = {k: v.clone() for k, v in tr.brain.state_dict().items()}
    row = tr.update()
    assert row["games"] == 1 and row["steps"] > 0 and sum(row["push_share"]["all"]) == pytest.approx(1.0, abs=1e-3)
    assert all(np.isfinite(row[k]) for k in ("loss_every", "loss_ends"))
    assert len(row["by_rank"]) == 4
    assert sum(r["kyokus"] for r in row["by_rank"]) > 0
    with np.load(tmp_path / "run" / nb.STEPS / "000001.npz") as rec:
        assert len(rec["push"]) == row["steps"] == len(rec["prob"]) and len(rec["k_seat"]) > 0
        assert ((rec["prob"] > 0) & (rec["prob"] <= 1)).all()
        counts, seats = nb.kyoku_counts(rec), rec["k_seat"].tolist()
    # 学ぶ席は卓に1つなので、局の数は、学ぶ席の局の数
    assert counts["kyokus"] == len(seats) == cfg.learn_repeats and set(seats) == {0}
    assert "win" not in row
    after = tr.brain.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert any(k.startswith("discard.") for k in changed)
    assert any(k.startswith(("opp.end.", "opp.draw.")) for k in changed)
    # 相手の読みのモデルのほかの重みと、押し引きの網は固定
    assert all(k.startswith(("discard.", "opp.end.", "opp.draw.")) for k in changed)
    again = ln.Trainer(run, cfg, True)
    assert again.updates == 1 and again.chains == tr.chains
    for k, v in tr.brain.state_dict().items():
        assert torch.equal(v, again.brain.state_dict()[k])


def test_generations_are_kept_seated_and_reloaded(tmp_path):
    """世代を残すと、目安の相手（評価の相手）がいちばん新しい世代になり、学習の卓の相手の席に、目安の相手と古い相手
    （全ツッパの機械か、古い世代）が座る。世代の席を含む卓で1回更新でき、続きから始めると世代を読み直す。"""
    evals = tmp_path / "solo"
    SoloTrainer(SoloConfig(), torch.device("cpu")).save(str(evals))
    cfg = AiConfig(device="cpu", learn_games=2, n_envs=2, learn_minibatch=256, learn_chunk=64, learn_repeats=1)
    run = str(tmp_path / "run")
    analysis = tmp_path / "analysis.pt"
    save_analysis(str(analysis), AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers), cfg, 0)
    tr = ln.Trainer(run, cfg, False, str(evals / "solo.pt"), str(analysis))
    rng = np.random.default_rng(0)
    assert tr.bench() == pl.MACHINE and tr.opponents(rng) == [(pl.MACHINE,) * 3] * 2
    ev = {"rank_mean": 2.2, "rank_p": 0.001}
    assert tr.promote(ev) == 0 and tr.bench() == 0
    assert tr.promote(ev) == 1 and tr.bench() == 1
    seats = {k for others in ln.Trainer.opponents(tr, rng) for k in others}
    assert 1 in seats and seats <= {1, 0, pl.MACHINE}
    many = [k for _ in range(50) for others in tr.opponents(rng) for k in others]
    assert {0, pl.MACHINE} <= set(many)  # 古い相手は、更新ごとに引き直す
    tr.opponents = lambda _rng: [(1, 0, pl.MACHINE)] * cfg.learn_games  # 世代の席を必ず含める
    row = tr.update()
    assert row["games"] == 2 and row["steps"] > 0
    (tmp_path / "run" / "learn_log.jsonl").write_text(json.dumps(row) + "\n")  # コマンドが書く行と設定
    (tmp_path / "run" / "learn_config.json").write_text(json.dumps(asdict(cfg)))
    log = nb.gens_log(run)
    assert [(r["gen"], r["against"]) for r in log] == [(0, nb.MACHINE_GEN), (1, 0)]
    again = ln.Trainer(run, cfg, True)
    assert sorted(again.gens) == [0, 1] and again.bench() == 1
    for k, v in tr.gens[0].state_dict().items():
        assert torch.equal(v, again.gens[0].state_dict()[k])
    assert not any(p.requires_grad for p in again.gens[1].parameters())
    a = pl.Result(0, "4p-half", 0, [10.0, 0, 0, 0], [1, 2, 3, 4], [])
    with np.load(nb.record_eval(run, 10, [a], 1)) as rec:
        assert nb.eval_numbers(rec)["against"] == 1
    got = nb.report_data(run)
    assert got["evals"][0]["against"] == 1 and [g["gen"] for g in got["gens"]] == [0, 1]
    assert ("評価の相手", "世代1", "残した世代 2個") in got["state"]


def _small_run(tmp_path, **kw):
    """学んでいない評価モデルと局の分析モデルで、小さな学習のフォルダを作る（学習の処理と、その設定を返す）。"""
    evals = tmp_path / "solo"
    SoloTrainer(SoloConfig(), torch.device("cpu")).save(str(evals))
    cfg = AiConfig(device="cpu", learn_games=2, n_envs=2, learn_minibatch=256, learn_chunk=64, learn_repeats=1, **kw)
    analysis = tmp_path / "analysis.pt"
    save_analysis(str(analysis), AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers), cfg, 0)
    return ln.Trainer(str(tmp_path / "run"), cfg, False, str(evals / "solo.pt"), str(analysis)), cfg


def test_eval_keeps_the_scene_rows_to_measure_following_without_sampling(tmp_path):
    """評価の対局（いちばん選びやすい候補を選ぶ）でも、このAIの席の判断の場面の材料を記録し、押し引き指示別の選択牌の
    危険度を、評価の記録から出す。"""
    tr, _ = _small_run(tmp_path)
    results, rows = tr.evaluate(1)
    assert len(results) == 1 and rows.segs > 0 and len(rows.rows["push"]) > 0
    path = nb.record_eval(tr.run, 10, results, nb.MACHINE_GEN, rows)
    with np.load(path) as rec:
        assert len(rec["push"]) == len(rows.rows["push"])
        f, ev = nb.follow(rec), nb.eval_numbers(rec)
    assert ev["fold_pairs"] == f["fold_pairs"] and ev["push_pairs"] == f["push_pairs"]
    assert ev["fold_pairs"] + ev["push_pairs"] > 0
    assert ev["push"] is None or 0.0 <= ev["push"]
    assert nb.eval_series(tr.run)[0]["push_pairs"] == f["push_pairs"]


def test_trials_play_the_eval_deals_and_count_real_results(tmp_path):
    """性能試験：評価の対局と同じ配牌と山で、試験ごとに打って RUN/trials/試験/ に記録し、評価の行に、評価の対局と
    試験の実際の結果（和了率・放銃率など）を足す。まだ打っていなければ打ち、そのあとは前の試験から
    `learn_trial_every` 回の評価ごとに打つ。"""
    tr, cfg = _small_run(tmp_path, learn_eval_games=1, learn_eval_every=10, learn_trial_every=2)
    trial = rw.TRIALS[0]
    tr.updates = 60
    assert ln.trials_due(tr) and nb.last_trial(tr.run) is None  # まだ打っていない
    ln.record_evaluation(tr, (trial,))
    assert nb.last_trial(tr.run) == 60
    assert os.path.exists(os.path.join(tr.run, nb.TRIALS, trial.key, "000060.npz"))
    row = json.loads(open(os.path.join(tr.run, "learn_eval.jsonl")).readlines()[-1])
    assert set(row["trials"]) == {"base", trial.key}
    got = row["trials"][trial.key]
    assert got["kyokus"] > 0 and set(got) == {"kyokus", "win", "deal_in", "win_points"}
    assert nb.eval_series(tr.run)[0]["update"] == 60  # 試験の記録は、評価の記録に混ざらない
    tr.updates = 70
    assert not ln.trials_due(tr)  # 前の試験から評価1回
    tr.updates = 80
    assert ln.trials_due(tr)  # 前の試験から評価2回
    tr.cfg.learn_trial_every = 0
    assert not ln.trials_due(tr)


def test_opponents_eval_against_and_win_action_are_separate_settings(tmp_path):
    """学習の卓の相手、評価の相手、勝ったときの扱いは、別々の設定で決まる。"""
    tr, cfg = _small_run(tmp_path, learn_opponents="machines", learn_on_win="stop")
    tr.gens[0] = tr._frozen(tr.brain.state_dict())
    assert tr.opponents(np.random.default_rng(0)) == [(pl.MACHINE,) * 3] * cfg.learn_games  # 学習は機械だけ
    assert tr.bench() == 0 and not tr.growing()  # 評価はいちばん新しい世代、勝てば止める
    tr.cfg.learn_eval_against, tr.cfg.learn_opponents = "machines", "gens"
    assert tr.bench() == pl.MACHINE
    assert 0 in {k for others in tr.opponents(np.random.default_rng(0)) for k in others}
    for name in ln.CHOICES:
        with pytest.raises(SystemExit):
            _small_run(tmp_path / name, **{name: "nobody"})


def test_conditions_reach_the_tables_and_the_explore_rule(tmp_path):
    """対局の長さ、お題を作り直す確率、わざと選ぶ決まりは、設定から卓と選び方に渡る。"""
    tr, _ = _small_run(
        tmp_path, learn_game_mode="4p-east", learn_task_redraw=0.3, learn_call_chances=2.0, learn_no_call_share=0.25
    )
    spec = tr.specs()[0]
    assert spec.game_mode == "4p-east" and spec.task_redraw == 0.3
    assert tr.explore == ag.Explore(tr.cfg.learn_explore_action, 2.0, 0.25)


def test_resume_keeps_the_saved_setting_and_changes_only_what_is_passed(tmp_path):
    """続きから始めると、前の回の設定（learn_config.json）を土台に、引数で渡した項目だけを変える。"""
    tr, cfg = _small_run(tmp_path, learn_opponents="machines", learn_newest_share=0.7)
    tr.save()
    run = tmp_path / "run"
    (run / "learn_config.json").write_text(json.dumps(asdict(cfg)))
    ln.main(["--run", str(run), "--updates", "0", "--resume", "--learn-order-turn", "0.03"])
    got = json.loads((run / "learn_config.json").read_text())
    assert got["learn_opponents"] == "machines" and got["learn_newest_share"] == 0.7
    assert got["learn_order_turn"] == 0.03 and got["device"] == "cpu" and got["learn_games"] == 2


def test_eval_tables_seat_the_opponent_on_the_other_three_seats():
    specs = pl.eval_tables(0, 4, "4p-half", 3)
    assert [s.seats(0) for s in specs] == [
        (pl.LATEST, 3, 3, 3),
        (3, pl.LATEST, 3, 3),
        (3, 3, pl.LATEST, 3),
        (3, 3, 3, pl.LATEST),
    ]
    assert pl.seated(1, (pl.MACHINE, 0, 2))(5) == (pl.MACHINE, pl.LATEST, 0, 2)


def test_rank_stats_tell_better_than_average_from_average():
    good = nb.rank_stats([1, 2, 2, 1, 3, 2, 1, 2] * 32)
    even = nb.rank_stats([1, 2, 3, 4] * 64)
    assert good["rank_mean"] == 1.75 and good["rank_p"] < 0.001
    assert even["rank_mean"] == 2.5 and even["rank_p"] == pytest.approx(0.5)


def test_report_data_keeps_the_numbers_the_screen_draws(tmp_path):
    row = {"update": 10, "rank_mean": 3.1, "ranks": [0.1, 0.2, 0.2, 0.5], "win": 0.1, "deal_in": 0.2, "games": 512}
    row.update(win_points=4000.0, deal_in_points=5000.0, riichi=0.05, call_rate=0.6, rank_p=0.9)
    (tmp_path / "learn_eval.jsonl").write_text(json.dumps(row) + "\n")
    got = nb.report_data(str(tmp_path))
    want = {k: ({"against": nb.MACHINE_GEN} | row).get(k) for k in nb.REPORT_KEYS}  # 古い評価の相手は全ツッパの機械
    assert got["evals"] == [want] and got["state"] == [] and got["learn"] == [] and got["gens"] == []
    assert nb.report_data(str(tmp_path / "none"))["evals"] == []


def fold_step(push, danger, riichi=(0, 0, 0), pull=None) -> pl.Step:
    """牌を切る候補2つ（3の牌と7の牌）から、1つ目を選んだ場面。`danger` は候補ごと・相手ごとの危険度。`pull` は
    相手ごとの引く度合い（渡さなければ、全部の相手に 1 − `push`）。"""
    st = step(push=push, pull=None if pull is None else np.array(pull, np.float32))
    cand = np.zeros((2, nets.CAND_DISCARD + 34), np.float32)
    cand[0, nets.CAND_DISCARD + 3] = cand[1, nets.CAND_DISCARD + 7] = 1.0
    st.scene.cand = cand
    st.scene.players = np.zeros((4, 16), np.float32)
    st.scene.players[1:, nets.RIICHI] = riichi
    st.choice.danger = np.array(danger, np.float16)
    return st


def test_follow_splits_the_chosen_danger_by_the_order(tmp_path):
    """記録した場面から、牌を切る候補を選んだ場面の相手ごとに、選んだ牌の危険度を、その相手への指示（引く度合い）で
    引き指示と押し指示に分けて数える。"""
    st = fold_step(1.0, [[0.30, 0.1, 0.0], [0.01, 0.0, 0.0]], riichi=(1, 0, 0), pull=(1.0, 0.0, 0.0))
    nb.record_steps(str(tmp_path), 1, [pl.Segment([st], 0.0, 0, 0)])
    with np.load(tmp_path / nb.STEPS / "000001.npz") as rec:
        out = nb.follow(rec)
        assert rec["cand_min"][0].tolist() == pytest.approx([0.01, 0.0, 0.0], abs=1e-3)
        assert rec["pull"][0].tolist() == [1.0, 0.0, 0.0]
    # 下家は引き指示、対面は押し指示。上家は候補の危険度に差がない（どちらも0）ので、比べる組に入らない
    assert (out["fold_pairs"], out["push_pairs"]) == (1, 1)
    assert (out["fold_above"], out["fold_spread"]) == pytest.approx((0.29, 0.145), abs=1e-3)
    assert (out["push_above"], out["push_spread"]) == pytest.approx((0.1, 0.05), abs=1e-3)
    # 引く度合いを持たない記録（相手ごとの引く度合いを足す前）は、押しの度合いが全部の相手への押し
    old = dict(np.load(tmp_path / nb.STEPS / "000001.npz"))
    del old["pull"]
    assert (nb.follow(old)["fold_pairs"], nb.follow(old)["push_pairs"]) == (0, 2)


def kyoku(seat, oya, events, reached=(), called=(), tenpai=False, honba_paid=0) -> pl.Segment:
    st = fold_step(1.0, [[0.0] * 3, [0.0] * 3])
    return pl.Segment(
        [st],
        0.0,
        seat,
        0,
        events,
        oya,
        tenpai,
        reached=frozenset(reached),
        called=frozenset(called),
        honba_paid=honba_paid,
    )


def test_kyoku_counts_count_every_seat_from_the_engine_records(tmp_path):
    """4席の局から、席ごとに和了・放銃・リーチ・副露・流局を数える。1局の放銃は、その局のだれかの和了でもある。"""
    # 席2（子）が席0から、14本場（4200点）・供託1本込み。手は満貫8000点（区分2）。払われた12200点のままなら跳満になる
    ron = {"type": "hora", "actor": 2, "target": 0, "deltas": [-12200, 0, 13200, 0]}
    draw = {"type": "ryukyoku", "reason": "exhaustive_draw"}
    segs = [kyoku(s, 1, [ron], reached=(2,), called=(0,), honba_paid=4200) for s in range(4)]
    segs += [kyoku(s, 1, [draw], tenpai=s == 3) for s in range(4)]
    nb.record_steps(str(tmp_path), 1, segs)
    with np.load(tmp_path / nb.STEPS / "000001.npz") as rec:
        c = nb.kyoku_counts(rec)
    assert (c["kyokus"], c["win"], c["deal_in"], c["riichi"], c["called"]) == (8, 1, 1, 1, 1)
    assert (c["draws"], c["exhausted"], c["draw_tenpai"]) == (4, 4, 1)
    assert (c["win_points"], c["deal_in_points"]) == (8000, 8000) and c["win_classes"][2] == c["deal_in_classes"][
        2
    ] == 1
    rates = nb.kyoku_rates([c])
    assert rates["win"] == rates["deal_in"] == 1 / 8 and rates["call_rate"] == 1 / 8 and rates["draw_tenpai"] == 0.25
    assert rates["win_classes"] == [0, 0, 0.125, 0, 0] and rates["deal_in_classes"] == [0, 0, 0.125, 0, 0]
    assert nb.kyoku_rates([c, None])["win"] is None


def test_learn_series_gives_one_row_per_update(tmp_path):
    """更新1回ごとに、候補と比べた危険度（危険度の高いほうを選んだので、無作為の2倍。差のない更新は None）と、局の
    結果の率を出す。局の結果を残していない記録（本場の点数がない）は出さない。"""
    for u in (1, 2):
        danger = 0.1 if u == 1 else 0.0
        st = fold_step(0.2, [[danger] * 3, [0.0] * 3])
        nb.record_steps(str(tmp_path), u, [pl.Segment([st], 0.0, 0, 0)])
    old = dict(np.load(tmp_path / nb.STEPS / "000002.npz"))
    del old["k_honba_paid"]
    np.savez(tmp_path / nb.STEPS / "000003.npz", **old)
    s = nb.learn_series(str(tmp_path))
    assert [r["update"] for r in s] == [1, 2] and s[0]["fold"] == pytest.approx(2.0, abs=1e-2) and s[1]["fold"] is None
    assert s[0]["fold_pairs"] == 3 and s[0]["push"] is None and s[0]["kyokus"] == 1 and s[0]["win"] == 0.0


@pytest.mark.parametrize("explore", [ag.Explore(), ag.Explore(0.1, 2.0, 0.25)])
def test_call_start_makes_no_call_kyoku_share(explore):
    """鳴ける場面の重み：わざと選ぶ打牌だけで見ると、1局（鳴ける場面が call_chances 回）で1回も鳴かないのが
    no_call_share。"""
    kinds = [
        np.array([inp.PASS, inp.CHI, inp.CHI, inp.PON]),
        np.array([inp.PASS, inp.RON, inp.PON, inp.PON, inp.PON]),
        np.array([inp.DISCARD, inp.DISCARD]),
    ]
    out = ag.call_start([SimpleNamespace(cand_kinds=k) for k in kinds], 6, explore)
    stay = explore.no_call_share ** (1 / explore.call_chances)
    p = np.exp(out[0, :4]) / np.exp(out[0, :4]).sum()
    assert p[0] == pytest.approx(stay, abs=1e-5)
    assert p[0] ** explore.call_chances == pytest.approx(explore.no_call_share, abs=1e-4)
    q = np.exp(out[1, :5]) / np.exp(out[1, :5]).sum()
    assert q[1] == pytest.approx(1 / 5, abs=1e-5)  # ロンの取り分は、同じ確率のときのまま
    assert q[0] / (q[0] + q[2:].sum()) == pytest.approx(stay, abs=1e-5)
    assert not out[2].any() and not out[:, 5].any()
