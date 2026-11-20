"""一人麻雀の場（solo.py）：ルール、区分、出発点の配り方、最後まで打てること、狙いを満たす和了と失敗の扱い。"""

import random

import pytest

pytest.importorskip("torch")

from riichienv.ai import solo  # noqa: E402
from riichienv.ai.inputs import (  # noqa: E402
    ANKAN,
    CHI,
    DAIMINKAN,
    DISCARD,
    KAKAN,
    N_CAND_KINDS,
    PASS,
    PON,
    RON,
    TSUMO,
)

TSUMOGIRI = N_CAND_KINDS + 34 + 1  # 候補の入力の「ツモ切りの印」の位置（行動の種類11、切る牌34、赤の印、の次）

# 一萬〜九萬、一筒〜三筒、五索の単騎待ち。赤は使わない（五萬は17、五索は89）
ITTSU = (0, 4, 8, 12, 17, 20, 24, 28, 32, 36, 40, 44, 89)
WEST = 116  # ドラ表示牌を西にする（ドラは北。手牌にドラはない）


def tsumogiri(scene, allowed, ctx):
    """ツモった牌を切る（手を変えない）。リーチはしない。"""
    for i in allowed:
        if scene.cand_kinds[i] == DISCARD and scene.cand[i, TSUMOGIRI] > 0.5:
            return i
    return next(i for i in allowed if scene.cand_kinds[i] == DISCARD)


def take_any_win(scene, allowed, ctx):
    """和了を選べるなら和了る（狙いに届かなくても）。ほかは、ツモ切り。"""
    for i in allowed:
        if scene.cand_kinds[i] == TSUMO:
            return i
    return tsumogiri(scene, allowed, ctx)


def randomly(seed):
    rng = random.Random(seed)
    return lambda scene, allowed, ctx: rng.choice(allowed)


def test_rule_drops_luck_and_abortive_draws():
    r = solo.solo_rule()
    assert not r.ura_dora and not r.ippatsu and not r.nagashi_mangan
    assert not (r.kyuushu_kyuuhai or r.suufon_renda or r.suukan_sanra or r.suucha_riichi)
    assert r.aka_dora  # ほかは天鳳のまま


def test_point_class_lines():
    assert [solo.point_class(x, False) for x in (2700, 3200, 3900, 4000, 6400, 7900, 8000, 12000, 16000)] == [
        0, 0, 1, 1, 1, 2, 2, 3, 4,
    ]  # fmt: skip
    assert [solo.point_class(x, True) for x in (3900, 5800, 6000, 9600, 11700, 12000, 18000, 24000)] == [
        0, 1, 1, 1, 2, 2, 3, 4,
    ]  # fmt: skip


@pytest.mark.parametrize("me", [0, 1, 2, 3])
def test_deal_puts_the_hand_and_dora(me):
    start = solo.Start(me=me, hand=ITTSU, dora=WEST)
    for seed in range(20):
        env, obs = solo.deal(start, seed)
        assert set(ITTSU) <= set(env.hands[me])
        assert env.dora_indicators == [WEST] and env.wall[solo.DORA_INDEX] == WEST
        tiles = [t for h in env.hands for t in h] + list(env.wall)
        assert sorted(tiles) == list(range(136))  # 牌が増えも減りもしない
        assert env.drawn_tile in env.hands[env.current_player]
        assert obs and all(o.legal_actions() for o in obs.values())


def test_start_of_keeps_the_hand_across_walls():
    start = solo.start_of(123, me=2)
    assert len(start.hand) == 13
    firsts = set()
    for seed in range(8):
        env, _ = solo.deal(start, 1000 + seed)
        assert set(start.hand) <= set(env.hands[2]) and env.dora_indicators == [start.dora]
        firsts.add(tuple(env.wall[-4:]))
    assert len(firsts) > 1  # 山は、番号ごとに違う


@pytest.mark.parametrize("aim", range(len(solo.AIMS)))
def test_random_play_runs_to_the_end(aim):
    for seed in range(6):
        t = solo.run(solo.Start(me=seed % 4), seed, aim, randomly(seed))
        assert solo.value_low(aim) <= t.value <= 1.0
        assert t.decisions and all(d.chosen in d.allowed for d in t.decisions)
        assert all(d.scene.cand_kinds[i] in (*solo.CHOICES, TSUMO) for d in t.decisions for i in d.allowed)
        assert t.won + t.short + t.miss <= 1
        if t.won:
            assert t.klass >= solo.AIM_CLASS[aim] and t.value == solo.win_value(aim, t.draws_left)
        else:
            assert t.klass == -1 and t.value == (-1.0 if t.short else 0.5 if t.miss else 0.0)
        assert aim or not (t.short or t.miss)  # 速度の狙いには、届かない和了も、空振りの値もない


def test_tenpai_hand_wins_by_tsumo_for_speed():
    start = solo.Start(me=1, hand=ITTSU, dora=WEST)
    trials = [solo.run(start, seed, 0, tsumogiri) for seed in range(150)]
    wins = [t for t in trials if t.won]
    assert 0.15 < len(wins) / len(trials) < 0.6  # 五索は3枚残り、ツモは18回
    assert not any(t.short for t in trials)  # 速度の狙いでは、届かない和了はない
    for t in wins:
        assert t.klass in (1, 2)  # 門前ツモ・一気通貫の3翻30符（子のツモは合計4000）は区分1。赤五索なら4翻の7900で区分2
        assert t.value == (t.draws_left + 1) / solo.OWN_DRAWS and 0 <= t.draws_left < solo.OWN_DRAWS
    assert max(t.value for t in wins) > 0.5 > min(t.value for t in wins)  # 早い和了ほど高い


def test_a_win_below_the_aim_is_a_choice_and_breaks_the_constraint():
    start = solo.Start(me=1, hand=ITTSU, dora=WEST)
    speed = [solo.run(start, seed, 0, tsumogiri) for seed in range(150)]
    # リーチ・ツモ・一気通貫・赤でも、跳満には届かない。和了牌をツモっても終わらず、和了らずに切れば、流局まで続く
    passed = [solo.run(start, seed, 3, tsumogiri) for seed in range(150)]
    assert not any(t.won or t.short or t.miss for t in passed)  # 届く形ではないので、空振りにもならない
    assert all(t.value == 0.0 for t in passed)
    assert all(t.n_decisions >= 17 for t in passed)  # 途中で終わっていない
    # 届かない和了を選ぶと、制約を破って終わる（速度の狙いで和了れた山と、同じ山で起きる）
    taken = [solo.run(start, seed, 3, take_any_win) for seed in range(150)]
    assert [t.short for t in taken] == [t.won for t in speed] and any(t.short for t in taken)
    assert all(t.value == (-1.0 if t.short else 0.0) and not t.won for t in taken)


def test_high_wait_keeps_going_and_low_tsumo_is_not_a_win():
    start = solo.Start(me=1, hand=ITTSU, dora=WEST)
    high = [solo.run(start, seed, 2, tsumogiri) for seed in range(300)]
    speed = [solo.run(start, seed, 0, tsumogiri) for seed in range(300)]
    # ツモ切りだけ（リーチしない）なので、7700に届くのは赤五索のツモ（門前ツモ・一気通貫・赤の4翻30符は7900）だけ。
    # 安目を引いても和了にせず、赤五索が見えなくなるまでは続ける
    assert all(t.klass == 2 and t.value == solo.win_value(2, t.draws_left) > 0.5 for t in high if t.won)
    assert sum(t.won for t in high) < sum(t.won for t in speed)
    assert not any(t.short for t in high)
    # 和了れなかった回：赤五索がまだ見えていなければ、届く形のテンパイで流局（空振り）。見えていれば、届かない形
    lost = [t for t in high if not t.won]
    assert {t.value for t in lost} == {0.0, 0.5} and all(t.miss == (t.value == 0.5) for t in lost)


def keep_and_riichi(scene, allowed, ctx):
    """ツモった牌を切ってリーチする（手を変えない）。リーチ後は、ツモ切り（和了を選べても、見送る）。"""
    for i in allowed:
        if scene.cand_kinds[i] == solo.RIICHI and scene.cand[i, TSUMOGIRI] > 0.5:
            return i
    return tsumogiri(scene, allowed, ctx)


def test_riichi_with_a_high_wait_can_pass_the_low_tile():
    # 123m 456m 789p 2345s の、二索・五索待ち。リーチ・ツモだけでは3900に届かず、赤五索のツモ（3翻）だけが届く
    hand = (0, 4, 8, 12, 17, 20, 60, 64, 68, 76, 80, 84, 89)
    start = solo.Start(me=1, hand=hand, dora=WEST)
    passed = [solo.run(start, seed, 1, keep_and_riichi) for seed in range(120)]
    assert all(t.riichi for t in passed)
    assert any(t.won and t.klass == 1 for t in passed)  # 赤五索をツモった回
    names = [{solo.FORM_NAMES[i] for i in t.forms} for t in passed]
    assert all(bool(n) == t.won for n, t in zip(names, passed))  # 和了の形の印は、和了った回にだけ付く
    assert all({"門前清自摸和", "立直", "ドラ1枚以上"} <= n for n in names if n)
    # 最終形の印は、手牌14枚ぶん（牌1枚につき1つ）と、和了牌の1つ。和了牌は、赤五索（五索＝種類22）
    assert all(len(t.shape) == (15 if t.won else 0) for t in passed)
    assert all(t.shape[-1] == solo.KINDS * 4 + 22 for t in passed if t.won)
    assert any(t.n_decisions > 1 and not t.short for t in passed)  # 安目を見送って、続けた回
    assert any(t.miss for t in passed)  # 赤五索が見えないまま流局した回は、空振り
    # 高目のあるリーチは、赤五索があとで見えてしまっても、条件のあるリーチのまま。見送っていれば、制約は破らない
    # （リーチの時点で赤五索がもう見えていた回だけは、条件のないリーチになる）
    assert all(not t.short for t in passed if not t.blind_riichi)
    assert any(t.n_decisions > 1 for t in passed if not t.blind_riichi)
    assert sum(t.blind_riichi for t in passed) < 12

    def take(scene, allowed, ctx):
        wins = [i for i in allowed if scene.cand_kinds[i] == TSUMO]
        return wins[0] if wins else keep_and_riichi(scene, allowed, ctx)

    taken = [solo.run(start, seed, 1, take) for seed in range(120)]
    assert any(t.short for t in taken)  # 安目で和了を選ぶと、制約を破る


def test_a_riichi_out_of_reach_breaks_the_constraint_when_it_is_declared():
    start = solo.Start(me=1, hand=ITTSU, dora=WEST)

    def riichi_then_pass(scene, allowed, ctx):
        for i in allowed:
            if scene.cand_kinds[i] == solo.RIICHI:
                return i
        return tsumogiri(scene, allowed, ctx)

    trials = [solo.run(start, seed, 3, riichi_then_pass) for seed in range(60)]
    # リーチで切る牌によっては、ドラの単騎待ちになって跳満に届く回もある。そうでない回は、条件のないリーチで、
    # 打った時点で、制約を破って終わる（和了牌をツモるかどうかは、関係がない）
    assert all(t.riichi and t.tenpai and t.n_decisions == 1 and not t.short for t in trials)
    blind = [t for t in trials if t.blind_riichi]
    assert len(blind) > 5 and all(t.value == -1.0 and not (t.won or t.miss) for t in blind)
    rest = [t for t in trials if not t.blind_riichi]
    assert all(t.value == (solo.win_value(3, t.draws_left) if t.won else 0.5 if t.miss else 0.0) for t in rest)
    # 速度の狙いには、条件がない：同じリーチでも、終わりにならず、和了れる
    speed = [solo.run(start, seed, 0, riichi_then_pass) for seed in range(60)]
    assert any(t.won for t in speed) and all(t.value >= 0.0 for t in speed)


def test_ankan_can_be_chosen():
    # 東を4枚持った手。最初の自分の番で、暗槓を選べる
    hand = (108, 109, 110, 111, 0, 4, 8, 12, 17, 20, 60, 64, 68)

    def kan_first(scene, allowed, ctx):
        for i in allowed:
            if scene.cand_kinds[i] == ANKAN:
                return i
        return tsumogiri(scene, allowed, ctx)

    for me in (0, 2):
        env, obs = solo.deal(solo.Start(me=me, hand=hand, dora=WEST), 5)
        t = solo.play(env, obs, me, 0, kan_first)
        first = t.decisions[0]
        assert first.scene.cand_kinds[first.chosen] == ANKAN
        assert [sorted(m.tiles) for m in env.melds[me]] == [[108, 109, 110, 111]]
        assert len(env.dora_indicators) == 2  # 暗槓で、カンドラがめくれる
        assert all(not m.opened for m in env.melds[me]) and len(t.decisions) > 1


def test_a_scene_start_keeps_my_side_and_reshuffles_the_rest():
    me = 2
    env, obs = solo.deal(solo.Start(me=me), 77)
    while me not in obs or not any(a.action_type.__eq__(solo.ActionType.DISCARD) for a in obs[me].legal_actions()):
        obs = env.step({pid: solo._dummy(env, o.legal_actions()) for pid, o in obs.items() if o.legal_actions()})
    start = solo.Start(me=me, scene=env.clone())
    seen = set()
    for seed in range(6):
        e, o = solo.deal(start, seed)
        assert list(e.hands[me]) == list(env.hands[me]) and e.drawn_tile == env.drawn_tile
        assert [list(d) for d in e.discards] == [list(d) for d in env.discards]
        assert list(e.wall[: solo.DEAD_WALL]) == list(env.wall[: solo.DEAD_WALL])
        tiles = [t for h in e.hands for t in h] + list(e.wall) + [t for d in e.discards for t in d]
        assert sorted(tiles) == list(range(136))
        seen.add(tuple(e.wall[-3:]))
        assert list(o.keys()) == [me]
        t = solo.play(e, o, me, 0, randomly(seed))
        assert t.n_decisions > 0 and 0.0 <= t.value <= 1.0
    assert len(seen) > 1
    assert list(start.scene.hands[me]) == list(env.hands[me])  # 元の場面は、変わらない


@pytest.mark.parametrize("skew", solo.SKEWS)
def test_skewed_starts_have_the_shape_and_can_be_dealt(skew):
    rng = random.Random(3)
    for me in range(4):
        start = solo.skewed_start(rng, me=me, skew=skew)
        assert len(set(start.hand)) == 13 and start.dora not in start.hand and start.kind == "skew"
        kinds = [t // 4 for t in start.hand]
        if skew == "suit":
            honors = sum(k >= 27 for k in kinds)
            assert 8 <= max(sum(k // 9 == s for k in kinds if k < 27) for s in range(3)) + honors <= 10
        elif skew == "pairs":
            assert sum(kinds.count(k) >= 2 for k in set(kinds)) >= 5
        elif skew == "dora":
            env, _ = solo.deal(start, 1)
            ind = start.dora // 4
            if ind < 27:
                nxt = ind // 9 * 9 + (ind % 9 + 1) % 9
            elif ind < 31:
                nxt = 27 + (ind - 27 + 1) % 4
            else:
                nxt = 31 + (ind - 31 + 1) % 3
            assert kinds.count(nxt) >= 3
        elif skew == "kyushu":
            assert len({k for k in kinds if k >= 27 or k % 9 in (0, 8)}) >= 7
        else:
            assert any(kinds.count(k) >= 2 for k in (27, 27 + me, 31, 32, 33))
        env, obs = solo.deal(start, 9)
        assert set(start.hand) <= set(env.hands[me]) and env.dora_indicators == [start.dora]
        t = solo.play(env, obs, me, 2, randomly(me))
        assert t.n_decisions > 0


def test_reach_marks_agree_with_the_judgement_of_the_reward():
    start = solo.Start(me=1, hand=ITTSU, dora=WEST)
    seen = {"reach": 0, "none": 0, "blind": 0, "open": 0}
    for seed in range(12):
        for aim in (1, 3):
            need, rng = solo.AIM_CLASS[aim], random.Random(seed)
            env, obs = solo.deal(start, seed)
            steps = solo.play_steps(env, obs, start.me, aim)
            try:
                scene, allowed, _ = next(steps)
                while True:
                    o = env.get_observations([start.me])[start.me]
                    _, info = solo.scene_of(env, o)
                    wall = int(o.wall_remaining)
                    for i, kind in enumerate(info["kinds"]):
                        if int(kind) not in (DISCARD, solo.RIICHI):
                            assert tuple(scene.reach[i]) == (-1, -1)
                            continue
                        riichi = int(kind) == solo.RIICHI
                        cut = info["second"][i] if riichi else info["first"][i].tile
                        tiles13 = list(env.hands[start.me])
                        tiles13.remove(cut)
                        dama, with_riichi = solo.reach(env, start.me, tiles13, wall)  # テンパイの印を見ずに、数え直す
                        assert tuple(scene.reach[i]) == ((with_riichi, with_riichi) if riichi else (dama, with_riichi))
                        seen["reach" if with_riichi >= 0 else "none"] += 1
                        if riichi:  # リーチの候補の印は、条件のないリーチの判定と同じ
                            blind = solo._blind(env, start.me, cut, need, wall)
                            assert (scene.reach[i][1] < need) == blind
                            seen["blind" if blind else "open"] += 1
                    scene, allowed, _ = steps.send(rng.choice([i for i in allowed if scene.cand_kinds[i] == DISCARD]))
            except StopIteration:
                pass
    assert all(seen.values())  # 届く候補も、テンパイでない候補も、条件のないリーチも、条件のあるリーチも、通った
    # 速度の狙いでは、付けない
    solo.run(start, 0, 0, lambda scene, allowed, ctx: allowed[0] if scene.reach is None else 1 / 0)


# ---- 副露付き一人麻雀（4席とも打ち手。ほかの席の捨て牌を鳴ける）


def never_kan(choose):
    """`choose` に、カンを選ばせない（カンは、王牌から引くので、来る牌の並びの確かめから外す）。"""

    def pick(scene, allowed, ctx):
        return choose(scene, [i for i in allowed if scene.cand_kinds[i] not in (ANKAN, KAKAN, DAIMINKAN)], ctx)

    return pick


def calling(seed, share):
    """鳴ける場面では、`share` の割合で鳴く。ほかは、でたらめに選ぶ。"""
    rng = random.Random(seed)

    def pick(scene, allowed, ctx):
        calls = [i for i in allowed if scene.cand_kinds[i] in (CHI, PON)]
        stay = [i for i in allowed if scene.cand_kinds[i] == PASS]
        if stay:
            return rng.choice(calls) if calls and rng.random() < share else stay[0]
        return rng.choice(allowed)

    return never_kan(pick)


def draws_at_a_table(start, wall, choose, hold):
    """卓を1回打って、席ごとに引いた牌の並びと、結果を返す。`hold` なら、来る牌の並びをずらさない（教師のみの卓）。"""
    env, obs = solo.deal(start, wall)
    drawn = [[] for _ in range(4)]
    steps = solo.table_steps(env, obs, (0, 1, 2, 3), 0, calls=True, hold=hold)
    try:
        ask = next(steps)
        while True:
            scene, allowed, ctx = ask
            mine = drawn[ctx["me"]]
            own_turn = all(scene.cand_kinds[i] != PASS for i in allowed)
            if own_turn and env.drawn_tile is not None and env.drawn_tile not in mine:
                mine.append(env.drawn_tile)
            ask = steps.send(choose(*ask))
    except StopIteration as done:
        return drawn, done.value


def test_table_start_fixes_all_four_hands_and_changes_only_the_wall():
    start = solo.table_of(31)
    assert len(start.table) == 4 and len({t for h in start.table for t in h}) == 52
    walls = []
    for wall in (100, 101):
        env, _ = solo.deal(start, wall)
        for seat in range(4):
            hand = [t for t in env.hands[seat] if t != env.drawn_tile or seat != env.current_player]
            assert tuple(sorted(hand)) == start.table[seat]
        assert env.dora_indicators[0] == start.dora
        walls.append(list(env.wall))
    assert walls[0] != walls[1]


def test_table_of_keeps_the_given_hand_for_one_seat():
    skewed = solo.skewed_start(random.Random(5), me=2, skew="pairs")
    start = solo.table_of(77, skewed)
    assert start.table[2] == skewed.hand and start.kind == "skew" and start.dora == skewed.dora


def test_calls_do_not_shift_the_tiles_each_seat_draws_at_a_teacher_table():
    start = solo.table_of(41)
    shifted = 0
    for wall in range(200, 206):
        base, _ = draws_at_a_table(start, wall, calling(wall, 0.0), hold=True)
        called, trials = draws_at_a_table(start, wall, calling(wall, 0.8), hold=True)
        assert sum(t.calls for t in trials) > 0
        for b, c in zip(base, called):
            n = min(len(b), len(c)) - 1  # 回数が1つ動いた席は、最後の1枚だけが違ってよい
            assert c[:n] == b[:n]
        real, _ = draws_at_a_table(start, wall, calling(wall, 0.8), hold=False)
        shifted += any(c[: min(len(b), len(c)) - 1] != b[: min(len(b), len(c)) - 1] for b, c in zip(base, real))
    assert shifted > 0  # 評価モデルが打つ卓では、本物の決まりのまま、鳴きで山がずれる


def test_table_has_calls_but_no_ron_and_others_play_on_after_a_win():
    # 席0は、一気通貫のテンパイ（五索の単騎）。和了牌を引いたら和了り、そのあとも、ほかの3席は打ち続ける
    rng = random.Random(0)
    rest = [t for t in range(136) if t not in ITTSU and t != WEST and t // 4 != 22]
    rng.shuffle(rest)
    table = (ITTSU, *(tuple(sorted(rest[i * 13 : i * 13 + 13])) for i in range(3)))
    start = solo.Start(dora=WEST, table=table, doras="no_red")
    kinds_seen: set[int] = set()
    played_on = 0
    for wall in range(300, 330):
        others = calling(wall, 0.3)

        def choose(scene, allowed, ctx, others=others):
            kinds_seen.update(int(scene.cand_kinds[i]) for i in allowed)
            if ctx["me"] != 0:
                return others(scene, allowed, ctx)
            stay = [i for i in allowed if scene.cand_kinds[i] == PASS]
            return stay[0] if stay else tsumogiri(scene, allowed, ctx)

        trials = solo.run_table(start, wall, 0, choose)
        assert len(trials) == 4 and not any(t.short for t in trials)
        if trials[0].won and trials[0].draws_left >= 8:  # 席0が早く和了った卓で、ほかの席が最後まで打っている
            played_on += max(t.n_decisions for t in trials[1:]) >= 15
    assert RON not in kinds_seen and {CHI, PON, PASS} <= kinds_seen
    assert played_on > 0
