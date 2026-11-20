"""一人麻雀のゴールの逆算（solo_goal.py）：和了れる最終形の数え上げが、総当たりと合うこと、ゴールの中身。"""

import random
from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import combinations

import pytest

from riichienv.ai import solo
from riichienv.ai import solo_goal as sg

BASE = 5_000_000
START = solo.start_of(12, me=0)


def brute(env, me, hand, draws, last):
    """`last` 番目のツモまでの和了を、13枚の組の総当たりで探す：（和了る番、種類の並び）の集まり。"""
    out = set()
    for k in range(1, last + 1):
        seen = set()
        for c in combinations(sorted(hand + draws[: k - 1]), 13):
            key = tuple(sorted(t // 4 for t in c))
            if key not in seen and solo._tsumo_result(env, me, list(c), draws[k - 1], k >= 2).is_win:
                out.add((k, tuple(sorted([*key, draws[k - 1] // 4]))))
            seen.add(key)
    return out


@pytest.mark.parametrize("wall", [0, 1, 14])
def test_goals_match_a_brute_force_search(wall):
    env, hand, draws = sg.own_draws(START, BASE + wall)
    assert len(hand) == 13 and len(draws) in (17, 18) and len(set(hand + draws)) == len(hand) + len(draws)
    found = sg.goals(START, BASE + wall)
    last = 7
    mine = {(g.draw, tuple(sorted(t // 4 for t in g.tiles))) for g in found if g.draw <= last}
    wins = brute(env, START.me, hand, draws, last)
    # 総当たりは、同じ最終形を、あとの番でも数える。ゴールは、最終形ごとに、いちばん早い番だけ
    earliest = {shape: min(k for k, s in wins if s == shape) for _, shape in wins}
    assert mine == {(k, shape) for shape, k in earliest.items()}
    assert (wall == 14) == bool(mine)  # 14番の山だけ、7番目のツモまでに和了れる


def test_a_goal_is_a_hand_that_can_really_be_won():
    env, hand, draws = sg.own_draws(START, BASE)
    found = sg.goals(START, BASE)
    assert found
    for g in found:
        assert len(g.tiles) == 14 and len(set(g.tiles)) == 14
        assert g.tiles[13] == draws[g.draw - 1] and set(g.tiles) <= set(hand + draws[: g.draw])
        res = solo._tsumo_result(env, START.me, list(g.tiles[:13]), g.tiles[13], g.draw >= 2)
        assert res.is_win and g.klass == solo._result_class(env, START.me, res)
        assert g.forms == solo.win_forms(list(res.yaku), list(res.yaku_han))
        dama = solo._tsumo_result(env, START.me, list(g.tiles[:13]), g.tiles[13], False)
        assert g.klass_dama == solo._result_class(env, START.me, dama)
        assert g.klass >= g.klass_dama
        assert sum(f >= len(solo.FORM_YAKU) for f in g.forms) == min(g.dora, 3)  # ドラの印は、枚数ぶん


def test_patterns_count_the_ways_to_pick_the_missing_tiles_from_the_draws():
    _, hand, draws = sg.own_draws(START, BASE)
    g = sg.guide(START, BASE)
    found = sg.goals(START, BASE)
    assert g.draws == tuple(draws) and len(g.shapes) == len(found) > 0
    assert [tuple(s) for s in g.shapes] == [tuple(sg._kinds(x.tiles)) for x in found]
    assert list(g.klass) == [x.klass for x in found] and list(g.klass_dama) == [x.klass_dama for x in found]
    held = Counter(t // 4 for t in hand)
    ways = sg.patterns(g.shapes, sg._kinds(hand), sg._kinds(draws))
    order = sorted(range(len(found)), key=lambda i: sum((Counter(t // 4 for t in found[i].tiles) - held).values()))
    for i in order[:: max(1, len(order) // 5)]:  # 数え直しは重いので、足りない枚数の違うものを、いくつか
        lack = Counter(t // 4 for t in found[i].tiles) - held
        picks = combinations(draws, sum(lack.values()))  # 順番を見ずに、来るツモの中から足りない牌を選ぶ選び方
        assert ways[i] == sum(Counter(t // 4 for t in pick) == lack for pick in picks) >= 1
    late = sg.patterns(g.shapes, sg._kinds(hand), sg._kinds(draws[-1:]))  # 来る牌が足りない最終形は、0
    assert (late <= ways).all() and (late == 0).any()


def test_a_teacher_trial_cuts_to_keep_the_most_patterns_and_wins():
    counts = {"riichi": 0, "dama": 0}
    for doras in solo.DORAS:
        start = replace(START, doras=doras)
        found = {BASE + w: sg.guide(start, BASE + w) for w in range(24)}
        for aim in (1, 2, 3):
            need = solo.AIM_CLASS[aim]
            chosen = sg.teachers(found, need, 24, random.Random(aim))
            assert sg.teachers(found, need, 6, random.Random(aim)) == chosen[:6]  # 上限まで
            assert {w for w, _ in chosen} == {w for w, g in found.items() if (g.klass >= need).any()}
            for wall, g in chosen:
                rng = random.Random(wall)

                def any_allowed(scene, allowed, ctx, rng=rng):
                    assert ctx["guided"]
                    return rng.choice(allowed)  # 並んだ候補は、どれを選んでも、パターンが残る

                t = solo.run(start, wall, aim, any_allowed, narrow=partial(sg.narrow, g, need))
                # 届く最終形が1つでもある山では、パターンが残る牌を切り続ければ、狙いどおりに和了る
                assert t.won and t.klass >= need and not t.ankans and not t.blind_riichi and not t.short
                counts["riichi" if t.riichi else "dama"] += 1
    assert counts["riichi"] and counts["dama"]  # リーチした回も、ダマで和了った回も、ある
    assert sg.teachers({}, 1, 4, random.Random(0)) == []


def test_winning_counts_finds_the_three_kinds_of_hands():
    def counts(kinds):
        c = [0] * 34
        for k in kinds:
            c[k] += 1
        return c

    normal = counts([0, 1, 2, 3, 4, 5, 9, 9, 9, 18, 19, 20, 27, 27])
    pairs = counts([0, 0, 3, 3, 9, 9, 12, 12, 20, 20, 27, 27, 33, 33])
    orphans = counts([*sg.YAOCHU, 33])
    for hand in (normal, pairs, orphans):
        assert sg.winning_counts(hand) == {tuple(hand)}
    assert sg.winning_counts(counts([0, 1, 2, 3, 4, 5, 9, 9, 9, 18, 19, 20, 27, 28])) == set()
    assert (
        len(sg.winning_counts(counts([0, 1, 2, 3, 4, 5, 6, 9, 9, 9, 18, 19, 20, 27, 27]))) == 3
    )  # 123456・234567・123567


# ---- 副露付き一人麻雀の教師（鳴ける牌が出た時点で、最終形を作り直す）


def first_allowed(scene, allowed, ctx):
    return allowed[0]


def test_winning_counts_with_melds_are_shorter_and_have_no_seven_pairs():
    avail = [2] * 34
    closed, open_ = sg.winning_counts(avail), sg.winning_counts(avail, 3)
    assert {sum(c) for c in closed} == {14} and {sum(c) for c in open_} == {11}
    assert any(max(c) == 2 and sum(c) == 14 and c.count(2) == 7 for c in closed)  # 門前には、七対子がある
    assert all(any(n >= 2 for n in c) and sum(c) == 11 for c in open_)


def test_table_guides_match_the_solo_guide_of_each_seat():
    start = solo.table_of(701)
    wall = BASE + 3
    for seat, g in enumerate(sg.table_guides(start, wall)):
        env, hand, draws = sg.own_draws(replace(start, me=seat), wall)
        assert sorted(start.table[seat]) == sorted(hand) and list(g.draws) == draws
        assert g.melds == 0 and len(g.shapes) == len(sg._goals(env, seat, hand, draws))


def test_table_teachers_reach_their_goals_and_call_only_for_more_patterns():
    calls = 0
    for seed, aim in ((701, 0), (704, 1), (705, 1)):
        need = solo.AIM_CLASS[aim]
        start = replace(solo.table_of(seed), doras="no_red")
        for wall in range(900, 904):
            guides = sg.table_guides(start, wall)
            has = [bool((g.klass >= need).any()) for g in guides]
            teachers = {s: sg.Teacher(need, g) for s, g in enumerate(guides)}
            trials = solo.run_table(start, wall, aim, first_allowed, teachers)
            for seat, t in enumerate(trials):
                assert not t.short and not t.blind_riichi
                assert t.won or not has[seat]  # 届く最終形のある席は、鳴きがあっても、和了る
                calls += t.calls
    assert calls > 0


def test_teacher_passes_when_calling_leaves_no_more_patterns():
    # 倍満以上は、ほとんどの手で、鳴いても鳴かなくても届かない（どちらも0）。同じ数なら、鳴かない
    need = 4
    for seed in (701, 702):
        start = replace(solo.table_of(seed), doras="none")
        for wall in range(900, 903):
            guides = sg.table_guides(start, wall)
            teachers = {s: sg.Teacher(need, g) for s, g in enumerate(guides)}
            trials = solo.run_table(start, wall, 3, first_allowed, teachers)
            for seat, t in enumerate(trials):
                if not (guides[seat].klass >= need).any():
                    assert t.calls == 0
