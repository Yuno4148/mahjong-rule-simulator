"""一人麻雀のゴールの逆算：配牌と、これから来る自分のツモを全部見て、和了れる最終形を数え上げる。

一人麻雀（solo.py）では、ほかの3席がツモ切りなので、山の番号が決まれば、自分のツモは順番まで決まっている。
切る牌は自由なので、「どう切るか」の全探索は、「配牌13枚とツモの中から、どの14枚で和了るか」を選ぶことと同じに
なる。最終形ごとに、いちばん早く和了れるツモの番（14枚のうち、最後に来る牌をツモる番）が決まる。

ここで出したゴール（最終形）は、未来のツモを知っている者の手順である。試行錯誤だけでは見つけにくい、手を壊して
役を重ねる手順を、評価モデルに経験させるための教師に使う（solo_learn.py）。

教師の回は、「最終形を見据えて打つ」ことを教えるためのもの。1つの最終形に決め打ちはしない。毎巡、切ったあとに、
条件を満たすパターンがいちばん多く残る牌を切る。パターンは、手牌と、これから来る自分のツモ（順番は見ない。集まりと
して見る）から作れる、狙いに届く和了り方の1つ1つ（最終形が違えば別のパターン。同じ最終形でも、足りない牌の選び方が
違えば別のパターン）。パターンがたくさん残っている手が、ツモの順番によらず早い手である。パターンが少ししかない手は、
その牌がたまたま早く来たときだけ早い（上振れ。順番は、評価モデルには知りようがないので、教える価値がない）。

- `own_draws`：その山での、ツモる前の手牌13枚と、自分のツモの並び。
- `goals`：和了れる最終形の全部（最終形ごとに、いちばん早い和了）。
- `guide`：教師の回の手引き（その山の最終形の全部と、自分のツモの並び）。
- `patterns`：手牌と、これから来る牌から作れる、パターンの数。
- `teachers`：教師の回にする山を選ぶ。
- `narrow`：教師の回の、切る候補の絞り込み（パターンがいちばん多く残る牌。テンパイでは、山を知らない者として締める）。
- `Teacher`：教師の回の、席1つの打ち方。副露付き一人麻雀（solo.py の `table_steps`）では、鳴ける牌が出た時点で、
  鳴いた形と鳴かない形のそれぞれについて、いまの手牌と、鳴く牌と、残っている山の牌（自分にこれから来る牌）から
  最終形を作り直し、条件を満たすパターンの多いほうを選ぶ。ほかの席がこの先に切る牌は、数えない（出た時点で、
  その牌だけを足して作り直すので、順番が入ってこない）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np

from riichienv import ActionType, RiichiEnv

from . import solo
from .inputs import CHI, DISCARD, PASS, PON, RIICHI

SUITS = 3
YAOCHU = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
RED_TILES = (16, 52, 88)  # 赤5m・赤5p・赤5s の牌の番号


@dataclass(frozen=True)
class Goal:
    """和了れる最終形の1つ。"""

    draw: int  # 和了る自分のツモの番（1始まり。最終形の14枚のうち、最後に来る牌をツモる番）
    tiles: tuple[int, ...]  # 最終形の14枚（牌の番号。最後が和了牌）
    klass: int  # 区分（solo.py の `point_class`）。リーチできるなら、リーチした場合
    klass_dama: int  # リーチしない場合の区分（役がなくて和了れなければ −1）
    forms: tuple[int, ...]  # 役・ドラの印（solo.py の `FORM_NAMES` の番号）。`klass` と同じ場合のもの
    dora: int  # 最終形のドラの枚数（赤を含む）


@dataclass(frozen=True)
class Guide:
    """教師の回の手引き：その山で和了れる最終形の全部（`goals` と同じもの）と、自分のツモの並び。"""

    draws: tuple[int, ...]  # 自分のツモの並び（牌の番号）
    shapes: np.ndarray  # (最終形の数, 34)：最終形の、牌の種類ごとの枚数
    klass: np.ndarray  # (最終形の数,)：区分（リーチできるなら、リーチした場合）
    klass_dama: np.ndarray  # (最終形の数,)：リーチしない場合の区分
    melds: int = 0  # 作ったときの、副露の数（最終形は、副露を除いた手牌の形）
    pool: np.ndarray | None = None  # 作るのに使った牌（手牌と、来る牌）の、種類ごとの枚数


def own_draws(start: solo.Start, wall_seed: int) -> tuple[RiichiEnv, list[int], list[int]]:
    """出発点 `start`・山 `wall_seed` の、配ったばかりの対局と、ツモる前の手牌13枚と、自分のツモの並び。

    ツモの並びは、自分がツモ切りだけをして、流局まで打ったときのもの（鳴きも暗槓もないので、切る牌を変えても、
    来る牌は変わらない）。"""
    env, obs = solo.deal(start, wall_seed)
    me, kyoku = start.me, solo._kyoku(env)
    hand: list[int] | None = None
    draws: list[int] = []
    while not env.done() and solo._kyoku(env) == kyoku:
        acts = {}
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            if pid == me and not any(a.action_type == ActionType.PASS for a in legal):
                if hand is None:
                    hand = list(env.hands[me])
                    hand.remove(env.drawn_tile)
                draws.append(env.drawn_tile)
            acts[pid] = solo._dummy(env, legal)
        obs = env.step(acts)
    return solo.deal(start, wall_seed)[0], hand or [], draws


@lru_cache(maxsize=65536)  # 同じ枚数の並びは、山が違ってもよく出る
def _suit_sets(avail: tuple[int, ...]) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
    """数牌1色の、使える枚数 `avail`（9種類）の中から作れる、面子 m 個＋雀頭 p 個の牌の組（枚数の並び）の全部。"""
    out: set[tuple[int, int, tuple[int, ...]]] = set()

    def walk(at: int, left: list[int], used: list[int], m: int) -> None:
        if m <= 4:
            out.add((m, 0, tuple(used)))
            for i in range(9):  # 雀頭を1つ足した形
                if left[i] >= 2:
                    out.add((m, 1, tuple(u + 2 * (j == i) for j, u in enumerate(used))))
        if m == 4:
            return
        for i in range(at, 9):  # 面子を、始まりの位置の小さい順に取る（同じ組を、別の順で作らない）
            if left[i] >= 3:
                left[i] -= 3
                used[i] += 3
                walk(i, left, used, m + 1)
                left[i] += 3
                used[i] -= 3
            if i <= 6 and left[i] and left[i + 1] and left[i + 2]:
                for j in (i, i + 1, i + 2):
                    left[j] -= 1
                    used[j] += 1
                walk(i, left, used, m + 1)
                for j in (i, i + 1, i + 2):
                    left[j] += 1
                    used[j] -= 1

    walk(0, list(avail), [0] * 9, 0)
    return tuple(out)


def _honor_sets(avail: tuple[int, ...]) -> list[tuple[int, int, tuple[int, ...]]]:
    """字牌の、使える枚数 `avail`（7種類）の中から作れる、刻子 m 個＋雀頭 p 個の牌の組の全部。"""
    out = []
    for use in product((0, 2, 3), repeat=7):
        m, p = use.count(3), use.count(2)
        if m <= 4 and p <= 1 and all(u <= a for u, a in zip(use, avail)):
            out.append((m, p, use))
    return out


def winning_counts(avail: list[int], sets: int = 4) -> set[tuple[int, ...]]:
    """牌の種類ごとの使える枚数 `avail`（34種類）の中から作れる、和了の形（種類ごとの枚数）の全部。

    `sets` 面子1雀頭（副露があれば、そのぶん面子が少ない）。副露がなければ、七対子と国士無双も。役があるかどうかは、
    ここでは見ない。"""
    out: set[tuple[int, ...]] = set()
    groups = [_suit_sets(tuple(avail[s * 9 : s * 9 + 9])) for s in range(SUITS)] + [_honor_sets(tuple(avail[27:]))]
    by_mp: list[dict[tuple[int, int], list[tuple[int, ...]]]] = []
    for group in groups:
        d: dict[tuple[int, int], list[tuple[int, ...]]] = {}
        for m, p, use in group:
            d.setdefault((m, p), []).append(use)
        by_mp.append(d)
    for keys in product(*(d.keys() for d in by_mp)):
        if sum(m for m, _ in keys) == sets and sum(p for _, p in keys) == 1:
            for parts in product(*(d[k] for d, k in zip(by_mp, keys))):
                out.add(parts[0] + parts[1] + parts[2] + parts[3])
    if sets != 4:
        return out
    pairs = [k for k in range(solo.KINDS) if avail[k] >= 2]
    for seven in combinations(pairs, 7):
        out.add(tuple(2 * (k in seven) for k in range(solo.KINDS)))
    if all(avail[k] for k in YAOCHU):
        for twice in YAOCHU:
            if avail[twice] >= 2:
                out.add(tuple((k in YAOCHU) + (k == twice) for k in range(solo.KINDS)))
    return out


def _pick_tiles(counts: tuple[int, ...], copies: list[list[tuple[int, int]]], reds: bool) -> tuple[int, list[int]]:
    """最終形（種類ごとの枚数）に使う牌を、早く来る順に選ぶ。和了る番と、14枚（最後が和了牌）を返す。

    `copies[k]` は、種類 k の牌の（来る番、牌の番号）を、来る番の順に並べたもの（配牌は0番）。赤のある局
    （`reds`）では、赤5は、和了る番までに来ていれば、和了牌でない同じ種類の牌と入れ替えて使う（翻が増えるだけで、
    和了る番は変わらない）。"""
    chosen = [c for k, n in enumerate(counts) for c in copies[k][:n]]
    draw, win = max(chosen)
    rest = [t for _, t in chosen if t != win]
    for red in RED_TILES if reds else ():
        k = red // 4
        if red in rest or red == win or not any(t // 4 == k for t in rest):
            continue
        if any(t == red and at <= draw for at, t in copies[k]):
            rest[next(i for i, t in enumerate(rest) if t // 4 == k)] = red
    return draw, [*rest, win]


def goals(start: solo.Start, wall_seed: int) -> list[Goal]:
    """出発点 `start`・山 `wall_seed` で和了れる最終形の全部。最終形ごとに、いちばん早い和了を1つ。

    役のない形（リーチしても和了れない形）は除く。"""
    env, hand, draws = own_draws(start, wall_seed)
    return _goals(env, start.me, hand, draws)


def guide(start: solo.Start, wall_seed: int) -> Guide:
    """出発点 `start`・山 `wall_seed` の、教師の回の手引き。"""
    env, hand, draws = own_draws(start, wall_seed)
    return guide_of(env, start.me, hand, draws)


def guide_of(env: RiichiEnv, me: int, hand: list[int], draws: list[int]) -> Guide:
    """対局 `env` の席 `me` の、手牌 `hand`（副露を除く）と、これから来る牌 `draws` から作る、手引き。"""
    found = _goals(env, me, hand, draws)
    shapes = np.array([_kinds(g.tiles) for g in found], dtype=np.int64).reshape(len(found), solo.KINDS)
    klass, dama = np.array([g.klass for g in found], dtype=np.int64), np.array([g.klass_dama for g in found])
    return Guide(tuple(draws), shapes, klass, dama.astype(np.int64), len(env.melds[me]), _kinds([*hand, *draws]))


def table_guides(start: solo.Start, wall_seed: int) -> list[Guide]:
    """卓の出発点 `start`・山 `wall_seed` の、4席それぞれの手引き（鳴きがなければ、各席に来る牌から作る）。"""
    env, _ = solo.deal(start, wall_seed)
    piles = solo.Piles(env)
    out = []
    for seat in range(4):
        hand, draws = list(env.hands[seat]), piles.coming(seat)
        if len(hand) == 14:  # 親は、最初のツモを持っている
            hand.remove(env.drawn_tile)
            draws = [env.drawn_tile, *draws]
        out.append(guide_of(env, seat, hand, draws))
    return out


def _kinds(tiles) -> np.ndarray:
    """牌の番号の並びの、種類ごとの枚数（34個）。"""
    return np.bincount([t // 4 for t in tiles], minlength=solo.KINDS)


# 同じ種類の牌が、これから `f` 枚来るとき、そこから `n` 枚を選ぶ選び方の数（足りなければ0）
WAYS = np.array([[comb(f, n) for n in range(5)] for f in range(5)], dtype=np.int64)


def patterns(shapes: np.ndarray, hand: np.ndarray, coming: np.ndarray) -> np.ndarray:
    """最終形 `shapes`（最終形の数, 34）ごとの、パターンの数：手牌 `hand`（種類ごとの枚数）に足りない牌を、
    これから来る牌 `coming`（種類ごとの枚数。順番は見ない）の中から選ぶ選び方の数。来る牌が足りない最終形は0。"""
    lack = np.clip(shapes - hand, 0, None)
    return WAYS[np.broadcast_to(coming, lack.shape), lack].prod(1)


def _goals(env: RiichiEnv, me: int, hand: list[int], draws: list[int]) -> list[Goal]:
    copies: list[list[tuple[int, int]]] = [[] for _ in range(solo.KINDS)]
    for at, t in [(0, t) for t in hand] + [(i + 1, t) for i, t in enumerate(draws)]:
        copies[t // 4].append((at, t))
    for c in copies:
        c.sort()
    out = []
    menzen = solo._menzen(env, me)
    for counts in winning_counts([len(c) for c in copies], 4 - len(env.melds[me])):
        draw, tiles = _pick_tiles(counts, copies, env.rule.aka_dora)
        dama = solo._tsumo_result(env, me, tiles[:-1], tiles[-1], False)
        # テンパイの形は、和了る前の番までにそろっている。その番でリーチできる（門前で、2番目以降のツモで和了るなら）
        res = solo._tsumo_result(env, me, tiles[:-1], tiles[-1], True) if draw >= 2 and menzen else dama
        if res.is_win:
            yaku, han = list(res.yaku), list(res.yaku_han)
            dora = sum(h for y, h in zip(yaku, han) if y in solo.DORA_YAKU)
            klass, klass_dama = solo._result_class(env, me, res), solo._result_class(env, me, dama)
            out.append(Goal(draw, tuple(tiles), klass, klass_dama, solo.win_forms(yaku, han), dora))
    return out


def teachers(found: dict[int, Guide], need: int, limit: int, rng: random.Random) -> list[tuple[int, Guide]]:
    """山ごとの手引き `found`（山の番号 → 手引き）から、教師の回にする（山、手引き）を、`limit` 個まで選ぶ。

    区分 `need` に届く最終形が1つでもある山だけ。それが `limit` より多ければ、でたらめに選ぶ。"""
    out = [(wall, g) for wall, g in found.items() if (g.klass >= need).any()]
    rng.shuffle(out)
    return out[:limit]


def narrow(
    guide: Guide, need: int, env: RiichiEnv, me: int, info: dict, allowed: list[int], coming: list[int]
) -> list[int]:
    """教師の回の、選べる候補：切ったあとに、条件を満たすパターン（区分 `need` に届く最終形の、`patterns`）が
    いちばん多く残る牌を切る候補だけにする。同じ数の候補が並んだら、その中のどれを切るかは、選び手。
    `coming` は、これから来る牌（順番は見ない。集まりとして数える）。

    届くテンパイに着いたら、山を知らない者として締める：リーチしないと区分 `need` に届かない待ちが1つでも残る
    なら、リーチを選ばせる（和了牌がダマで届くと知っていても、ほかの待ちが届かないなら、山を知らない者はリーチ
    する）。どの待ちもダマで届くなら、リーチしない。リーチは、そのテンパイのまま和了れるパターンが残るものだけ
    （いちばん多く残るもの）。暗槓と、届かない和了は、選ばせない。"""
    cuts = [i for i in allowed if int(info["kinds"][i]) == DISCARD]
    if not cuts or env.riichi_declared[me]:
        return cuts or allowed
    reds = env.rule.aka_dora
    tiles = list(env.hands[me])
    hand = _kinds(tiles)
    coming = _kinds(coming)  # これから来る牌（順番は見ない）
    shapes = guide.shapes[guide.klass >= need]

    def left(i: int, ready: bool) -> int:
        """候補 i で切ったあとに残る、パターンの数（`ready` なら、そのテンパイのまま和了れるものだけ）。"""
        after = hand.copy()
        after[cut(i) // 4] -= 1
        ways = patterns(shapes, after, coming)
        return int(ways[(np.clip(shapes - after, 0, None).sum(1) == 1)].sum() if ready else ways.sum())

    def cut(i: int) -> int:  # 候補 i が切る牌
        return info["first"][i].tile if info["second"][i] is None else info["second"][i]

    def closes(i: int) -> bool:  # リーチの候補 i：届くリーチで、ダマでは届かない待ちが残る
        tiles13 = list(tiles)
        tiles13.remove(cut(i))
        return solo.reach(env, me, tiles13, 4)[1] >= need > solo.dama_floor(env, me, tiles13)

    riichi = {i: left(i, True) for i in allowed if int(info["kinds"][i]) == RIICHI}
    riichi = {i: n for i, n in riichi.items() if n and closes(i)}
    kept = riichi or {i: left(i, False) for i in cuts}
    best = [i for i, n in kept.items() if n == max(kept.values())]
    plain = [i for i in best if not _key(cut(i), reds)[1]]  # 並んだら、赤5は残す
    return plain or best


def _key(tile: int, reds: bool) -> tuple[int, bool]:
    """牌の見分け方：種類と、赤かどうか（赤のない局では、赤5も、ふつうの5）。候補は、この単位で1つずつある。"""
    return tile // 4, reds and tile in RED_TILES


class Teacher:
    """教師の回の、席1つの打ち方（`solo.Narrow` として使う）。手引きを持ち、要るときに作り直しながら、候補を絞る。

    手引きは、手牌（副露を除く）と、これから来る牌から作った、和了れる最終形の全部。鳴いたとき（副露が増えた）と、
    来る牌に、手引きを作ったときにはなかった牌が加わったとき（ほかの席の鳴きで、ツモが1回増えた）に、作り直す。
    来る牌が減っただけなら、作り直さない（なくなった牌を使う最終形は、パターンが0になる）。

    鳴ける牌が出たときは、その時点で作り直す：鳴いた形（鳴く牌を足して面子を固定し、1枚切ったあと。区分は、鳴いた
    手として出す。来る牌は、鳴いたあとに実際に引く牌）と、鳴かない形のそれぞれで、条件を満たすパターンを数えて、
    多いほうを選ぶ。同じ数なら、鳴かない（鳴いても、目指せる最終形が増えない）。ほかの席がこの先に切る牌は、
    数えない。カンは、しない。"""

    def __init__(self, need: int, guide: Guide | None = None):
        self.need, self.guide = need, guide

    def __call__(self, env: RiichiEnv, me: int, info: dict, allowed: list[int], coming: list[int]) -> list[int]:
        hand = list(env.hands[me])
        g = self.guide
        if g is None or g.melds != len(env.melds[me]) or (_kinds([*hand, *coming]) > g.pool).any():
            self.guide = guide_of(env, me, hand, coming)
        if any(int(info["kinds"][i]) == PASS for i in allowed):
            return self._claim(env, me, info, allowed, coming)
        return narrow(self.guide, self.need, env, me, info, allowed, coming)

    def _claim(self, env: RiichiEnv, me: int, info: dict, allowed: list[int], coming: list[int]) -> list[int]:
        """ほかの席の捨て牌に対する候補：見送りか、パターンがそれより多く残る「鳴いて、この牌を切る」。"""
        shapes = self.guide.shapes[self.guide.klass >= self.need]
        most = int(patterns(shapes, _kinds(env.hands[me]), _kinds(coming)).sum())
        best = [i for i in allowed if int(info["kinds"][i]) == PASS]
        called: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # 鳴き方 → 鳴いた直後の手牌、最終形、来る牌
        for i in allowed:
            first = info["first"][i]
            if int(info["kinds"][i]) not in (CHI, PON):
                continue
            key = (first.action_type, first.tile, tuple(sorted(first.consume_tiles)))
            if key not in called:
                sim, left = solo.after_call(env, me, first)
                after = coming[:left]  # 鳴いたあとに、実際に引く牌
                g = guide_of(sim, me, list(sim.hands[me]), after)
                called[key] = _kinds(sim.hands[me]), g.shapes[g.klass >= self.need], _kinds(after)
            held, goals, rest = called[key]
            kept = held.copy()
            kept[info["second"][i] // 4] -= 1
            n = int(patterns(goals, kept, rest).sum())
            if n > most:
                most, best = n, [i]
            elif n == most and int(info["kinds"][best[0]]) != PASS:
                best.append(i)
        return best
