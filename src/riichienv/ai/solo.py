"""一人麻雀の場（設計書9章「本番のモデルの再設計・第2版」の、速度評価モデルと打点評価モデルの学習に使う）。

対局の本体（4人用）をそのまま使う。自分の席のほかの3席は、ツモ切りするだけの席にする（鳴かない、リーチしない、
和了らない）。自分も、3席の捨て牌を鳴かず、ロンしない。和了は、自分のツモだけ。

- ルールは、天鳳から、裏ドラ・一発・途中流局・流し満貫を外したもの（`solo_rule`）。門前ツモとリーチの1翻は数える。
- テンパイしても終わらない。和了牌をツモって、狙いを満たしていれば、和了って終わる。
  自分のツモがなくなれば、流局で終わる。
- 狙いは、制約である：狙いを満たさない和了は、認めない。満たせないなら、和了らずに終わるのが正しい。
- 狙い（`AIMS`）：速度（何点でもよい）、3900以上、7700以上、跳満以上。区分は、ツモで受け取る点数の合計で決める
  （`point_class`。子の点数で、3900未満／3900以上で7700未満／7700以上で跳満未満／跳満／倍満以上。親は1.5倍の点数が
  同じ区分）。天鳳は切り上げ満貫がないので、区分2の線は、満貫（8000）ではなく7700に置く。
- 狙いを満たさない和了牌をツモったとき：終わりにしない。「和了る」と「和了らずに切る」を、選ばせる
  （手の変化を待つ仮のテンパイで、安い和了牌を見送れるように）。届かない和了を選んだら、制約を破ったことになる。
  ただし、どの待ちでも狙いに届かない形でリーチしていたら、選ばせずに和了にする（条件のないリーチをかけたこと自体が、
  制約を破っている）。高目なら届くリーチでは、安目の和了牌を見送れる。条件のないリーチかどうかは、リーチをかけた
  時点で決まり、あとから変わらない（高目の牌が、あとで全部見えてしまっても、条件のあるリーチのまま）。
- 結果の値（`Trial.value`）。速さの割合は、和了ったツモも1回と数えて、（残りのツモの数 ＋ 1）÷ 18。
  数えるのは、その局の残りのツモ（出発点からではない）。
  - 速度の狙い（0〜1）：和了ったら、速さの割合。流局は0。
  - 打点の狙い（−1〜1）。終わり方の意味で決める：
    - 狙いどおりに和了った：1/2 ＋ 1/2 × 速さの割合（目的を果たした。どんなに遅くても、空振りより上）
    - 届く形のテンパイで流局した（空振り）：1/2（目的を果たせる形まで作った。足りなかったのはツモだけ）
    - テンパイできずに流局した、届かない形のテンパイで流局した：0（得ていないが、制約を破ってもいない）
    - 届かない和了を選んだ、リーチ後に届かない和了牌をツモった：−1（制約を破った）
    「届く形」は、流局の時点の手牌13枚で、まだ見えていないどれかの待ちをツモれば、狙いを満たすこと
    （リーチしていれば、リーチ込み）。1/2 は、「届く形を作る」と「それをツモる」を、同じ重さにしたもの。
- 選べる行動は、打牌、リーチ、暗槓と、狙いを満たさない和了牌をツモったときの和了。加槓と大明槓は、入れない。
  リーチ後は、暗槓できるときと、高目なら届くリーチで安目の和了牌をツモったときだけ選び、ほかはツモ切りする。

出発点（`Start`）は、席と、手牌13枚と、ドラ表示牌。同じ出発点を、山の番号（`wall_seed`）を変えて何度も打てる。
手牌を指定しない出発点は、その山の番号で配られた手をそのまま使う。

副露付き一人麻雀（`table_steps` の `calls`。仕掛けを覚えさせるための形）：4席とも打ち手にして、4人同時に打つ。
出発点は、4席の手牌を決めた卓（`Start.table`）。相手の河は見ないが、ほかの席が切った牌は、鳴ける牌なら鳴ける
（チー・ポン・大明槓。加槓も選べる）。ロンは、ない。だれかが和了っても（本体には和了を伝えない）、ほかの席は
そのまま続ける。和了った席・制約を破った席は、そのあとツモ切りするだけの席になる。鳴きがあると、山は、本物の
決まりのままずれる。教師のみの卓だけは、だれが鳴いても、各席に来る牌の並びを、ずらさない（`Piles`。ツモの回数
だけが、本物の決まりのまま動く）。

途中の巡目の場面も、出発点にできる（`Start.scene`）。一人麻雀の試行の途中で通った場面の写し（`Trial.midpoint`）を
使う。自分の手牌・副露・河・ドラ表示牌はそのままにして、自分から見えていない牌（ほかの3席の手牌と山）を、
山の番号ごとに混ぜ直す。実戦の牌譜は、使わない。
"""

from __future__ import annotations

import random
from collections.abc import Callable, Generator
from dataclasses import dataclass, field

import numpy as np

from riichienv import (
    ActionType,
    Conditions,
    GameRule,
    HandEvaluator,
    KanDora,
    RiichiEnv,
    get_all_yaku,
    get_yaku_by_id,
)
from riichienv import _riichienv as core

from .inputs import ANKAN, CHI, DAIMINKAN, DISCARD, KAKAN, LAYOUT, PASS, PON, RIICHI, TSUMO, Scene, scene_of

CHOICES = (DISCARD, RIICHI, ANKAN)  # 選び手が選ぶ行動の種類（狙いを満たさない和了牌をツモったときは、TSUMO も）
TABLE_CHOICES = (*CHOICES, KAKAN)  # 副露付き一人麻雀の卓で、自分の番に選ぶ行動の種類
CLAIMS = (PASS, CHI, PON, DAIMINKAN)  # 副露付き一人麻雀の卓で、ほかの席の捨て牌に対して選ぶ行動の種類（ロンは、ない）

OWN_DRAWS = 18  # 1局の自分のツモの回数（割引の幅は 1/18）
AIMS = ("speed", "3900", "7700", "haneman")  # 狙い：速度、3900以上、7700以上、跳満以上
AIM_CLASS = (0, 1, 2, 3)  # 狙いごとの、要る区分（0＝何点でもよい）
N_CLASSES = 5  # 点数の区分の数
CLASS_LINES_KO = (3900, 7700, 12000, 16000)  # 子：区分1〜4の下の線（ツモで受け取る合計）
CLASS_LINES_OYA = (5800, 11600, 18000, 24000)  # 親：同じ区分の線（子の1.5倍）
FORM_SHARE = 0.5  # 打点の狙いの値のうち、「届く形を作る」の重さ（残りが「それをツモる」）
BREAK_VALUE = -1.0  # 打点の狙いで、届かない和了を選んだとき・条件のないリーチを打ったとき（制約を破った）の値
DORA_INDEX = 4  # 山の並びの中の、ドラ表示牌の位置（本体の決まり）
DEAD_WALL = 14  # 山の並びの先頭の、王牌の枚数

Choose = Callable[[Scene, list[int], dict], int]
# 選べる候補を絞る（対局、席、候補の中身、候補の番号、その席にこれから来る牌）
Narrow = Callable[[RiichiEnv, int, dict, list[int], list[int]], list[int]]


def solo_rule(doras: str = "all") -> GameRule:
    """一人麻雀のルール：天鳳から、裏ドラ・一発・途中流局・流し満貫を外す。`doras`（`DORAS`）で、赤とカンドラも外す。

    表ドラを外すスイッチは、ルールにない。ドラなしの局では、配ったあとで、ドラ表示牌を空にする（`deal`）。"""
    rule = GameRule.preset("tenhou")
    rule.aka_dora = doras == "all"
    if doras == "none":
        rule.kan_dora = KanDora.Disabled
    rule.ura_dora = False
    rule.ippatsu = False
    rule.kyuushu_kyuuhai = False
    rule.suufon_renda = False
    rule.suukan_sanra = False
    rule.suucha_riichi = False
    rule.nagashi_mangan = False
    return rule


def point_class(total: int, dealer: bool) -> int:
    """ツモで受け取る点数の合計 `total` の区分（0〜4）。"""
    lines = CLASS_LINES_OYA if dealer else CLASS_LINES_KO
    return sum(total >= x for x in lines)


def tsumo_total(result, dealer: bool) -> int:
    """ツモ和了の結果 `result` で、受け取る点数の合計（本場・供託は含めない）。"""
    if dealer:
        return int(result.tsumo_agari_ko) * 3
    return int(result.tsumo_agari_oya) + int(result.tsumo_agari_ko) * 2


@dataclass(frozen=True)
class Start:
    """出発点：自分の席と、手牌13枚（牌の番号）と、ドラ表示牌（牌の番号）。指定しなければ、配られたまま。"""

    me: int = 0
    hand: tuple[int, ...] | None = None
    dora: int | None = None
    scene: RiichiEnv | None = None  # 途中の巡目の場面（自分の番で、ツモった直後の本体の写し）。あれば、これを使う
    kind: str = "deal"  # 出発点の種類：deal＝配牌、mid＝途中の巡目の手、skew＝偏らせた手
    # 副露付き一人麻雀の卓：4席の手牌13枚ずつ（席の順）。あれば、`hand` の代わりに、これを使う（4席とも打ち手）
    table: tuple[tuple[int, ...], ...] | None = None
    doras: str = "all"  # ドラの出し方（`DORAS`）。途中の巡目の場面では、写した対局のものが使われる
    round_wind: int = 0  # 場風（0＝東場、1＝南場）。途中の巡目の場面では、写した対局のものが使われる
    name: str = ""  # 決まった卓の名前（確かめの卓。`CHECK_TABLES`）。数字を、卓ごと・席ごとに分けるのに使う


@dataclass
class Decision:
    """自分の判断の場面1つ：場面、選べた候補の番号、選んだ候補の番号、そのときの残りのツモの数。"""

    scene: Scene
    allowed: list[int]
    chosen: int
    draws_left: int


@dataclass
class Trial:
    """一人麻雀の1回の結果。"""

    won: bool = False  # 狙いを満たす和了で終わったか
    klass: int = -1  # 和了ったときの区分（和了っていなければ −1）
    draws_left: int = 0  # 和了ったあとに残っていた自分のツモの数
    value: float = 0.0  # 結果の値（速度の狙いは0〜1、打点の狙いは −1〜1。このファイルの冒頭を見よ）
    short: bool = False  # 狙いに届かない和了を選んで終わったか（制約を破った）
    miss: bool = False  # 届く形のテンパイで流局したか（空振り。打点の狙いだけ）
    # 条件のないリーチ（かけた時点で、どの待ちでも狙いに届かない）。打点の狙いでは、打った時点で終わる（制約を破った）
    blind_riichi: bool = False
    tenpai: bool = False  # 最後の自分のツモの前に、テンパイしていたか（和了った回・届かない和了を選んだ回も含む）
    drawn: bool = False  # 流局で終わったか（和了らず、制約も破らずに、自分のツモがなくなった）
    drawn_tenpai: bool = False  # 流局したときの最後の手牌（13枚）で、テンパイしていたか
    riichi: bool = False  # リーチしていたか
    ankans: int = 0  # 暗槓した回数
    calls: int = 0  # 鳴いて作った面子の数（チー・ポン・大明槓。加槓は、もとのポンの1つのまま）
    forms: tuple[int, ...] = ()  # 和了ったときの役・ドラの印（`FORM_NAMES` の番号。和了っていなければ空）
    shape: tuple[int, ...] = ()  # 和了ったときの最終形の印（`win_shape` の番号。和了っていなければ空）
    decisions: list[Decision] = field(default_factory=list)
    n_decisions: int = 0  # 判断の場面の数（`decisions` を捨てたあとも残す）
    midpoint: RiichiEnv | None = None  # 途中の判断の場面の、本体の写し（`play_steps` の `keep_at` で取ったもの）


def deal(start: Start, wall_seed: int, rule: GameRule | None = None) -> tuple[RiichiEnv, dict]:
    """出発点 `start` を、山の番号 `wall_seed` で配る。対局と、最初の観測を返す。

    手牌とドラ表示牌を指定した出発点では、その山の番号で配ったあと、指定の牌を、いまある場所の牌と入れ替える
    （ほかの3席の手牌と山は、山の番号ごとに変わる）。卓の出発点（`Start.table`）では、4席の手牌を指定する
    （山だけが、山の番号ごとに変わる）。"""
    if start.scene is not None:
        env = start.scene.clone()
        reshuffle(env, start.me, wall_seed)
        return env, env.get_observations([start.me])
    rule = rule or solo_rule(start.doras)
    wanted: dict[int, tuple[int, ...]] = {}  # 席 → 指定の手牌
    if start.table is not None:
        wanted = dict(enumerate(start.table))
    elif start.hand is not None:
        wanted = {start.me: start.hand}
    for attempt in range(16):
        env = RiichiEnv(game_mode="4p-single", seed=wall_seed + attempt * 1_000_003, rule=rule)
        obs = env.reset(round_wind=start.round_wind) if start.round_wind else env.reset()
        # 親の最初のツモ牌は入れ替えられない。指定のドラ表示牌か、（親でない席の）指定の手牌と重なったら、
        # 山の番号をずらして配り直す
        taken = env.drawn_tile == start.dora or any(
            env.current_player != s and env.drawn_tile in hand for s, hand in wanted.items()
        )
        if not taken:
            break
    if not wanted and start.dora is None:
        return _without_dora(env, obs) if start.doras == "none" else (env, obs)
    hands = [list(h) for h in env.hands]
    wall = list(env.wall)

    def swap(tile: int, hand_seat: int | None, wall_pos: int | None) -> None:
        """牌 `tile` を、席 `hand_seat` の手の1枚（指定の牌でないもの）か、山の位置 `wall_pos` の牌と入れ替える。"""
        if hand_seat is not None:
            keep = set(wanted[hand_seat]) | {env.drawn_tile}
            other = next(t for t in hands[hand_seat] if t not in keep)
            dest: tuple = ("hand", hand_seat, hands[hand_seat].index(other))
        else:
            other = wall[wall_pos]
            dest = ("wall", wall_pos)
        if other == tile:
            return
        for s in range(4):
            if tile in hands[s]:
                hands[s][hands[s].index(tile)] = other
                break
        else:
            wall[wall.index(tile)] = other
        if dest[0] == "hand":
            hands[dest[1]][dest[2]] = tile
        else:
            wall[dest[1]] = tile

    held = [t for hand in wanted.values() for t in hand]
    if any(len(hand) != 13 for hand in wanted.values()) or len(set(held)) != len(held):
        raise ValueError("手牌は、重なりのない13枚にする")
    if start.dora is not None:
        if start.dora in held:
            raise ValueError("ドラ表示牌が、手牌と重なっている")
        swap(start.dora, None, DORA_INDEX)
    for seat, hand in wanted.items():
        for tile in hand:
            if tile not in hands[seat]:
                swap(tile, seat, None)
    env.hands = hands
    env.wall = wall
    env.dora_indicators = [wall[DORA_INDEX]]
    if start.doras == "none":  # 牌の並びは、ドラのある局と同じにしておく（表示牌の位置の牌も、指定どおり）
        return _without_dora(env, obs)
    return env, env.get_observations(list(obs.keys()))


def _without_dora(env: RiichiEnv, obs: dict) -> tuple[RiichiEnv, dict]:
    """ドラ表示牌を空にした対局と、その観測（ドラなしの局。赤とカンドラは、ルールで外してある）。"""
    env.dora_indicators = []
    return env, env.get_observations(list(obs.keys()))


def reshuffle(env: RiichiEnv, me: int, seed: int) -> None:
    """自分から見えていない牌（ほかの3席の手牌と、これから引く山）を、番号 `seed` で混ぜ直す。

    王牌（山の並びの先頭 `DEAD_WALL` 枚。ドラ表示牌と嶺上牌）は動かさない。カンが1つでもあった場面には使えない
    （王牌の並びが変わっているため）。"""
    if env.rinshan_draw_count:
        raise ValueError("カンのあった場面は、混ぜ直せない")
    rng = random.Random(seed)
    hands = [list(h) for h in env.hands]
    wall = list(env.wall)
    pool = wall[DEAD_WALL:] + [t for s in range(4) if s != me for t in hands[s]]
    rng.shuffle(pool)
    for s in range(4):
        if s != me:
            n = len(hands[s])
            hands[s], pool = sorted(pool[:n]), pool[n:]
    wall[DEAD_WALL:] = pool
    env.hands = hands
    env.wall = wall


# 和了の形の印。評価モデルは、値のほかに、候補ごとに「この候補を選んだら、この形で和了る見込み」を答える
# （solo_nets.py）。値だけでは、国士で和了っても、タンヤオで和了っても、同じ速さなら同じ数字になるため。
# 印は、役の1つずつ（まとめない）と、ドラの枚数。一人麻雀で数えない役だけを外す。
NOT_COUNTED_YAKU = frozenset(
    {3, 4, 5, 6, 30, 33, 34, 35, 36, 51}
)  # 槍槓・偶然役・一発・裏ドラ・抜きドラ・天和・地和・人和
DORA_YAKU = frozenset({31, 32})  # ドラ・赤ドラ（翻の数が、枚数）
DORA_STEPS = (1, 2, 3)  # ドラの枚数の印：この枚数以上
FORM_YAKU: tuple[int, ...] = tuple(  # 印にする役の番号（`get_all_yaku()` の番号）
    y.id for y in get_all_yaku() if y.id not in NOT_COUNTED_YAKU | DORA_YAKU
)
FORM_NAMES: tuple[str, ...] = tuple(get_yaku_by_id(y).name for y in FORM_YAKU) + tuple(
    f"ドラ{n}枚以上" for n in DORA_STEPS
)
# 和了の最終形の印。役だけでは、同じ役でも、どの牌で作ったかが返らないので、和了ったときの手そのものも答えさせる。
# 牌の種類34 × 「その牌が n 枚以上ある」（n＝1〜4。暗槓の牌も含む）と、和了牌の種類34。
KINDS = 34
SHAPE_DIM = KINDS * 4 + KINDS
# ドラの出し方。同じ手・同じ山を、3通りとも打つ（solo_learn.py）。ドラがないと、役を重ねないと狙いに届かない。
# 手も山も同じでドラだけが違うので、ドラがあるだけで条件が大きく緩むことも、結果の差として学べる。
# all＝表ドラも赤もあり、no_red＝赤なし（表ドラとカンドラだけ）、none＝ドラなし（表ドラも赤もカンドラもなし）
DORAS = ("all", "no_red", "none")
SKEWS = ("suit", "pairs", "dora", "yakuhai", "kyushu")  # 偏らせた手の種類


def skewed_start(rng: random.Random, me: int = 0, skew: str | None = None) -> Start:
    """でたらめに配るだけでは、めったに来ない形の出発点を作る（染め手・対子手・ドラの多い手・役牌の対子・九種）。

    - suit：1つの色の牌と字牌を、合わせて8〜10枚（その色と字牌をひとまとめにした中から、でたらめに選ぶ）。
      残りは、ほかの2色の牌。合わせて9枚が、染めるかどうかの分かれ目。それより多い手は、迷わず染める手なので、作らない
    - pairs：対子を5つ。残り3枚はでたらめな牌
    - dora：ドラを3枚。残り10枚はでたらめな牌
    - yakuhai：三元牌か、場風（東）か、自風の対子か暗刻。残りはでたらめな牌
    - kyushu：一九字牌を、7〜11種類、1枚ずつ。残りはでたらめな牌（九種九牌の形。一人麻雀では流さずに打つ）"""
    skew = skew or rng.choice(SKEWS)
    hand: set[int] = set()
    dora: int | None = None

    def fill() -> None:
        while len(hand) < 13:
            t = rng.randrange(136)
            if t != dora:
                hand.add(t)

    if skew == "suit":
        suit = rng.randrange(3)
        own = [*range(suit * 36, suit * 36 + 36), *range(108, 136)]  # その色の牌と字牌
        others = [t for t in range(108) if t // 36 != suit]  # ほかの2色の牌
        hand |= set(rng.sample(own, rng.randint(8, 10)))
        hand |= set(rng.sample(others, 13 - len(hand)))
    elif skew == "pairs":
        for kind in rng.sample(range(34), 5):
            hand |= set(rng.sample(range(kind * 4, kind * 4 + 4), 2))
    elif skew == "dora":
        kind = rng.randrange(34)
        # ドラ表示牌の次の牌がドラ（数牌は同じ色で9の次が1、風牌は東南西北の順、三元牌は白發中の順で回る）
        if kind < 27:
            ind = kind // 9 * 9 + (kind % 9 + 8) % 9
        elif kind < 31:
            ind = 27 + (kind - 27 + 3) % 4
        else:
            ind = 31 + (kind - 31 + 2) % 3
        dora = ind * 4 + rng.randrange(4)
        hand |= set(rng.sample(range(kind * 4, kind * 4 + 4), 3))
    elif skew == "yakuhai":
        kind = rng.choice([31, 32, 33, 27, 27 + me])  # 白・發・中・場風の東・自風（親は東）
        hand |= set(rng.sample(range(kind * 4, kind * 4 + 4), rng.choice([2, 2, 3])))
    elif skew == "kyushu":
        yaochu = [0, 8, 9, 17, 18, 26, *range(27, 34)]
        hand |= {kind * 4 + rng.randrange(4) for kind in rng.sample(yaochu, rng.randint(7, 11))}
    else:
        raise ValueError(f"知らない種類：{skew}")
    fill()
    if dora is None:
        dora = rng.choice([t for t in range(136) if t not in hand])
    return Start(me=me, hand=tuple(sorted(hand)), dora=dora, kind="skew")


def start_of(wall_seed: int, me: int = 0, rule: GameRule | None = None) -> Start:
    """山の番号 `wall_seed` で配られた、席 `me` の手牌とドラ表示牌を、出発点にする（同じ手を、山を変えて打つため）。"""
    env, _ = deal(Start(me=me), wall_seed, rule)
    hand = [t for t in env.hands[me]]
    if len(hand) == 14:
        hand.remove(env.drawn_tile)
    return Start(me=me, hand=tuple(sorted(hand)), dora=env.dora_indicators[0])


def _menzen(env: RiichiEnv, me: int) -> bool:
    return all(not m.opened for m in env.melds[me])


def _conditions(env: RiichiEnv, me: int, riichi: bool) -> Conditions:
    return Conditions(
        tsumo=True,
        riichi=riichi,
        player_wind=(me - env.oya) % 4,
        round_wind=env.round_wind,
    )


def _tsumo_result(env: RiichiEnv, me: int, tiles13: list[int], win_tile: int, riichi: bool):
    """手牌13枚 `tiles13` に `win_tile` をツモったときの、和了の計算の結果。偶然役（海底・嶺上など）は数えない。"""
    return HandEvaluator(sorted(tiles13), list(env.melds[me])).calc(
        win_tile, list(env.dora_indicators), _conditions(env, me, riichi), None, env.rule
    )


def _result_class(env: RiichiEnv, me: int, res) -> int:
    """和了の計算の結果 `res` の区分。和了れない形なら −1。"""
    if not res.is_win:
        return -1
    return point_class(tsumo_total(res, me == env.oya), me == env.oya)


def _tsumo_class(env: RiichiEnv, me: int, tiles13: list[int], win_tile: int, riichi: bool) -> int:
    """手牌13枚 `tiles13` に `win_tile` をツモったときの区分。和了れない形なら −1。"""
    return _result_class(env, me, _tsumo_result(env, me, tiles13, win_tile, riichi))


def win_forms(yaku: list[int], yaku_han: list[int]) -> tuple[int, ...]:
    """和了の役の番号 `yaku` と、役ごとの翻 `yaku_han` から、和了の形の印（`FORM_NAMES` の番号）を出す。"""
    forms = [i for i, y in enumerate(FORM_YAKU) if y in yaku]
    dora = sum(h for y, h in zip(yaku, yaku_han) if y in DORA_YAKU)
    forms += [len(FORM_YAKU) + i for i, n in enumerate(DORA_STEPS) if dora >= n]
    return tuple(forms)


def _seen_counts(env: RiichiEnv, me: int) -> list[int]:
    """自分から見えている牌の、番号ごとの印（自分の手牌、全員の捨て牌、全員の副露、ドラ表示牌）。"""
    seen = [0] * 136
    tiles = list(env.hands[me]) + list(env.dora_indicators)
    for s in range(4):
        tiles += list(env.discards[s])
        for m in env.melds[s]:
            tiles += list(m.tiles)
    for t in tiles:
        seen[t] = 1
    return seen


def reach(env: RiichiEnv, me: int, tiles13: list[int], wall_left: int) -> tuple[int, int]:
    """いまのテンパイ（手牌13枚）で、どれかの待ちをツモったときに届く、いちばん上の区分を、2通り：リーチしない
    場合と、リーチ込みの場合（リーチ済みか、門前でリーチできるなら、リーチした場合）。

    まだ見えていない牌だけを、1枚ずつ数える（赤5も）。和了れる待ちがなければ −1。リーチ済みなら、2つは同じ。
    リーチできないなら、リーチ込みは、リーチしない場合と同じ。"""
    declared = bool(env.riichi_declared[me])
    can = declared or (_menzen(env, me) and wall_left >= 4 and env.scores()[me] >= 1000)
    seen = _seen_counts(env, me)
    dama = with_riichi = -1
    for kind in HandEvaluator(sorted(tiles13), list(env.melds[me])).get_waits():
        for tile in range(kind * 4, kind * 4 + 4):
            if not seen[tile]:
                if not declared:
                    dama = max(dama, _tsumo_class(env, me, tiles13, tile, False))
                if can:
                    with_riichi = max(with_riichi, _tsumo_class(env, me, tiles13, tile, True))
    return (with_riichi, with_riichi) if declared else (dama, with_riichi if can else dama)


def best_reach(env: RiichiEnv, me: int, tiles13: list[int], wall_left: int) -> int:
    """いまのテンパイ（手牌13枚）で、どれかの待ちをツモったときに届く、いちばん上の区分（`reach` の、リーチ込み）。

    条件のないリーチと、空振りは、これで決める。"""
    return reach(env, me, tiles13, wall_left)[1]


# 候補の入力の、「この候補を選んだあとがテンパイ」の印の位置（本体の inputs.rs の state のまとまりの4つ目）
TENPAI_AT = next(s for name, s, _ in LAYOUT["cand"]["groups"] if name == "state") + 3


def reach_marks(env: RiichiEnv, me: int, scene: Scene, info: dict, wall_left: int) -> np.ndarray:
    """候補ごとの、届く区分（候補の数, 2）：その候補を選んだあとの形のままで届く区分と、リーチ込みで届く区分。

    打点評価モデルの入力にする（solo_nets.py）。報酬は「狙いの区分に届くかどうか」で決まる（条件のないリーチは
    −1、届くテンパイの流局は空振り）ので、どの区分まで届くかを、報酬の判定と同じ計算（`reach`）から作って、網に
    見せる。狙いとは比べない（狙いは、別の印で渡している。区分のまま渡せば、届き方の余裕も分かる）。

    - 打牌の候補：1つ目は、リーチしないまま届く区分（そのまま流局したときの、空振りの判定と同じ）。2つ目は、
      リーチ込みで届く区分（まだリーチできるなら、リーチした場合）。
    - リーチの候補：2つとも、リーチした場合の区分（条件のないリーチの判定と同じ）。
    - チー・ポンの候補（鳴いて、1枚切る）：2つとも、鳴いたあとの形で届く区分（鳴いた手は、リーチできない）。
    - テンパイにならない候補と、カン・和了・見送りの候補は、どちらも −1。"""
    out = np.full((scene.n_cands, 2), -1, dtype=np.int8)
    hand = list(env.hands[me])
    called: dict[tuple, RiichiEnv] = {}  # 鳴き方ごとの、鳴いた直後の対局の写し
    for i, kind in enumerate(info["kinds"]):
        if scene.cand[i, TENPAI_AT] <= 0:
            continue
        if int(kind) in (CHI, PON):
            first = info["first"][i]
            key = (int(kind), first.tile, tuple(sorted(first.consume_tiles)))
            if key not in called:
                called[key] = after_call(env, me, first)[0]
            tiles = list(called[key].hands[me])
            tiles.remove(info["second"][i])
            out[i] = reach(called[key], me, tiles, wall_left)[0]
            continue
        if int(kind) not in (DISCARD, RIICHI):
            continue
        tiles13 = list(hand)
        tiles13.remove(info["first"][i].tile if info["second"][i] is None else info["second"][i])
        dama, with_riichi = reach(env, me, tiles13, wall_left)
        out[i] = (with_riichi, with_riichi) if int(kind) == RIICHI else (dama, with_riichi)
    return out


def dama_floor(env: RiichiEnv, me: int, tiles13: list[int]) -> int:
    """いまのテンパイ（手牌13枚）を、リーチせずにツモったときに届く、いちばん下の区分。

    まだ見えていない待ちの牌だけを数える。役がなくて和了れない待ちがあれば −1。待ちがなければ −1。"""
    seen = _seen_counts(env, me)
    return min(
        (
            _tsumo_class(env, me, tiles13, tile, False)
            for kind in HandEvaluator(sorted(tiles13), list(env.melds[me])).get_waits()
            for tile in range(kind * 4, kind * 4 + 4)
            if not seen[tile]
        ),
        default=-1,
    )


def tile_name(tile: int, red: bool = True) -> str:
    """牌の番号を、読める名前にする（5m、赤5m、東 など）。"""
    kind = tile // 4
    if kind >= 27:
        return "東南西北白發中"[kind - 27]
    name = f"{kind % 9 + 1}{'mps'[kind // 9]}"
    return f"赤{name}" if red and tile in (16, 52, 88) else name


def doras_of(start: Start) -> str:
    """出発点のドラの出し方（`DORAS`）。途中の巡目の場面では、写した対局から読む。"""
    if start.scene is None:
        return start.doras
    if not start.scene.dora_indicators:
        return "none"
    return "all" if start.scene.rule.aka_dora else "no_red"


def describe(start: Start) -> str:
    """出発点を、読める1行にする（席、手牌、ドラ表示牌）。"""
    doras = doras_of(start)
    if start.table is not None:  # 卓：4席の手牌を、席の順に並べる
        hands = "／".join(" ".join(tile_name(t, doras == "all") for t in sorted(h)) for h in start.table)
        shown = "ドラなし" if doras == "none" else f"ドラ表示 {tile_name(start.dora, doras == 'all')}"
        wind = "南場 " if start.round_wind else ""
        return f"卓 {wind}{hands} {shown}" + ("（赤なし）" if doras == "no_red" else "")
    if start.scene is None:
        hand, dora = start.hand, start.dora
    else:
        hand, dora = start.scene.hands[start.me], next(iter(start.scene.dora_indicators), None)
    tiles = " ".join(tile_name(t, doras == "all") for t in sorted(hand)) if hand else "（山の番号で決まる）"
    if doras == "none":
        return f"席{start.me} {tiles} ドラなし"
    shown_name = tile_name(dora, doras == "all") if dora is not None else "—"
    return f"席{start.me} {tiles} ドラ表示 {shown_name}" + ("（赤なし）" if doras == "no_red" else "")


def win_shape(tiles: list[int], win_tile: int) -> tuple[int, ...]:
    """和了ったときの手の牌 `tiles`（和了牌と、暗槓の牌も含む）と、和了牌 `win_tile` から、最終形の印を出す。

    牌の種類 k が c 枚あれば、`k * 4 + n − 1`（n＝1〜c）。和了牌の種類 k は、`KINDS * 4 + k`。"""
    counts = [0] * KINDS
    for t in tiles:
        counts[t // 4] += 1
    shape = [k * 4 + n for k, c in enumerate(counts) for n in range(c)]
    return (*shape, KINDS * 4 + win_tile // 4)


def value_low(aim: int) -> float:
    """狙いごとの、結果の値のいちばん下（速度は0、打点は −1）。"""
    return 0.0 if aim == 0 else BREAK_VALUE


def win_value(aim: int, draws_left: int) -> float:
    """狙いを満たして和了ったときの値。`draws_left` は、和了ったあとに残っていた自分のツモの数。"""
    pace = (draws_left + 1) / OWN_DRAWS
    return pace if aim == 0 else FORM_SHARE + (1 - FORM_SHARE) * pace


def _kyoku(env: RiichiEnv) -> tuple:
    return (env.kyoku_idx, env.round_wind, env.oya, env.honba)


def _dummy(env: RiichiEnv, legal):
    """ツモ切りするだけの席の行動：見送れるなら見送る。自分の番なら、ツモった牌を切る。"""
    for a in legal:
        if a.action_type == ActionType.PASS:
            return a
    discards = [a for a in legal if a.action_type == ActionType.DISCARD]
    return next((a for a in discards if a.tile == env.drawn_tile), discards[-1])


def play(env: RiichiEnv, obs: dict, me: int, aim: int, choose: Choose, narrow: Narrow | None = None) -> Trial:
    """配った対局 `env` を、狙い `aim`（`AIMS` の番号）で、最後まで打つ。打牌・リーチ・暗槓は `choose` が選ぶ。

    `choose(scene, allowed, ctx)` は、候補の番号（`allowed` のどれか）を返す。
    `ctx` は、狙い・残りのツモの数・席と、候補を絞っているか（`narrow`。`play_steps` を見よ）を持つ。"""
    return _drive(play_steps(env, obs, me, aim, narrow=narrow), choose)


def _drive(steps: Generator, choose: Choose):
    """`play_steps`・`table_steps` を、`choose` に選ばせながら、最後まで進める。"""
    try:
        ask = next(steps)
        while True:
            ask = steps.send(choose(*ask))
    except StopIteration as done:
        return done.value


class Piles:
    """席ごとの、これから引く牌の並び。教師のみの卓では、だれが鳴いても、ずらさない（教師は、自分に来る牌を
    知ったうえで打つので、鳴きで来る牌が入れ替わると、打てない）。評価モデルが打つ卓では、本物の決まりのまま
    （鳴きがあると、山がずれる）で、この並びは使わない。

    本体の山は1本で、鳴きがあると、引く席がずれる。そこで、鳴きがなければ各席が引く牌を、席ごとの並びに分けて
    おき、だれかが引く前に、その席の並びの先頭の牌を、山の引く位置に置く（`place`）。
    ツモの回数は、本物の決まりのまま（本体が決める）：鳴きで回数が減った席は、並びの最後の牌を引かずに終わり、
    回数が増えた席は、ほかの席が引かなくなった牌を、最後に引く（`settle`）。カンで王牌に回った牌も、並びから外れる。"""

    def __init__(self, env: RiichiEnv):
        live = list(env.wall)[DEAD_WALL:][::-1]  # 引かれる順（山は、並びの最後から引く）
        first = (env.current_player + (env.drawn_tile is not None)) % 4  # 次に引く席
        self.own = [live[(s - first) % 4 :: 4] for s in range(4)]  # 鳴きがなければ、各席が引く牌（引く順）
        self.piles = [list(pile) for pile in self.own]

    def settle(self, env: RiichiEnv, left: list[int]) -> None:
        """席ごとの並びを、残りのツモの数 `left` に合わせる：まだ山にある自分の牌を、先頭から `left` 枚。
        足りない席は、ほかの席が引かなくなった牌（山の奥から）を、最後に足す。"""
        live = list(env.wall)[DEAD_WALL:]
        there = set(live)
        self.piles = [[t for t in own if t in there][:n] for own, n in zip(self.own, left)]
        kept = {t for pile in self.piles for t in pile}
        spare = [t for t in live if t not in kept]
        for pile, n in zip(self.piles, left):
            while len(pile) < n and spare:
                pile.append(spare.pop(0))

    def place(self, env: RiichiEnv, seat: int) -> None:
        """席 `seat` が次に引く牌を、山の引く位置（並びの最後）に置く。"""
        wall = list(env.wall)
        if self.piles[seat] and wall[-1] != self.piles[seat][0]:
            at = wall.index(self.piles[seat][0])
            wall[at], wall[-1] = wall[-1], wall[at]
            env.wall = wall

    def coming(self, seat: int) -> list[int]:
        """席 `seat` に、これから来る牌（引く順）。"""
        return list(self.piles[seat])


@dataclass
class _Seat:
    """打ち手の席1つの、打っている途中の状態。"""

    trial: Trial = field(default_factory=Trial)
    narrow: Narrow | None = None  # 選べる候補の絞り込み（教師の回）
    pending: int | None = None  # リーチの宣言・鳴きの直後に切る牌
    called: bool = False  # `pending` が、鳴きのあとに切る牌か
    over: bool = False  # 試行が終わったか（和了った、制約を破った）。終わった席は、そのあとツモ切りするだけ


def after_call(env: RiichiEnv, me: int, action) -> tuple[RiichiEnv, int]:
    """席 `me` が `action`（チー・ポン）で鳴いた直後（1枚切る前）の対局の写しと、そのあとの自分の残りのツモの数。

    ほかの席は、見送ったものとする。"""
    sim = env.clone()
    acts = {}
    for pid, o in sim.get_observations(list(range(4))).items():
        legal = o.legal_actions()
        if legal:
            passing = next((a for a in legal if a.action_type == ActionType.PASS), None)
            acts[pid] = _same_action(legal, action) if pid == me else passing
    obs = sim.step(acts)
    return sim, int(core.ai_round_progress(obs[me])["remaining_draws"][me])


def _note(trial: Trial, env: RiichiEnv, me: int) -> list[int]:
    """自分のツモ番で、ツモる前の手牌（副露を除いた13枚）を返し、テンパイしていたか・リーチしているか・鳴いた数を
    `trial` に書く。"""
    tiles13 = list(env.hands[me])
    tiles13.remove(env.drawn_tile)
    trial.tenpai = bool(HandEvaluator(sorted(tiles13), list(env.melds[me])).get_waits())
    trial.riichi = bool(env.riichi_declared[me])
    trial.calls = sum(bool(m.opened) for m in env.melds[me])
    return tiles13


def _take_win(trial: Trial, env: RiichiEnv, me: int, aim: int, tiles13: list[int], left: int) -> bool:
    """ツモった和了牌で試行が終わるなら、結果を `trial` に書いて、真を返す（本体には、和了を伝えない）。

    狙いを満たしていれば、和了。満たしていなければ、何もしない（和了るか、和了らずに切るかは、選び手が決める）。"""
    res = _tsumo_result(env, me, tiles13, env.drawn_tile, trial.riichi)
    klass = _result_class(env, me, res)
    if klass < AIM_CLASS[aim] and aim:
        return False
    trial.won, trial.klass, trial.draws_left = True, max(klass, 0), left
    trial.forms = win_forms(list(res.yaku), list(res.yaku_han))
    held = [t for m in env.melds[me] for t in m.tiles]
    trial.shape = win_shape([*tiles13, env.drawn_tile, *held], env.drawn_tile)
    trial.value = win_value(aim, left)
    return True


def _settle_end(trial: Trial, env: RiichiEnv, me: int) -> None:
    """流局した試行：流局で終わったことと、最後の手牌でテンパイしていたかを `trial` に書く。"""
    final = list(env.hands[me])
    trial.drawn = True
    trial.drawn_tenpai = len(final) % 3 == 1 and bool(HandEvaluator(sorted(final), list(env.melds[me])).get_waits())


def _settle_draw(trial: Trial, env: RiichiEnv, me: int, need: int) -> None:
    """流局した打点の狙いの試行：届く形のテンパイで終わっていれば、空振りとして `trial` に書く。"""
    final = list(env.hands[me])
    if len(final) % 3 == 1 and best_reach(env, me, final, 0) >= need:
        trial.miss, trial.value = True, FORM_SHARE


def _blind(env: RiichiEnv, me: int, discard: int, need: int, wall_left: int) -> bool:
    """`discard` を切ってリーチしたテンパイが、まだ見えていないどの待ちをツモっても、狙いの区分に届かないか。"""
    tiles13 = list(env.hands[me])
    tiles13.remove(discard)
    return best_reach(env, me, tiles13, wall_left) < need


def _riichi_breaks(trial: Trial, env: RiichiEnv, me: int, aim: int, discard: int, wall_left: int) -> bool:
    """`discard` を切るリーチが、条件のないリーチかどうかを `trial` に書く。打点の狙いなら、それで試行が終わる
    （届かない形に手を固定した。打った時点で、制約を破った）ので、結果も書いて、真を返す。"""
    trial.blind_riichi = _blind(env, me, discard, AIM_CLASS[aim], wall_left)
    if not (aim and trial.blind_riichi):
        return False
    trial.tenpai = trial.riichi = True
    trial.value = BREAK_VALUE
    return True


def _same_action(legal, wanted):
    """選べる行動 `legal` の中の、`wanted` と同じ行動（種類・牌・使う牌が同じもの）。"""
    return next(
        a
        for a in legal
        if a.action_type == wanted.action_type
        and a.tile == wanted.tile
        and sorted(a.consume_tiles) == sorted(wanted.consume_tiles)
    )


def _scene(env: RiichiEnv, o, me: int, aim: int) -> tuple[Scene, dict]:
    """判断の場面と、候補の行動。打点の狙いなら、候補ごとの届く区分（`reach_marks`）を、場面に付ける。"""
    scene, info = scene_of(env, o)
    if aim:
        scene.reach = reach_marks(env, me, scene, info, int(o.wall_remaining))
    return scene, info


def play_steps(
    env: RiichiEnv, obs: dict, me: int, aim: int, keep_at: int | None = None, narrow: Narrow | None = None
) -> Generator[tuple[Scene, list[int], dict], int, Trial]:
    """`play` の中身。判断の場面ごとに `(scene, allowed, ctx)` を渡して止まり、選んだ候補の番号を受け取って進む。

    たくさんの試行を並べて、判断をまとめて網に通すために使う（solo_learn.py）。最後に `Trial` を返す。
    `narrow(env, me, info, allowed, coming)` があれば、選べる候補を、それが返すものに絞る（教師の回。solo_goal.py）。
    そのときは、`ctx` の `guided` が真になる。"""
    trials = yield from table_steps(env, obs, (me,), aim, {me: narrow} if narrow else None, keep_at)
    return trials[0]


@dataclass
class _Play:
    """打っている途中の局：対局、狙い、鳴きがあるか、各席に来る牌の並び、この手の残りのツモの数。"""

    env: RiichiEnv
    aim: int
    calls: bool
    hold: bool  # 鳴きがあっても、各席に来る牌の並びをずらさないか（教師のみの卓）
    keep_at: int | None  # 途中の場面を写す、判断の番号（打ち手が1席のときだけ）
    piles: Piles
    left: list[int] = field(default_factory=list)  # この手の、席ごとの残りのツモの数（読むまでは空）

    def sync(self, o) -> list[int]:
        """席ごとの残りのツモの数を読み、来る牌の並びを合わせる（1手に1回）。"""
        if not self.left:
            self.left.extend(int(n) for n in core.ai_round_progress(o)["remaining_draws"])
            self.piles.settle(self.env, self.left)
        return self.left

    def ask(self, st: _Seat, pid: int, o, kinds: tuple[int, ...]):
        """席 `pid` の判断の場面を作り、選べる候補（種類が `kinds` のもの。教師の回なら、さらに絞る）を選ばせる。
        選んだ候補の番号と、候補の中身を返す。選ぶものがなければ（候補が見送りだけ）、番号は None。"""
        scene, info = _scene(self.env, o, pid, self.aim)
        allowed = [i for i, k in enumerate(info["kinds"]) if int(k) in kinds]
        if all(int(info["kinds"][i]) == PASS for i in allowed):
            return None, info
        mine = self.sync(o)[pid]
        if st.narrow:
            allowed = st.narrow(self.env, pid, info, allowed, self.piles.coming(pid))
        c = yield scene, allowed, {"aim": self.aim, "draws_left": mine, "me": pid, "guided": st.narrow is not None}
        st.trial.decisions.append(Decision(scene, allowed, c, mine))
        st.trial.n_decisions += 1
        return c, info


def _claim(play: _Play, st: _Seat, pid: int, o, legal, passing):
    """ほかの席の捨て牌に対する、席 `pid` の行動：鳴くか、見送るか（ロンは、しない）。"""
    if not play.calls or st.over:
        return passing
    c, info = yield from play.ask(st, pid, o, CLAIMS)
    if c is None:
        return passing
    if info["second"][c] is not None:  # 鳴いたら、次の番で、選んだ牌を切る
        st.pending, st.called = info["second"][c], True
    return _same_action(legal, info["first"][c])


def _turn(play: _Play, st: _Seat, pid: int, o, legal):
    """自分の番の、席 `pid` の行動。"""
    env, trial = play.env, st.trial
    discards = [a for a in legal if a.action_type == ActionType.DISCARD]
    if st.pending is not None:
        tile, failed = st.pending, st.called and env.drawn_tile is not None
        st.pending, st.called = None, False
        if not failed:  # リーチの宣言・鳴きの直後：選んだ牌を切る
            return next((a for a in discards if a.tile == tile), discards[0])
        # 鳴きが通らなかった（ほかの席のポンが先になった）：ふつうの番として打つ
    if st.over:
        return _dummy(env, legal)
    mine = play.sync(o)[pid]
    tiles13 = _note(trial, env, pid)
    low = any(a.action_type == ActionType.TSUMO for a in legal)
    if low and _take_win(trial, env, pid, play.aim, tiles13, mine):
        st.over = True
        return _dummy(env, legal)
    # ここで `low` が真なら、狙いを満たさない和了牌をツモった：和了るか、和了らずに切るかを、選ばせる
    ankan = any(a.action_type == ActionType.ANKAN for a in legal)
    if env.riichi_declared[pid] and not ankan and not low:  # リーチ後は、選ぶことがなければ、ツモ切りする
        return next((a for a in discards if a.tile == env.drawn_tile), discards[-1])
    if play.keep_at == trial.n_decisions and not env.rinshan_draw_count:
        trial.midpoint = env.clone()  # この場面を、あとで出発点に使えるように写しておく（カンのない場面だけ）
    kinds = (*(TABLE_CHOICES if play.calls else CHOICES), *([TSUMO] if low else []))
    c, info = yield from play.ask(st, pid, o, kinds)
    trial.ankans += int(info["kinds"][c]) == ANKAN
    if int(info["kinds"][c]) == TSUMO:  # 届かない和了を選んだ：制約を破って終わる
        trial.short, trial.value = True, BREAK_VALUE
        st.over = True
        return _dummy(env, legal)
    second = info["second"][c]
    if second is not None:  # リーチ：切る牌を覚える。条件のないリーチかどうかは、ここで決まる
        st.pending = second
        st.over = _riichi_breaks(trial, env, pid, play.aim, second, int(o.wall_remaining))
    return _same_action(legal, info["first"][c])


def table_steps(
    env: RiichiEnv,
    obs: dict,
    seats: tuple[int, ...],
    aim: int,
    narrows: dict[int, Narrow] | None = None,
    keep_at: int | None = None,
    calls: bool = False,
    hold: bool = False,
) -> Generator[tuple[Scene, list[int], dict], int, list[Trial]]:
    """席 `seats` を打ち手にして、その局を最後まで打つ。判断の場面ごとに `(scene, allowed, ctx)` を渡して止まり、
    選んだ候補の番号を受け取って進む。最後に、席ごとの `Trial`（`seats` の順）を返す。

    打ち手でない席は、ツモ切りするだけ。打ち手の席も、試行が終わったら（和了った、制約を破った）、そのあとは
    ツモ切りするだけの席になる（本体には和了を伝えないので、ほかの席は、そのまま続けられる）。
    `calls` が真なら、副露付き一人麻雀：ほかの席の捨て牌を、チー・ポン・大明槓できる（ロンは、ない）。加槓も選べる。
    鳴きがあると、山は、本物の決まりのままずれる。`hold` が真なら（教師のみの卓）、だれが鳴いても、各席に来る牌の
    並びを、ずらさない（`Piles`）。
    `narrows` は、席ごとの、候補の絞り込み（教師の回）。`keep_at` は、打ち手が1席のときだけ使う。"""
    seat = {s: _Seat(narrow=(narrows or {}).get(s)) for s in seats}
    play = _Play(env, aim, calls, hold, keep_at if len(seat) == 1 else None, Piles(env))
    kyoku = _kyoku(env)
    while not env.done() and _kyoku(env) == kyoku and not all(st.over for st in seat.values()):  # その局だけを打つ
        acts = {}
        play.left.clear()
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            if hold:
                play.sync(o)
            st = seat.get(pid)
            passing = next((a for a in legal if a.action_type == ActionType.PASS), None)
            if st is None or (st.over and st.pending is None):
                acts[pid] = _dummy(env, legal)
            elif passing is not None:
                acts[pid] = yield from _claim(play, st, pid, o, legal, passing)
            else:
                acts[pid] = yield from _turn(play, st, pid, o, legal)
        if hold:
            play.piles.place(env, (env.current_player + 1) % 4)
        obs = env.step(acts)
    if _kyoku(env) == kyoku:  # その局のまま終わったときだけ、最後の手牌を読める
        for pid, st in seat.items():
            if not st.over:
                _settle_end(st.trial, env, pid)
                if aim:
                    _settle_draw(st.trial, env, pid, AIM_CLASS[aim])
    return [st.trial for st in seat.values()]


def run(
    start: Start,
    wall_seed: int,
    aim: int,
    choose: Choose,
    rule: GameRule | None = None,
    narrow: Narrow | None = None,
) -> Trial:
    """出発点 `start` を、山の番号 `wall_seed`、狙い `aim` で、1回打つ。"""
    env, obs = deal(start, wall_seed, rule)
    return play(env, obs, start.me, aim, choose, narrow)


def table_of(wall_seed: int, base: Start | None = None) -> Start:
    """山の番号 `wall_seed` で配られた4席の手牌とドラ表示牌を、卓の出発点にする（同じ4つの手を、山を変えて打つ）。

    `base`（1席の手牌を指定した出発点。偏らせた手など）を渡すと、その席は、その手牌になる。"""
    base = base or Start()
    env, _ = deal(base, wall_seed)
    hands = [list(h) for h in env.hands]
    first = hands[env.current_player]  # 親は、最初のツモを足した14枚を持っている
    fixed = set(base.hand or ()) if env.current_player == base.me else set()
    first.remove(env.drawn_tile if env.drawn_tile not in fixed else next(t for t in first if t not in fixed))
    table = tuple(tuple(sorted(h)) for h in hands)
    return Start(me=base.me, dora=env.dora_indicators[0], kind=base.kind, table=table, round_wind=base.round_wind)


SEAT_NAMES = ("東", "南", "西", "北")  # 席の名前（親から順）


def fixed_table(name: str, round_wind: int, dora: str, hands: tuple[str, str, str, str]) -> Start:
    """牌の名前で書いた4席の手牌（親から順）とドラ表示牌を、卓の出発点にする。

    手牌は、色ごとに「m14689 p0588 s4489 z1」のように書く（m＝萬子、p＝筒子、s＝索子、z＝字牌で 1〜7 が
    東南西北白發中。0 は赤5）。同じ種類の牌は、卓の中で、番号の違う牌を順に割り当てる（赤でない5は、赤の番号を
    避ける）。"""
    used: dict[int, int] = {}

    def take(suit: str, digit: str) -> int:
        if digit == "0":
            kind = "mps".index(suit) * 9 + 4
            if used.get(-kind - 1):
                raise ValueError(f"{name}：赤5{suit} が2枚ある")
            used[-kind - 1] = 1
            return kind * 4
        kind = 27 + int(digit) - 1 if suit == "z" else "mps".index(suit) * 9 + int(digit) - 1
        first = 1 if suit != "z" and digit == "5" else 0  # 赤でない5は、赤の番号（種類の1枚目）を使わない
        n = used.get(kind, 0)
        if first + n > 3:
            raise ValueError(f"{name}：{digit}{suit} が多すぎる")
        used[kind] = n + 1
        return kind * 4 + first + n

    def parse(text: str) -> tuple[int, ...]:
        tiles = [take(part[0], d) for part in text.split() for d in part[1:]]
        if len(tiles) != 13:
            raise ValueError(f"{name}：手牌が13枚でない（{text}）")
        return tuple(sorted(tiles))

    table = tuple(parse(h) for h in hands)
    return Start(dora=take(dora[0], dora[1]), table=table, round_wind=round_wind, name=name)


# 確かめの卓（2026-11-23 に決めた。山だけを変えて打つ）。席ごとに、試すことがある：
# 東場（ドラ2索）：手組を測る。東＝一気通貫と三色、南＝南ポンの速攻と筒子の混一色、西＝鳴いて2000点とリーチ、
#   北＝国士・索子の染め・七対子
# 南場（ドラ9索）：和了が近い所からの押しを測る。東＝リーチで4000オールか鳴いて2900点か、南＝ダブ南の速攻・対々和・
#   七対子、西＝清一色と門前の断幺九、北＝發ポンの1000点か門前か
CHECK_TABLES = (
    fixed_table(
        "東場",
        0,
        "s1",
        ("m14689 p088 s4489 z1", "p125799 m3 s27 z2253", "m23567 p3466 s257 z5", "s13699 m9 p12 z33467"),
    ),
    fixed_table(
        "南場", 1, "s8", ("m347 p3778 s79 z1114", "m2778 p116 s459 z225", "m244456899 p40 s46", "m123 p2399 s567 z663")
    ),
)


def run_table(
    start: Start, wall_seed: int, aim: int, choose: Choose, narrows: dict[int, Narrow] | None = None
) -> list[Trial]:
    """卓の出発点 `start` を、山の番号 `wall_seed`、狙い `aim` で、4席とも打ち手にして、1回打つ（副露付き一人麻雀）。

    `narrows`（席ごとの教師）を渡すと、教師のみの卓になり、だれが鳴いても、各席に来る牌の並びをずらさない。"""
    env, obs = deal(start, wall_seed)
    steps = table_steps(env, obs, (0, 1, 2, 3), aim, narrows, calls=True, hold=narrows is not None)
    return _drive(steps, choose)
