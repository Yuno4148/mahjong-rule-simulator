"""読みのモデル（相手の読み・手の進行の読み）の、正解の作り方と学ばせ方。

対局の記録（`RUN/records/`）を再生し、判断の場面ごとに、入力（`inputs.Scene`）と正解を作る。正解は、本体の
`ai_truth`（見えない情報を読む。正解を作るときだけ呼ぶ）と、その局のこの後の実際から作る。

- 相手の読みのモデル（4つの席すべての判断の場面）：
  - テンパイまでの遠さ（相手の本当の向聴数：テンパイ・一向聴・二向聴以上）
  - 待ち（いま、その牌を切ったら、その相手にロンされるか）
  - ロンされたときの点数の段（ロンできる牌だけ。自分がツモった後の場面は一発を含め、他家が捨てた後の場面は含めない）
  - ツモられたときの点数の段（その相手が、同じ局のこの後に、実際にツモでアガったときの実際の点数の段。
    ツモでアガらなかった相手は学ばない）
  - 手の中の濃淡（相手3人の手牌の、種類ごとの枚数と「それ以外」）
  - その相手の、同じ局のこの後の最初の打牌で起きたこと（2つ。どちらも、牌譜に残る出来事そのもの）：
    向聴数を増やしたか。当たりうる形の数が3人全員に対して0の牌を切ったか（その相手の手に、そういう牌と
    そうでない牌の両方があったときだけ学ぶ）。リーチしている相手と、同じ局に次の打牌がない相手は学ばない。
    「降りた」という解釈は付けない（利用者の指摘：解釈は、こちらが作った答えになる）
- 手の進行の読み（モデルで打った席の、選んだ候補だけ。確率どおりに選んだ対局の記録だけを使う）：
  テンパイまでの進み、鳴く回数、リーチするか、最初のテンパイの形、局の終わり方（流局のときのテンパイは、
  本体が流局で判定した値 `draw_log`）、この後に向聴数を増やす打牌をしたか、アガった巡目、アガった
  ときの点数の段（本体の `win_log` の実際の点数の動きを、条件計算機の一覧に当てた段。一覧に当たらない
  ダブロンの2人目などは、正解の計算の値）、アガったときの役（`win_log`。アガった場面だけ学ぶ）。

確かめ（`evaluate_reads`）は、確かめ用の対局で、出力ごとに、予測した確率を10に区切り、区切りごとの予測の平均と
記録の実際の割合を並べる（当たり具合）。読みの基準は、記録の実際である。

あわせて、高い手が要る局の始まりを集める（`high_starts`）：記録の局の始まりの点数状況と席の組で、条件計算機の
一覧で、その席がその局にアガって順位を1つでも上げられ、それに満貫以上が要る（満貫未満のアガリでは、どの相手から
のロン・ツモでも順位が上がらない）もの。学習の対局の一部を、ここから始める（learn.py）。

データは、`RUN/reads/`（環境変数 MJ_READS_DIR があればそこ）に、対局ごとに1つずつ置く（pickle と、小さな控え）。
前に取り出した対局は、たどり直さない（新しく増えた対局だけを、記録からたどる）。学ばせるときは、
`reads_games_per_shard` 対局ずつのまとまりにして読む。学習用と確かめ用は、対局の単位で分ける。

    python -m riichienv.ai.reads --run RUN [--resume] [--max-games N] [設定 --名前 値]
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from riichienv import ActionType, GameRule
from riichienv import _riichienv as core

from . import memory, nets
from .agent import Brain
from .analysis import GAME_MODES
from .checkpoint import resolve_device, save_cpu
from .config import AiConfig, add_config_arguments, config_from_args
from .inputs import PASS, RIICHI, Scene, batch, fill, scene_of
from .payoff import game_length
from .record import read_records, replay

WINS = (ActionType.TSUMO, ActionType.RON)
CALLS = (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN)
DATA_VERSION = 5
NOT_YAKU = frozenset({31, 32, 33, 34})  # 本体の役の番号のうち、役でないもの：ドラ・赤ドラ・裏ドラ・抜きドラ（yaku.rs）


def _key(a) -> tuple:
    return (int(a.action_type), a.tile, tuple(sorted(a.consume_tiles)))


def _kind(a) -> tuple:
    return (int(a.action_type), None if a.tile is None else a.tile // 4)


def _u8(b) -> np.ndarray:
    return np.frombuffer(b, np.uint8)


def _i16(b) -> np.ndarray:
    return np.frombuffer(b, "<i2")


@dataclass
class Truth:
    """1つの歩の、本体の `ai_truth`（席ごと）。

    `full` が偽で作ったもの（軽い正解）は、ロンとツモの正解（`ron`・`ron_tier`・`ron_tier_no_ippatsu`・
    `tsumo_tier`）を数えず、None にする（使えば落ちる）。向聴数・手牌・安全な牌の数・山は、どちらでも同じ。"""

    shanten: np.ndarray  # (4,)
    hand: np.ndarray  # (4, 34)
    ron: np.ndarray | None  # (4, 34) bool
    ron_tier: np.ndarray | None  # (4, 34)
    ron_tier_no_ippatsu: np.ndarray | None  # (4, 34)
    tsumo_tier: np.ndarray | None  # (4, 34)
    wall: np.ndarray  # (34,)
    safe: np.ndarray  # (4,)
    unsafe: np.ndarray  # (4,)

    @classmethod
    def of(cls, env, full: bool = True) -> Truth:
        d = env.ai_truth(full)
        tiers = lambda key: _i16(d[key]).reshape(4, 34) if full else None  # noqa: E731
        return cls(
            np.array(d["shanten"]),
            _u8(d["hand_counts"]).reshape(4, 34),
            _u8(d["ron"]).reshape(4, 34) > 0 if full else None,
            tiers("ron_tier"),
            tiers("ron_tier_no_ippatsu"),
            tiers("tsumo_tier"),
            _u8(d["wall_counts"]),
            np.array(d["safe_tiles"]),
            np.array(d["unsafe_tiles"]),
        )


def _end_kind(events: list[dict], seat: int, tenpai_at_end: bool) -> int:
    """局の終わり方（nets.END_KINDS の並び）。`tenpai_at_end` は、局の最後の歩でテンパイだったか。"""
    horas = [e for e in events if e["type"] == "hora"]
    if horas:
        for e in horas:
            if e["actor"] == seat:
                return 0 if e.get("tsumo") else 1
        if any(e["target"] == seat and e["actor"] != seat for e in horas):
            return 4
        return 5 if horas[0].get("tsumo") else 6
    draws = [e for e in events if e["type"] == "ryukyoku"]
    if draws and draws[0].get("reason") in ("exhaustive_draw", "nagashimangan"):
        return 2 if tenpai_at_end else 3
    return 7


@dataclass
class Point:
    """再生の1歩：判断する席、渡した行動、その時の正解。`scenes` は、データに使う席の場面と候補だけ。"""

    index: int
    deciders: list[int]
    actions: dict[int, object]
    truth: Truth
    kyoku: int
    scenes: dict
    wins: dict = None  # この歩でアガった席 → (役の番号, 席ごとの点数の動き)（本体の win_log の増えた分）
    situation: tuple = ()  # この歩の前の点数状況：(持ち点4つ, 親, 場風, 本場, 供託)
    draw: tuple | None = None  # この歩で流局したときの、本体が判定したテンパイ（4席の真偽）


def _deciders(st, pending: set[int]) -> list[int]:
    """その歩で判断する席（選べる行動が2つ以上で、鳴き・リーチの後の打牌でない席。アガれる場面も、アガるか
    見送るかを行動を選ぶモデルが決めるので、判断の場面に入る）。"""
    out = []
    for pid, act in st.actions.items():
        legal = st.obs[pid].legal_actions()
        if len(legal) <= 1:
            continue
        if pid in pending and act.action_type == ActionType.DISCARD:
            pending.discard(pid)
            continue
        out.append(pid)
        if act.action_type in (ActionType.RIICHI, ActionType.CHI, ActionType.PON):
            pending.add(pid)
    return out


def _new_wins(env, seen: int) -> dict[int, tuple[list[int], list[int]]]:
    """本体の win_log の、`seen` 件目より後（席 → (役の番号, 席ごとの点数の動き)）。"""
    return {int(seat): ([int(y) for y in yaku], [int(d) for d in deltas]) for seat, yaku, deltas in env.win_log[seen:]}


def _replay_points(record: dict) -> tuple[list[Point], list[list[dict]], dict, list[dict]]:
    """記録を再生して、歩ごとの判断する席と正解、局ごとの本体の記録、打牌ごとの安全（切った席の下家・対面・
    上家のそれぞれに安全か）、局の始まりの点数状況（本体の reset の引数）を返す。

    正解は、全部の歩で軽い正解（ロンとツモの正解を数えないもの）にする。ロンとツモの正解が要る歩だけ、
    `_fill_scenes` の2回目の再生で、全部の正解に置き換える。"""
    points: list[Point] = []
    kyoku_events: list[list[dict]] = []
    starts_at: list[dict] = []
    safe: dict[tuple[int, int, int], tuple[bool, bool, bool]] = {}
    kyoku, pos, env = -1, 0, None
    log: list[dict] = []  # 本体の記録（mjai_log）。歩ごとに、増えた分だけを足す（再生の途中で本体は reset しない）
    starts: list[int] = []  # log の中の、局の始まり（start_kyoku）の位置
    pending: set[int] = set()
    seen_wins = seen_draws = 0
    for st in replay(record):
        env = st.env
        if len(env.win_log) > seen_wins and points:  # 前の歩でアガった
            points[-1].wins = _new_wins(env, seen_wins)
            seen_wins = len(env.win_log)
        if len(env.draw_log) > seen_draws and points:  # 前の歩で流局した
            points[-1].draw = tuple(bool(v) for v in env.draw_log[-1])
            seen_draws = len(env.draw_log)
        new = env.mjai_log_from(len(log))
        starts += [len(log) + i for i, e in enumerate(new) if e["type"] == "start_kyoku"]
        log += new
        if len(starts) - 1 != kyoku:
            if kyoku >= 0:
                kyoku_events.append(log[pos : starts[-1]])
            kyoku = len(starts) - 1
            pos = starts[-1]
            starts_at.append(
                {
                    "oya": int(env.oya),
                    "round_wind": int(env.round_wind),
                    "scores": [int(v) for v in env.scores()],
                    "honba": int(env.honba),
                    "kyotaku": int(env.riichi_sticks),
                }
            )
        o = next(iter(st.obs.values()), None)
        if o is not None:
            nth = [0, 0, 0, 0]
            for r in o.river:
                seat, danger = r[0], r[4]
                safe[(kyoku, seat, nth[seat])] = tuple(not any(c) for c in danger)  # 下家・対面・上家
                nth[seat] += 1
        situation = (
            tuple(int(v) for v in env.scores()),
            int(env.oya),
            int(env.round_wind),
            int(env.honba),
            int(env.riichi_sticks),
        )
        points.append(
            Point(
                st.index,
                _deciders(st, pending),
                dict(st.actions),
                Truth.of(env, full=False),
                kyoku,
                {},
                {},
                situation,
            )
        )
    if env is not None:
        kyoku_events.append(log[pos:] + env.mjai_log_from(len(log)))
        if len(env.win_log) > seen_wins and points:
            points[-1].wins = _new_wins(env, seen_wins)
        if len(env.draw_log) > seen_draws and points:
            points[-1].draw = tuple(bool(v) for v in env.draw_log[-1])
    return points, kyoku_events, safe, starts_at


def high_starts(record: dict, starts_at: list[dict]) -> list[dict]:
    """記録の局の始まりのうち、高い手が要るもの（席ごと）：その席がその局にアガって順位を1つでも上げられ、
    満貫未満のアガリ（どの相手からのロンでも、ツモでも）では順位が上がらないもの。"""
    rule = GameRule.preset(record["rule"])
    length = GAME_MODES[game_length(record["game_mode"])]
    out = []
    for start in starts_at:
        c = core.ai_conditions(
            start["scores"], start["oya"], start["round_wind"], start["honba"], start["kyotaku"], length, rule
        )
        cols = {n: i for i, n in enumerate(c["columns"])}
        t = np.frombuffer(c["table"], "<i4").reshape(c["rows"], len(cols))
        for seat in range(4):
            now = int(c["current_ranks"][seat])
            if now == 1:
                continue
            mine = t[np.isin(t[:, cols["kind"]], (0, 1)) & (t[:, cols["winner"]] == seat)]  # 0＝ロン、1＝ツモ
            up = mine[:, cols[f"rank{seat}"]] < now
            mangan = mine[:, cols["fu"]] == 0  # 満貫以上の段は、符を持たない
            if up.any() and not (up & ~mangan).any():
                out.append({"game_mode": record["game_mode"], "seat": seat, "start": start})
    return out


def _fill_scenes(
    record: dict, points: list[Point], want: set[tuple[int, int]], full_at: set[int], draw_max_shanten
) -> None:
    """もう一度再生して、データに使う（歩, 席）の場面と候補だけを作る。歩 `full_at` では、正解を、ロンと
    ツモの正解まで数えた全部の正解に置き換える。"""
    for i, st in enumerate(replay(record)):
        if i in full_at:
            points[i].truth = Truth.of(st.env)
        for pid in points[i].deciders:
            if (i, pid) in want:
                points[i].scenes[pid] = scene_of(st.env, st.obs[pid], draw_max_shanten)


def _full_truth_steps(points: list[Point], discards, picked: set[tuple[int, int]]) -> set[int]:
    """ロンとツモの正解（全部の正解）が要る歩。

    - データに選んだ場面の歩（相手の読み：待ち・ロンの点数の段）。
    - アガリの行動（ツモ・ロン）を渡した歩と、その1つ前の歩（アガリの点数の段が一覧に当たらないときの、
      ロンの段とツモの段）。
    - どの席でも、テンパイになる打牌をした歩の次の歩（手の進行の読み：待ちの数と良い形）。"""
    out = {i for i, _ in picked}
    for i, p in enumerate(points):
        if any(a.action_type in WINS for a in p.actions.values()):
            out.update(j for j in (i - 1, i) if j >= 0)
    for seat_discards in discards.values():
        out.update(step + 1 for step, _, after in seat_discards if after == 0 and step + 1 < len(points))
    return out


def _next_discards(points: list[Point]) -> dict[int, list[tuple[int, int, int]]]:
    """席ごとの打牌：(歩の番号, 打牌の前の向聴数（14枚）, 切った後の向聴数)。"""
    out: dict[int, list] = {s: [] for s in range(4)}
    for i, p in enumerate(points):
        for s, a in p.actions.items():
            # 切った後の向聴数は、同じ局の次の歩から取る（局の最後の打牌は、次の歩が次の局の配牌なので入れない）
            if a.action_type == ActionType.DISCARD and i + 1 < len(points) and points[i + 1].kyoku == p.kyoku:
                out[s].append((i, int(p.truth.shanten[s]), int(points[i + 1].truth.shanten[s])))
    return out


def _chosen(info: dict, act, later) -> int | None:
    """記録の行動（と、そのあとに切った牌 `later`）にあたる候補の番号。"""
    first, second = info["first"], info["second"]
    kinds = list(info["kinds"])
    for i, f in enumerate(first):
        if _key(f) == _key(act) and (second[i] is None or later is None or second[i] // 4 == later // 4):
            if kinds[i] == RIICHI and later is None:
                continue
            return i
    for i, f in enumerate(first):
        if _kind(f) == _kind(act) and (second[i] is None or later is None or second[i] // 4 == later // 4):
            return i
    return None


def game_samples(record: dict, opp_cap: int, prog_cap: int, rng: np.random.Generator, draw_max_shanten=None):
    """記録1件から、相手の読みと手の進行の読みのデータを作る。場面は、使うものだけを作る。"""
    points, kyoku_events, safe, starts_at = _replay_points(record)
    discards = _next_discards(points)
    seats_of = {k["step"]: k["seats"] for k in record["kyokus"]}
    kyoku_starts = sorted(seats_of)
    kinds = [seats_of[max(k for k in kyoku_starts if k <= p.index)] for p in points]
    kyoku_last: dict[int, int] = {}
    for i, p in enumerate(points):
        kyoku_last[p.kyoku] = i

    def sample(items, cap):
        if not items:
            return set()
        return {tuple(x) for x in rng.permutation(np.array(items, dtype=np.int64))[:cap].tolist()}

    every = [(i, s) for i, p in enumerate(points) for s in p.deciders]
    opp_pick = sample(every, opp_cap)
    # 手の進行の読みのモデルは、モデルで打った席だけ（今の循環の牌譜に機械の席はない。古い牌譜のための条件）
    prog_pick = sample([(i, s) for i, s in every if kinds[i][s] != "machine"], prog_cap)
    picked = opp_pick | prog_pick
    _fill_scenes(record, points, picked, _full_truth_steps(points, discards, picked), draw_max_shanten)
    opp_out, prog_out = [], []
    tsumo_wins = _tsumo_wins(record, points)
    for i, p in enumerate(points):
        events = kyoku_events[p.kyoku] if p.kyoku < len(kyoku_events) else []
        for me, (scene, info) in p.scenes.items():
            if (i, me) in opp_pick:
                opp_out.append(_opp_sample(scene, p, points, discards, safe, me, i, tsumo_wins.get(p.kyoku)))
            if (i, me) in prog_pick:
                s = _prog_sample(scene, info, p, points, discards, safe, me, i, kyoku_last[p.kyoku], events, record)
                if s is not None:
                    prog_out.append(s)
    return opp_out, prog_out, high_starts(record, starts_at)


def _nth(discards, points, seat: int, step: int) -> int:
    """席 `seat` の、歩 `step` の打牌が、その局の何枚目の打牌か（0から）。"""
    kyoku = points[step].kyoku
    return sum(1 for d in discards[seat] if d[0] < step and points[d[0]].kyoku == kyoku)


def _actual_tier(record: dict, q: Point, me: int, tsumo: bool, deltas: list[int]) -> int | None:
    """アガリの実際の点数の動き `deltas` が、アガった歩の前の点数状況の一覧（条件計算機）のどの段にあたるか。

    その歩で最初にアガった席は、その場面の本場と供託の一覧に当てる。ダブロンの2人目以降は、本体が本場も
    供託も渡さないので、本場なし・供託なしの一覧に当てる。当たる行がなければ None（包など）。"""
    scores, oya, round_wind, honba, sticks = q.situation
    if q.wins and next(iter(q.wins)) != me:  # 2人目以降（q.wins の並びは、本体がアガリを処理した順）
        honba, sticks = 0, 0
    length = GAME_MODES[game_length(record["game_mode"])]
    c = core.ai_conditions(list(scores), oya, round_wind, honba, sticks, length, GameRule.preset(record["rule"]))
    cols = {n: j for j, n in enumerate(c["columns"])}
    t = np.frombuffer(c["table"], "<i4").reshape(c["rows"], len(cols))
    hit = (t[:, cols["kind"]] == int(tsumo)) & (t[:, cols["winner"]] == me)
    for s in range(4):
        hit &= t[:, cols[f"delta{s}"]] == deltas[s]
    rows = np.flatnonzero(hit)
    return int(t[rows[0], cols["tier"]]) if len(rows) else None


def _tsumo_wins(record: dict, points: list[Point]) -> dict[int, tuple[int, int]]:
    """局ごとの、実際のツモのアガリ：局の番号 → (アガった席, 実際の点数の段)。段が決まらないものは入れない。

    段が一覧に当たらないときは、アガリの1つ前の歩の全部の正解を使うので、`points` は `_fill_scenes` を通した
    もの（`game_samples` の中）で呼ぶ。"""
    out = {}
    for i, q in enumerate(points):
        for seat, (_, deltas) in (q.wins or {}).items():
            a = q.actions.get(seat)
            if a is None or a.action_type != ActionType.TSUMO:
                continue
            tier = _actual_tier(record, q, seat, True, deltas)
            if tier is None and a.tile is not None and i > 0:  # 一覧に当たらないとき（包など）は、正解の計算の値
                t = int(points[i - 1].truth.tsumo_tier[seat, a.tile // 4])
                tier = t if t >= 0 else None
            if tier is not None:
                out[q.kyoku] = (seat, tier)
    return out


def _opp_sample(scene, p: Point, points, discards, safe, me: int, i: int, tsumo_win) -> dict:
    tr = p.truth
    own_turn = not (scene.cand_kinds == PASS).any()
    opps = [(me + o) % 4 for o in (1, 2, 3)]
    tenpai = np.array([min(max(int(tr.shanten[o]), 0), 2) for o in opps])
    wait = np.stack([tr.ron[o] for o in opps])
    tiers = tr.ron_tier if own_turn else tr.ron_tier_no_ippatsu
    ron_tier = np.stack([np.where(tr.ron[o], np.minimum(tiers[o], nets.TIERS - 1), -1) for o in opps])
    # ツモられたときの点数：その相手が、この局のこの後に実際にツモでアガったときだけ、実際の点数の段を学ぶ
    tsumo = np.zeros((3, nets.TIERS), np.float32)
    tsumo_mask = np.zeros(3, bool)
    if tsumo_win is not None and tsumo_win[0] in opps:
        j = opps.index(tsumo_win[0])
        tsumo[j, min(tsumo_win[1], nets.TIERS - 1)] = 1.0
        tsumo_mask[j] = True
    unseen = np.round(scene.kinds[:, 36].astype(np.float32) * 4).astype(np.int64)
    dens = np.zeros((34, 4), np.float32)
    for j, o in enumerate(opps):
        dens[:, j] = tr.hand[o]
    dens[:, 3] = np.maximum(unseen - dens[:, :3].sum(1), 0)
    push = np.zeros((3, 2), np.float32)
    push_mask = np.zeros((3, 2), bool)
    for j, o in enumerate(opps):
        if bool(scene.players[j + 1, 10] > 0.5):  # リーチしている
            continue
        nxt = next((d for d in discards[o] if d[0] >= i and points[d[0]].kyoku == p.kyoku), None)  # 同じ局の次の打牌
        if nxt is None:
            continue
        step, before, after = nxt
        q = points[step]
        push[j, 0] = float(after > before)  # 向聴数を増やしたか
        push_mask[j, 0] = True
        known = safe.get((q.kyoku, o, _nth(discards, points, o, step)))
        if known is not None and q.truth.safe[o] > 0 and q.truth.unsafe[o] > 0:
            push[j, 1] = float(all(known))  # 当たりうる形の数が3人全員に対して0の牌を切ったか
            push_mask[j, 1] = True
    return {
        "scene": _half(scene),
        "tenpai": tenpai,
        "wait": wait,
        "ron_tier": ron_tier,
        "tsumo": tsumo,
        "tsumo_mask": tsumo_mask,
        "density": dens,
        "push": push,
        "push_mask": push_mask,
    }


def _prog_sample(scene, info, p: Point, points, discards, safe, me, i, last, events, record) -> dict | None:
    act = p.actions[me]
    later = None
    if act.action_type in (ActionType.RIICHI, ActionType.CHI, ActionType.PON):
        for q in points[i + 1 : last + 1]:
            a = q.actions.get(me)
            if a is not None and a.action_type == ActionType.DISCARD:
                later = a.tile
                break
    extra = record.get("extra", {}).get(f"{p.index}:{me}", {})
    c = extra.get("cand")  # 対局のときに選んだ候補の番号（記録にあれば、それを使う）
    if c is None or not 0 <= c < len(info["first"]) or _kind(info["first"][c]) != _kind(act):
        c = _chosen(info, act, later)
    if c is None:
        return None
    mine = [d for d in discards[me] if i <= d[0] <= last]
    tenpai_turn = next((n for n, d in enumerate(mine) if d[2] == 0), None)
    calls = sum(1 for q in points[i : last + 1] if (a := q.actions.get(me)) is not None and a.action_type in CALLS)
    riichi = bool(scene.players[0, 10] > 0.5) or any(
        (a := q.actions.get(me)) is not None and a.action_type == ActionType.RIICHI for q in points[i : last + 1]
    )
    drawn = points[last].draw  # 流局のときのテンパイは、本体が流局で判定した値（なければ、最後の歩の向聴数）
    end = _end_kind(events, me, drawn[me] if drawn else int(points[last].truth.shanten[me]) == 0)
    shanten_up = any(d[2] > d[1] for d in mine)  # この後に、向聴数を増やす打牌をしたか
    win_turn, win_tier = -1, -1
    yaku = np.zeros(nets.YAKU, np.float32)
    won = False
    for n, q in enumerate(points[i : last + 1]):
        a = q.actions.get(me)
        if a is not None and a.action_type in WINS:
            actual = None
            if q.wins and me in q.wins:
                won = True
                won_yaku, deltas = q.wins[me]
                for y in won_yaku:
                    if 0 <= y < nets.YAKU and y not in NOT_YAKU:
                        yaku[y] = 1.0
                actual = _actual_tier(record, q, me, a.action_type == ActionType.TSUMO, deltas)
            win_turn = nets.turn_bin(sum(1 for d in mine if d[0] < i + n))
            k = (a.tile // 4) if a.tile is not None else None
            if actual is not None:  # 記録の実際の点数の段
                win_tier = actual
            elif a.action_type == ActionType.RON and k is not None:
                win_tier = int(q.truth.ron_tier[me, k])
            elif k is not None and i + n - 1 >= 0:
                win_tier = int(points[i + n - 1].truth.tsumo_tier[me, k])
            break
    good, wait_kinds = -1, -1
    if tenpai_turn is not None:
        step = mine[tenpai_turn][0]
        if step + 1 < len(points):
            tr = points[step + 1].truth
            waits = np.flatnonzero(tr.ron[me] | (tr.tsumo_tier[me] >= 0))
            if len(waits):
                good = int(sum(4 - tr.hand[me, k] for k in waits) >= 6)
                wait_kinds = min(len(waits), 3) - 1
    return {
        "scene": _half(scene),
        "chosen": c,
        "p": float(extra.get("p", -1.0)),
        "tenpai_turn": nets.turn_bin(tenpai_turn),
        "calls": min(calls, 3),
        "riichi": float(riichi),
        "good": good,
        "wait_kinds": wait_kinds,
        "end": end,
        "shanten_up": float(shanten_up),
        "win_turn": win_turn,
        "win_tier": min(win_tier, nets.TIERS - 1) if win_tier >= 0 else -1,
        "yaku": yaku,
        "yaku_mask": float(won),
    }


def _half(s: Scene) -> Scene:
    h = lambda a: a.astype(np.float16)  # noqa: E731
    return Scene(h(s.round), h(s.players), h(s.discards), h(s.melds), h(s.kinds), h(s.cand), s.blocks, s.cand_kinds)


def _full(s: Scene) -> Scene:
    f = lambda a: a.astype(np.float32)  # noqa: E731
    return Scene(f(s.round), f(s.players), f(s.discards), f(s.melds), f(s.kinds), f(s.cand), s.blocks, s.cand_kinds)


# ---- データ ----


def record_files(run: str) -> list[str]:
    return sorted(glob.glob(os.path.join(run, "records", "records_*.jsonl.gz")))


def _records(files: list[str], recent: bool):
    if not recent:
        for path in files:
            yield from read_records(path)
        return
    for path in reversed(files):
        yield from reversed(list(read_records(path)))


def _game_files(folder: str, seed: int) -> tuple[str, str]:
    """対局1つぶんのデータの置き場：（場面と正解 .pkl, 小さな控え .json）。"""
    base = os.path.join(folder, "games", f"g_{seed}")
    return base + ".pkl", base + ".json"


def _read_note(data_path: str, note_path: str, key: list) -> dict | None:
    """取り出し済みの対局の控え。データか控えがない、控えが壊れている、取り出し方が違うときは None。"""
    if not (os.path.exists(data_path) and os.path.exists(note_path)):
        return None
    try:
        with open(note_path) as f:
            note = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    return note if note.get("key") == key else None


def _extract_game(rec: dict, folder: str, key: list, cfg: AiConfig, dms) -> dict:
    """対局1つの記録をたどって、場面と正解を作り、対局1つぶんのデータと控えを書く。控えを返す。

    使う場面の選び方と、学習用・確かめ用の分け方は、対局の番号（seed）だけで決まる（どのプロセスで、どの順で
    動かしても同じ）。"""
    seed = rec["seed"]
    data_path, note_path = _game_files(folder, seed)
    val = bool(np.random.default_rng([cfg.reads_seed, seed]).random() < cfg.reads_val_ratio)
    rng = np.random.default_rng([cfg.reads_seed, seed, 1])  # 使う場面の選び方（対局ごとに決まる）
    opp, prog, highs = game_samples(rec, cfg.reads_opp_per_game, cfg.reads_prog_per_game, rng, dms)
    for sample in opp + prog:
        sample["val"] = val
    with open(data_path + ".tmp", "wb") as f:
        pickle.dump({"opp": opp, "prog": prog}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(data_path + ".tmp", data_path)
    note = {"key": key, "val": val, "highs": highs}
    with open(note_path + ".tmp", "w") as f:
        json.dump(note, f)
    os.replace(note_path + ".tmp", note_path)
    return note


def _workers(cfg: AiConfig) -> int:
    if cfg.reads_workers > 0:
        return cfg.reads_workers
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(count or 1, 1)


class _Extractor:
    """まだ取り出していない対局を、`workers` のプロセスに分けて取り出す（プロセスは、最初に要るときに作る）。"""

    def __init__(self, folder: str, key: list, cfg: AiConfig, dms, workers: int, log):
        self.args = (folder, key, cfg, dms)
        self.workers, self.log = workers, log
        self.pool: ProcessPoolExecutor | None = None
        self.count = 0

    def __enter__(self) -> _Extractor:
        return self

    def __exit__(self, *exc) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)

    def run(self, recs: list[dict]) -> dict[int, dict]:
        """対局 `recs` を取り出して、seed → 控え を返す。"""
        if self.workers > 1 and len(recs) > 1:
            if self.pool is None:  # spawn：親の状態（torch・CUDA など）を受け継がない、新しいプロセスで動かす
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            n = len(recs)
            columns = [[a] * n for a in self.args]
            notes = list(self.pool.map(_extract_game, recs, *columns))
        else:
            notes = [_extract_game(rec, *self.args) for rec in recs]
        out = {}
        for rec, note in zip(recs, notes, strict=True):
            out[rec["seed"]] = note
            self.count += 1
            if self.count % 50 == 0:
                self.log(f"読みのデータ：新しく {self.count} 対局をたどった")
        return out


def build_data(run: str, cfg: AiConfig, max_games: int | None = None, recent: bool = False, log=print) -> dict:
    """記録から、相手の読みのモデルと手の進行の読みのモデルのデータを作る。`max_games` は使う対局の数の上限
    （`recent` なら新しい方から）。

    データは、対局ごとに1つずつ置く。前に取り出した対局は、たどり直さない（新しく増えた対局だけを、記録から
    たどる。`reads_workers` のプロセスに分けて並べる）。使わなくなった対局の分は消す。"""
    folder = reads_dir(run)
    os.makedirs(os.path.join(folder, "games"), exist_ok=True)
    for old in glob.glob(os.path.join(folder, "shard_*.pkl")):  # 前の作り（対局をまとめたファイル）の残り
        os.remove(old)
    dms = None if cfg.learn_draw_max_shanten < 0 else cfg.learn_draw_max_shanten
    key = [DATA_VERSION, cfg.reads_opp_per_game, cfg.reads_prog_per_game, dms, cfg.reads_val_ratio, cfg.reads_seed]
    order: list[int] = []
    notes: dict[int, dict] = {}
    todo: list[dict] = []  # まだ取り出していない対局（プロセスの数の4倍たまったら取り出す。記録を全部は持たない）
    workers = _workers(cfg)
    with _Extractor(folder, key, cfg, dms, workers, log) as extractor:
        for rec in _records(record_files(run), recent):
            if max_games is not None and len(order) >= max_games:
                break
            seed = rec["seed"]
            order.append(seed)
            if seed in notes or any(r["seed"] == seed for r in todo):  # 同じ対局が2度出たときは、1度だけ取り出す
                continue
            note = _read_note(*_game_files(folder, seed), key)
            if note is None:  # まだ取り出していない対局：記録をたどって、場面と正解を作る
                todo.append(rec)
                if len(todo) >= workers * 4:
                    notes.update(extractor.run(todo))
                    todo = []
            else:
                notes[seed] = note
        notes.update(extractor.run(todo))
    fresh = extractor.count
    val_games = sum(int(notes[seed]["val"]) for seed in order)
    found = [h for seed in order for h in notes[seed]["highs"]]
    keep = {os.path.basename(path) for seed in order for path in _game_files(folder, seed)}
    for path in glob.glob(os.path.join(folder, "games", "g_*")):
        if os.path.basename(path) not in keep:
            os.remove(path)
    tmp = high_starts_path(run) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(found, f)
    os.replace(tmp, high_starts_path(run))
    meta = {
        "version": DATA_VERSION,
        "games": len(order),
        "new_games": fresh,
        "recent": recent,
        "shards": -(-len(order) // cfg.reads_games_per_shard),
        "val_games": val_games,
        "high_starts": len(found),
    }
    with open(os.path.join(folder, "meta.json.tmp"), "w") as f:
        json.dump({**meta, "order": order, "per_shard": cfg.reads_games_per_shard}, f)
    os.replace(os.path.join(folder, "meta.json.tmp"), os.path.join(folder, "meta.json"))
    return meta


def high_starts_path(run: str) -> str:
    """高い手が要る局の始まりの一覧（学習の対局の一部を、ここから始める）。"""
    return os.path.join(run, "high_starts.json")


def reads_dir(run: str) -> str:
    """読みのデータの置き場所。環境変数 MJ_READS_DIR があればそこ（Colab の手元のディスクなど）、なければ RUN/reads。"""
    return os.environ.get("MJ_READS_DIR") or os.path.join(run, "reads")


def shards(run: str):
    """データを、`reads_games_per_shard` 対局ずつのまとまりにして、順に渡す（1つのまとまりの中で束を混ぜる）。"""
    folder = reads_dir(run)
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    order, per = meta["order"], meta["per_shard"]
    for i in range(0, len(order), per):
        out = {"opp": [], "prog": [], "games": order[i : i + per]}
        for seed in out["games"]:
            with open(_game_files(folder, seed)[0], "rb") as f:
                game = pickle.load(f)
            out["opp"] += game["opp"]
            out["prog"] += game["prog"]
        yield out


# ---- 損失 ----


def _ce(logits, target, mask=None):
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target.reshape(-1).clamp_min(0), reduction="none"
    )
    m = (target.reshape(-1) >= 0).float() if mask is None else mask.reshape(-1).float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def _bce(logits, target, mask):
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    m = mask.float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def opp_loss(out: dict, y: dict, w: dict) -> tuple[torch.Tensor, dict]:
    """相手の読みの損失（出力ごとに、損失をかけた要素の数で割ってから重みをかける）。"""
    parts = {
        "tenpai": _ce(out["tenpai"], y["tenpai"]),
        "wait": _bce(out["wait"], y["wait"].float(), torch.ones_like(y["wait"])),
        "ron": _ce(out["ron"], y["ron_tier"]),
        "tsumo": (-(y["tsumo"] * torch.log_softmax(out["tsumo"], -1)).sum(-1) * y["tsumo_mask"]).sum()
        / y["tsumo_mask"].sum().clamp_min(1),
        "push": _bce(out["push"], y["push"], y["push_mask"]),
    }
    dens = y["density"]
    total = dens.sum((1, 2)).clamp_min(1.0)
    if w.get("density_after", True):
        p = out["density"] / out["density"].sum(-1, keepdim=True).clamp_min(1e-6)
        parts["density"] = (-(dens * torch.log(p.clamp_min(1e-6))).sum((1, 2)) / total).mean()
    else:
        parts["density"] = (-(dens * torch.log_softmax(out["alloc"], -1)).sum((1, 2)) / total).mean()
    loss = sum(w.get(k, 1.0) * v for k, v in parts.items())
    return loss, {k: float(v.detach()) for k, v in parts.items()}


def prog_loss(out: dict, y: dict, c: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """手の進行の読みの損失（選んだ候補だけ）。"""
    pick = lambda v: _pick(v, c)  # noqa: E731
    parts = {
        "tenpai_turn": _ce(pick(out["tenpai_turn"]), y["tenpai_turn"]),
        "calls": _ce(pick(out["calls"]), y["calls"]),
        "riichi": _bce(pick(out["riichi"]), y["riichi"], torch.ones_like(y["riichi"])),
        "good": _bce(pick(out["good"]), y["good"].clamp_min(0).float(), y["good"] >= 0),
        "wait_kinds": _ce(pick(out["wait_kinds"]), y["wait_kinds"]),
        "end": _ce(pick(out["end"]), y["end"]),
        "shanten_up": _bce(pick(out["shanten_up"]), y["shanten_up"], torch.ones_like(y["shanten_up"])),
        "win_turn": _ce(pick(out["win_turn"]), y["win_turn"]),
        "win_tier": _ce(pick(out["win_tier"]), y["win_tier"]),
        "yaku": _bce(pick(out["yaku"]), y["yaku"], y["yaku_mask"].unsqueeze(-1).expand_as(y["yaku"])),
    }
    loss = sum(parts.values())
    return loss, {k: float(v.detach()) for k, v in parts.items()}


def _stack(samples, key, dtype=None):
    a = np.stack([s[key] for s in samples])
    return torch.from_numpy(a if dtype is None else a.astype(dtype))


def opp_targets(samples, device) -> dict:
    y = {
        "tenpai": _stack(samples, "tenpai", np.int64),
        "wait": _stack(samples, "wait"),
        "ron_tier": _stack(samples, "ron_tier", np.int64),
        "tsumo": _stack(samples, "tsumo", np.float32),
        "tsumo_mask": _stack(samples, "tsumo_mask", np.float32),
        "density": _stack(samples, "density", np.float32),
        "push": _stack(samples, "push", np.float32),
        "push_mask": _stack(samples, "push_mask"),
    }
    return {k: v.to(device) for k, v in y.items()}


def prog_targets(samples, device) -> dict:
    ints = ("tenpai_turn", "calls", "good", "wait_kinds", "end", "win_turn", "win_tier")
    y = {k: torch.tensor([s[k] for s in samples], dtype=torch.int64) for k in ints}
    for k in ("riichi", "shanten_up", "yaku_mask"):
        y[k] = torch.tensor([s[k] for s in samples], dtype=torch.float32)
    y["yaku"] = _stack(samples, "yaku", np.float32)
    return {k: v.to(device) for k, v in y.items()}


def _batches(items, size, rng):
    order = rng.permutation(len(items))
    for i in range(0, len(order), size):
        yield [items[j] for j in order[i : i + size]]


def fit_reads(brain: Brain, run: str, cfg: AiConfig, device, log=print) -> dict:
    """相手の読み → 手の進行の読みの順に学ばせ、確かめの値を返す。"""
    rng = np.random.default_rng(cfg.reads_seed)
    report = {}
    w = {"density_after": not cfg.reads_density_fallback}
    for part in ("opp", "progress"):
        net = brain.opp if part == "opp" else brain.progress
        opt = torch.optim.Adam(net.parameters(), lr=cfg.reads_lr)
        for epoch in range(cfg.reads_epochs):
            net.train()
            seen = 0
            for sh in shards(run):
                items = [s for s in sh["opp" if part == "opp" else "prog"] if not s["val"]]
                for b in _batches(items, cfg.reads_batch, rng):
                    loss, _ = _loss_of(brain, part, b, device, w)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{part} の損失が有限でない")
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    seen += len(b)
            log(f"{part} epoch {epoch + 1}/{cfg.reads_epochs}：{seen} 件")
        report[part] = evaluate_reads(brain, run, part, cfg, device, w)
        log(f"{part} 確かめ：{json.dumps(report[part]['loss'], ensure_ascii=False)}")
    memory.empty_gpu_cache(memory.gpu_in_use(device))  # ほかのスレッドが GPU を使っていない所で呼ぶ
    return report


def _loss_of(brain, part, b, device, w):
    n = len(b)  # MPS では束を段に詰め（inputs.fill）、網の出力を n 行に切ってから損失に渡す
    x = batch([_full(s["scene"]) for s in fill(b, device)], device)
    if part == "opp":
        return opp_loss({k: v[:n] for k, v in brain.opp(x).items()}, opp_targets(b, device), w)
    x2, _, _ = _reads_input(brain, x)
    c = torch.tensor([s["chosen"] for s in b], device=device)
    return prog_loss({k: v[:n] for k, v in brain.progress(x2).items()}, prog_targets(b, device), c)


def _reads_input(brain, x):
    with torch.no_grad():
        opp = brain.opp(x)
        x2 = nets.read_inputs(x, opp)
    return x2, opp, None


class _Calibration:
    """当たり具合：出力ごとに、予測した確率を10に区切り、区切りごとの件数・予測の合計・実際の合計を貯める。"""

    def __init__(self):
        self.sums: dict[str, np.ndarray] = {}

    def add(self, name: str, pred: torch.Tensor, actual: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """`pred`（0〜1）と `actual`（0〜1。同じ形）を足す。`mask`（同じ形に広げられる真偽）は、学ぶ要素。"""
        p = pred.detach().float().reshape(-1).cpu().numpy()
        a = actual.detach().float().expand_as(pred).reshape(-1).cpu().numpy()
        if mask is not None:
            m = mask.detach().expand_as(pred).reshape(-1).cpu().numpy() > 0
            p, a = p[m], a[m]
        bins = np.clip((p * 10).astype(int), 0, 9)
        acc = self.sums.setdefault(name, np.zeros((10, 3)))
        np.add.at(acc[:, 0], bins, 1.0)
        np.add.at(acc[:, 1], bins, p)
        np.add.at(acc[:, 2], bins, a)

    def classes(self, name: str, logits: torch.Tensor, target: torch.Tensor) -> None:
        """分類の出力：どの分類の確率も、1つの「起きる・起きない」として足す。`target` は番号（負は学ばない）。"""
        p = torch.softmax(logits, -1)
        hot = nn.functional.one_hot(target.clamp_min(0), p.shape[-1]).float()
        self.add(name, p, hot, (target >= 0).unsqueeze(-1))

    def table(self) -> dict:
        return {
            name: [
                {"pred": float(r[1] / r[0]), "actual": float(r[2] / r[0]), "count": int(r[0])} for r in acc if r[0] > 0
            ]
            for name, acc in self.sums.items()
        }


def _pick(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """候補ごとの出力 `v`（B, C, ...）から、選んだ候補 `c`（B,）の分を取り出す。"""
    return v.gather(1, c.view(-1, 1, *[1] * (v.dim() - 2)).expand(-1, 1, *v.shape[2:])).squeeze(1)


@torch.no_grad()
def evaluate_reads(brain: Brain, run: str, part: str, cfg: AiConfig, device, w) -> dict:
    """確かめ用の対局で、出力ごとの損失と、当たり具合（予測と記録の実際の比べ）、濃淡のずれを出す。"""
    brain.eval()
    sums: dict[str, float] = {}
    n = 0
    cal = _Calibration()
    dens_err = 0.0
    for sh in shards(run):
        items = [s for s in sh["opp" if part == "opp" else "prog"] if s["val"]]
        for i in range(0, len(items), cfg.reads_batch):
            b = items[i : i + cfg.reads_batch]
            x = batch([_full(s["scene"]) for s in b], device)
            if part == "opp":
                out = brain.opp(x)
                y = opp_targets(b, device)
                _, parts = opp_loss(out, y, w)
                cal.classes("tenpai", out["tenpai"], y["tenpai"])
                cal.add("wait", torch.sigmoid(out["wait"]), y["wait"])
                cal.classes("ron_tier", out["ron"], y["ron_tier"])
                cal.add("tsumo_tier", torch.softmax(out["tsumo"], -1), y["tsumo"], y["tsumo_mask"].unsqueeze(-1))
                push = torch.sigmoid(out["push"])
                cal.add("next_shanten_up", push[..., 0], y["push"][..., 0], y["push_mask"][..., 0])
                cal.add("next_safe_tile", push[..., 1], y["push"][..., 1], y["push_mask"][..., 1])
                cal.add("density", out["density"] / 4.0, y["density"] / 4.0)  # 枚数 ÷ 4
                hands = nets.opponent_hand_sizes(x["players"])
                dens_err = max(dens_err, float((out["density"][..., :3].sum(1) - hands).abs().max()))
            else:
                x2, _, _ = _reads_input(brain, x)
                c = torch.tensor([s["chosen"] for s in b], device=device)
                out = brain.progress(x2)
                y = prog_targets(b, device)
                _, parts = prog_loss(out, y, c)
                for k in ("tenpai_turn", "calls", "wait_kinds", "end", "win_turn", "win_tier"):
                    cal.classes(k, _pick(out[k], c), y[k])
                cal.add("riichi", torch.sigmoid(_pick(out["riichi"], c)), y["riichi"])
                cal.add("good", torch.sigmoid(_pick(out["good"], c)), y["good"].clamp_min(0).float(), y["good"] >= 0)
                cal.add("shanten_up", torch.sigmoid(_pick(out["shanten_up"], c)), y["shanten_up"])
                cal.add("yaku", torch.sigmoid(_pick(out["yaku"], c)), y["yaku"], y["yaku_mask"].unsqueeze(-1))
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v * len(b)
            n += len(b)
    out = {"loss": {k: v / max(n, 1) for k, v in sums.items()}, "count": n, "calibration": cal.table()}
    if part == "opp":
        out["density_hand_gap_max"] = dens_err
    return out


def save_brain(path: str, brain: Brain, info: dict | None = None) -> None:
    save_cpu({"state": brain.state_dict(), "width": brain.width, "layers": brain.layers, "info": info or {}}, path)


def load_brain(path: str, device="cpu") -> Brain:
    d = torch.load(path, map_location=device, weights_only=False)
    b = Brain(d["width"], d["layers"])
    load_weights(b, d["state"], path)
    return b.to(device)


def load_weights(brain: Brain, state: dict, path: str) -> None:
    """保存した重みを網に入れる。網の作りと合わなければ、どのファイルかと、どうするかを伝えて止まる。"""
    try:
        brain.load_state_dict(state)
    except RuntimeError as e:
        raise RuntimeError(
            f"{path} の重みは、いまの網の作りと合わない（押し引きの出力を変える前に保存した重みなど）。"
            "この重みからは続けられないので、新しいフォルダで始める"
        ) from e


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true", help="RUN/brain.pt の読みの重みから続けて学ばせる")
    parser.add_argument("--max-games", type=int, default=None)
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    device = resolve_device(cfg.device)
    meta = build_data(args.run, cfg, args.max_games)
    print(f"読みのデータ：{meta}")
    path = os.path.join(args.run, "brain.pt")
    brain = (
        load_brain(path, device)
        if args.resume and os.path.exists(path)
        else Brain(cfg.brain_width, cfg.brain_layers).to(device)
    )
    report = fit_reads(brain, args.run, cfg, device)
    save_brain(path, brain, {"reads": report})
    json.dump(report, open(os.path.join(args.run, "reads.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
