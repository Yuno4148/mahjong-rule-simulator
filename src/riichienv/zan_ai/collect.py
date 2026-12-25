"""ザンルールの新しい学習のための、データの集め方（docs/sanma_zan_ai_design.md 4.4・5.3〜5.5・6.2）。

既存の対局の進め方（`play.py` の並列入力・組分け半精度推論・並列卓進行・2段の行動）をそのまま活かし、
本線と打ち直しを区別なく1つの集まりとして同時に進める。

各判断では、新しいモデル（`ZanValueNet`）が出す候補ごとの数から、`best`（同点のときの順位つき）で最も高い候補を
打つ（0.5% の確率で無作為に1つを打つ）。抜き取った判断について、実際に打った候補以外の比べる候補を1つずつ
「その時点の対局を写して行動だけ替えた打ち直し」として局の終わりまで打ち、候補ごとの実測値（チップのままの値）を
決まった半荘数の塊ごとにファイルへ書く。
"""

from __future__ import annotations

import gzip
import hashlib
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from riichienv import RiichiEnv, SanmaRule, zan_inputs_batch, zan_step_batch

from . import aux_head, endval, luck, play
from . import model as zm
from .model import KINDS, ZanValueNet, collate

# 判断の種類ごとの、抜き取りの率（設計書 5.3）。
SAMPLE_RATES: dict[str, float] = {
    "discard_early": 0.013,
    "discard_mid": 0.039,
    "discard_late": 0.0312,
    "discard_attacked": 0.104,
    "riichi": 0.104,
    "call": 0.20,
    "kan": 0.104,
    "kita": 0.104,
    "win": 0.104,
    "win_all_last": 1.0,
    "pocchi": 1.0,
    "all_last": 1.0,
}

# 手を替えた続き（設計書 5.6）の、手を替える率。
ROLLIN_RATES: dict[str, float] = {
    "discard_early": 0.002,
    "discard_mid": 0.002,
    "discard_late": 0.002,
    "discard_attacked": 0.03,
    "riichi": 0.03,
    "call": 0.10,
    "kan": 0.03,
    "kita": 0.03,
    "win": 0.03,
    "win_all_last": 0.03,
    "pocchi": 0.03,
    "all_last": 0.03,
}
ROLLIN_STEP_RATE = 0.30  # 手を替えた続きの中で、手を替えた席の判断を抜き取る率
ROLLIN_MAX_STEPS = 2  # 手を替えた続き1本につき、抜き取る判断の上限
ROLLIN_UNIFORM_MIX = 0.10  # 替える候補を引く重みに混ぜる一様な重み

# 入力のうち、学習のデータファイルに残すキー（そのまま `model.collate` に渡せる）。
INPUT_KEYS = (
    *KINDS,
    "n_discards",
    "n_melds",
    "n_cands",
    "cand_kind",
    "cand_base",
    "cand_tie",
)

GAME_STRIDE = 1_048_576  # 反復ごとの半荘番号の刻み（設計書 5.3）
VAL_SHARE = 0.05  # 確かめ用にする半荘の割合
DEFAULT_RANDOM_RATE = 0.005  # 無作為の行動の率（0.5%）
MAX_COMPARE = 6  # 打牌（序盤〜終盤）・白ポッチ以外の、比べる候補の上限
EXTRA_RANDOM_PROB = 0.10  # 比べる候補の1つを無作為の候補に充てる確率


def _hash_u64(*parts: object) -> int:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "little")


def _hash_u01(*parts: object) -> float:
    return _hash_u64(*parts) / float(1 << 64)


def game_id_of(iteration: int, index: int) -> int:
    """半荘の通し番号（設計書 5.3）。学習を通して重ならない。"""
    return (iteration - 1) * GAME_STRIDE + index


def is_validation_game(game_id: int) -> bool:
    """学習に使わない確かめ用の半荘か（5%。半荘の番号だけで決まる）。"""
    return _hash_u01("zan_val", game_id) < VAL_SHARE


def classify_decision(inp: dict) -> str | None:
    """候補が2つ以上ある判断の種類を返す（設計書 5.3）。候補が1つ以下なら None。

    2つ以上の種類に当たるときは、アガリ、リーチ、槓、鳴き、華牌、打牌の順で先に当たった種類にする。
    """
    if inp["n_cands"] < 2:
        return None
    kinds = {c[0] for c in inp["candidates"]}
    rules = (
        (zm.POCCHI in kinds, "pocchi"),
        (zm.CONTINUE in kinds or zm.END in kinds, "all_last"),
        (zm.TSUMO in kinds or zm.RON in kinds, "win_all_last" if inp["all_last"] else "win"),
        (zm.RIICHI in kinds or zm.OPEN_RIICHI in kinds, "riichi"),
        (zm.ANKAN in kinds or zm.KAKAN in kinds or zm.DAIMINKAN in kinds, "kan"),
        (zm.PON in kinds, "call"),
        (zm.KITA in kinds, "kita"),
        (inp["attacked"], "discard_attacked"),
        (inp["wall_remaining"] >= 46, "discard_early"),
        (inp["wall_remaining"] >= 23, "discard_mid"),
    )
    for hit, name in rules:
        if hit:
            return name
    return "discard_late"


def _cand_tie(inp: dict) -> list[int]:
    return np.frombuffer(inp["cand_tie"], dtype="<u2").tolist()


def _cand_key(cand: tuple) -> tuple[int, int, int]:
    kind, first, second = cand
    t1 = first.tile if first.tile is not None else -1
    t2 = second if second is not None else -1
    return (int(kind), int(t1), int(t2))


def pick_action(
    inp: dict,
    scores: list[float],
    tie: list[int],
    game_id: int,
    round_no: int,
    pid: int,
    seat_decision_no: int,
    random_rate: float = DEFAULT_RANDOM_RATE,
) -> int:
    """数が最も高い候補（同点は `tie` が小さい方）を選ぶ。
    `random_rate` の確率で無作為に1つを打つ（設計書 5.3・5.5）。"""
    n = inp["n_cands"]
    if n <= 1:
        return 0
    if random_rate > 0.0 and _hash_u01("eps", game_id, round_no, pid, inp["scene"], seat_decision_no) < random_rate:
        return max(
            range(n),
            key=lambda i: _hash_u64(
                "eps_cand", game_id, round_no, pid, inp["scene"], seat_decision_no, *_cand_key(inp["candidates"][i])
            ),
        )
    return min(range(n), key=lambda i: (-scores[i], tie[i]))


def select_candidates(
    inp: dict,
    scores: list[float],
    tie: list[int],
    played: int,
    dtype: str,
    rng: random.Random,
) -> list[int]:
    """実測して比べる候補の番号の並びを返す（設計書 5.4）。"""
    n = inp["n_cands"]
    kinds = [c[0] for c in inp["candidates"]]
    if dtype in ("discard_early", "discard_mid", "discard_late"):
        out = [i for i in range(n) if kinds[i] == zm.DISCARD]
        if played not in out:
            out.append(played)
        return sorted(out)
    if dtype == "pocchi":
        return list(range(n))

    by_score = sorted(range(n), key=lambda i: (-scores[i], tie[i]))
    by_tie = sorted(range(n), key=lambda i: tie[i])
    picked: list[int] = []

    def add(i: int | None) -> None:
        if i is not None and i not in picked:
            picked.append(i)

    def best_of(allowed: tuple[int, ...]) -> int | None:
        return next((i for i in by_score if kinds[i] in allowed), None)

    def best_except(excluded: tuple[int, ...]) -> int | None:
        return next((i for i in by_score if kinds[i] not in excluded), None)

    # 1. いまの数が最も高い候補。
    add(by_score[0])
    # 2. 分かれ目の両側。
    if any(k == zm.PON for k in kinds):
        add(best_of((zm.PON,)))
        add(best_of((zm.PASS,)))
    if any(k in (zm.RIICHI, zm.OPEN_RIICHI) for k in kinds):
        add(best_of((zm.RIICHI,)))
        add(best_of((zm.OPEN_RIICHI,)))
        add(best_of((zm.DISCARD,)))
    if any(k in (zm.ANKAN, zm.KAKAN, zm.DAIMINKAN) for k in kinds):
        add(best_of((zm.ANKAN, zm.KAKAN, zm.DAIMINKAN)))
        add(best_except((zm.ANKAN, zm.KAKAN, zm.DAIMINKAN)))
    if any(k == zm.KITA for k in kinds):
        add(best_of((zm.KITA,)))
        add(best_except((zm.KITA,)))
    if inp["attacked"]:
        add(next((i for i in by_tie if kinds[i] == zm.DISCARD), None))
        add(inp["safest_discard"])
    # 3. 同点のときの順で最も上の候補。
    add(by_tie[0])
    # 4. 数が2番目、同点の順で2番目、数が3番目。
    if len(by_score) > 1:
        add(by_score[1])
    if len(by_tie) > 1:
        add(by_tie[1])
    if len(by_score) > 2:
        add(by_score[2])

    picked = picked[:MAX_COMPARE]
    rest = [i for i in range(n) if i not in picked]
    if rest and rng.random() < EXTRA_RANDOM_PROB:
        extra = rng.choice(rest)
        if len(picked) >= MAX_COMPARE:
            picked[-1] = extra
        else:
            picked.append(extra)
    if played not in picked:
        picked.append(played)
    return sorted(picked)


def pick_rollin_candidate(
    compare: list[int],
    scores: list[float],
    tie: list[int],
    rng: random.Random,
    played: int | None = None,
) -> int:
    """手を替える候補を、実際に打った候補以外から数の順位に応じた重みで1つ引く（設計書 5.6）。"""
    cands = [i for i in compare if i != played]
    if not cands:
        return played if played is not None else compare[0]
    ordered = sorted(cands, key=lambda i: (-scores[i], tie[i]))
    n = len(ordered)
    geom = [0.5**r for r in range(n)]
    g_sum = sum(geom)
    weights = [(1.0 - ROLLIN_UNIFORM_MIX) * (w / g_sum) + ROLLIN_UNIFORM_MIX / n for w in geom]
    return rng.choices(ordered, weights=weights, k=1)[0]


def initial_round_end_value(env: RiichiEnv) -> list[float]:
    """初めの「局の終わりの値」（設計書 4.4）。

    半荘が終わっていれば実際の精算のチップ、まだ続いていれば「いまの持ち点のまま終わったとしたときの精算のチップ」を返す。
    精算の表にない持ち点で値が出ないときは、止める。
    """
    if env.done():
        return [float(x) for x in env.zan_chips()["settle"]]
    settle = env.zan_settlement_now()
    if settle is None:
        raise RuntimeError(f"精算の表にない持ち点で局の終わりの値が出ない：{env.scores()}")
    return [float(x) for x in settle]


@dataclass
class PendingRecord:
    """実測値がそろうのを待っているデータ1件。"""

    game_id: int
    decision_no: int
    kind: str
    is_val: bool
    source: str
    pid: int
    played: int
    bonus_before: int
    score_before: int
    log_start_idx: int
    n_cands: int
    inputs: dict
    compare: list[int]
    opp: list[dict] = field(default_factory=list)
    values: dict[int, float] = field(default_factory=dict)
    luck_vecs: dict[int, list[float]] = field(default_factory=dict)
    outcomes: dict[int, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        measured = [i in self.values for i in range(self.n_cands)]
        vals = [self.values.get(i, 0.0) for i in range(self.n_cands)]
        lucks = [self.luck_vecs.get(i, luck.empty_luck()) for i in range(self.n_cands)]
        return {
            "game_id": self.game_id,
            "decision_no": self.decision_no,
            "kind": self.kind,
            "is_val": self.is_val,
            "source": self.source,
            "played": self.played,
            "measured": measured,
            "values": vals,
            "luck": lucks,
            "opp": self.opp,
            "outcomes": self.outcomes,
            "inputs": self.inputs,
        }


@dataclass
class Branch:
    """同時に進める対局1本（本線、または打ち直し）。"""

    env: RiichiEnv
    game_id: int
    is_main: bool
    obs: dict = field(default_factory=dict)
    pending: dict[int, int] = field(default_factory=dict)  # 席 → 2段の行動の2つ目に切る牌
    rounds_ended: int = 0
    decision_no: int = 0  # 本線での半荘通しの判断の番号
    seat_decision_no: list[int] = field(default_factory=lambda: [0, 0, 0])  # 席ごとの、この局で何回目の判断か
    round_records: list[PendingRecord] = field(default_factory=list)  # 本線：いまの局で抜き取ったデータ
    end_states: list[dict] = field(default_factory=list)  # 本線：半荘が続いた各局の終わりの記録（設計書 4.4）
    # 打ち直し・手を替えた続き専用：実測値を書き込む先のデータ、候補の番号、止める局の終わりの数、開始時の祝儀・飛び賞。
    target_record: PendingRecord | None = None
    target_cand: int = -1
    stop_after_rounds: int = 0
    target_bonus_before: int = 0
    target_score_before: int = 0
    target_log_start: int = 0
    # 手を替えた続き（設計書 5.6）専用。
    is_rollin: bool = False
    rollin_seat: int = -1
    rollin_origin_decision: int = -1
    rollin_sampled: int = 0
    done: bool = False


def _bonus(env: RiichiEnv) -> list[int]:
    c = env.zan_chips()
    return [c["bonus"][i] + c["tobi"][i] for i in range(3)]


def _new_main(rule: SanmaRule, mode: str, train_seed: int, game_id: int) -> Branch:
    env = RiichiEnv(game_mode=mode, seed=play.table_seed(train_seed, game_id), rule=rule)
    env.set_zan_seat_draw_order(True)
    b = Branch(env=env, game_id=game_id, is_main=True)
    b.obs = env.reset()
    b.rounds_ended = env.zan_rounds_ended()
    return b


def _gather_branches(branches: list[Branch], workers: int) -> list[tuple[Branch, int, dict]]:
    """判断の要る席（2段の行動の2つ目と、選べる行動が1つだけの判断を除く）の入力を、並列に計算する。"""
    waiting: list[tuple[Branch, int]] = []
    for b in branches:
        if b.done:
            continue
        for pid in sorted(b.obs):
            legal = b.obs[pid].legal_actions()
            if not legal or play._auto_second(b, pid, legal) is not None or len(legal) == 1:
                continue
            b.pending.pop(pid, None)
            waiting.append((b, pid))
    if not waiting:
        return []
    inputs = zan_inputs_batch([b.env for b, _ in waiting], [b.obs[pid] for b, pid in waiting], workers)
    return [(b, pid, inp) for (b, pid), inp in zip(waiting, inputs)]


def _infer_values(
    jobs: list[tuple[Branch, int, dict]],
    net: ZanValueNet,
    dims: list[int],
    device: torch.device,
    half: bool,
) -> dict[tuple[int, int], tuple[dict, list[float], list[int]]]:
    """`ZanValueNet` で、トークンの数が近い判断どうしを組に分けて半精度推論し、候補ごとの数を返す。"""
    if not jobs:
        return {}
    half = half and device.type == "cuda"
    out: dict[tuple[int, int], tuple[dict, list[float], list[int]]] = {}
    all_idx = list(range(len(jobs)))
    with torch.no_grad():
        for group in play._groups(all_idx, jobs):
            items = [jobs[j][2] for j in group]
            batch = collate(items, dims, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                s = net(batch)
            s_cpu = s.float().cpu().tolist()
            for j, row in zip(group, s_cpu):
                b, pid, inp = jobs[j]
                n = inp["n_cands"]
                out[(id(b), pid)] = (inp, row[:n], _cand_tie(inp))
    return out


def _finish_round_for_main(
    b: Branch,
    end_value_fn: Callable[[RiichiEnv], list[float]],
) -> None:
    """本線の局が終わったとき、その局で抜き取った全データの「実際に打った候補」の実測値を確定する。"""
    if not b.round_records:
        return
    bonus_now = _bonus(b.env)
    end_val = end_value_fn(b.env)
    for rec in b.round_records:
        rec.values[rec.played] = float(bonus_now[rec.pid] - rec.bonus_before) + end_val[rec.pid]
        rec.luck_vecs[rec.played] = luck.extract_round_luck(b.env, rec.pid, rec.log_start_idx)
        rec.outcomes[rec.played] = aux_head.extract_outcome_target(
            b.env, rec.pid, rec.score_before, rec.bonus_before, rec.log_start_idx
        )
    b.round_records.clear()


def _finish_rollout(
    b: Branch,
    end_value_fn: Callable[[RiichiEnv], list[float]],
) -> None:
    """打ち直しの局が終わったとき、実測値・運の記録・結果の正解を書き込んで終了する。"""
    rec = b.target_record
    assert rec is not None
    bonus_now = _bonus(b.env)
    end_val = end_value_fn(b.env)
    rec.values[b.target_cand] = float(bonus_now[rec.pid] - b.target_bonus_before) + end_val[rec.pid]
    rec.luck_vecs[b.target_cand] = luck.extract_round_luck(b.env, rec.pid, b.target_log_start)
    rec.outcomes[b.target_cand] = aux_head.extract_outcome_target(
        b.env, rec.pid, b.target_score_before, b.target_bonus_before, b.target_log_start
    )
    b.done = True


def _decide_branch(
    b: Branch,
    inferred: dict[tuple[int, int], tuple[dict, list[float], list[int]]],
    random_rate: float,
) -> tuple[dict, dict[int, tuple[dict, list[float], list[int], int, int]]]:
    """1つの卓の行動を決める。本線では抜き取り判定に使う情報も返す。"""
    actions: dict = {}
    chosen_info: dict[int, tuple[dict, list[float], list[int], int, int]] = {}
    for pid in sorted(b.obs):
        legal = b.obs[pid].legal_actions()
        if not legal:
            continue
        auto = play._auto_second(b, pid, legal)
        if auto is not None:
            actions[pid] = auto
            b.pending.pop(pid, None)
            continue
        s_no = b.seat_decision_no[pid]
        b.seat_decision_no[pid] += 1
        if len(legal) == 1:
            actions[pid] = legal[0]
            b.pending.pop(pid, None)
            continue
        inp, scores, tie = inferred[(id(b), pid)]
        c = pick_action(inp, scores, tie, b.game_id, b.rounds_ended, pid, s_no, random_rate)
        _, first, second = inp["candidates"][c]
        actions[pid] = first
        if second is not None:
            b.pending[pid] = second
        if b.is_main or (b.is_rollin and pid == b.rollin_seat):
            d_no = b.decision_no
            b.decision_no += 1
            chosen_info[pid] = (inp, scores, tie, c, d_no)
    return actions, chosen_info


def _make_child_branch(
    b: Branch,
    actions: dict,
    pid: int,
    inp: dict,
    alt_c: int,
    rec: PendingRecord,
    bonus_before_pid: int,
    *,
    is_rollin: bool = False,
    origin_decision: int = -1,
) -> tuple[Branch, dict]:
    alt = Branch(
        env=b.env.clone(),
        game_id=b.game_id,
        is_main=False,
        obs=b.obs,
        pending=dict(b.pending),
        rounds_ended=b.rounds_ended,
        seat_decision_no=list(b.seat_decision_no),
        target_record=rec,
        target_cand=alt_c,
        stop_after_rounds=b.rounds_ended + 1,
        target_bonus_before=bonus_before_pid,
        target_score_before=rec.score_before,
        target_log_start=rec.log_start_idx,
        is_rollin=is_rollin,
        rollin_seat=pid if is_rollin else -1,
        rollin_origin_decision=origin_decision,
    )
    alt_actions = dict(actions)
    _, first, second = inp["candidates"][alt_c]
    alt_actions[pid] = first
    if second is not None:
        alt.pending[pid] = second
    else:
        alt.pending.pop(pid, None)
    return alt, alt_actions


def _maybe_spawn_rollin(
    b: Branch,
    actions: dict,
    pid: int,
    inp: dict,
    scores: list[float],
    tie: list[int],
    played: int,
    d_no: int,
    dtype: str,
    rollin_rates: dict[str, float],
    train_seed: int,
    iteration: int,
    compare_cache: list[int] | None,
    opp_cache: list[dict] | None,
    bonus_before_pid: int,
    score_before_pid: int,
    log_start: int,
    all_records: list[PendingRecord],
) -> tuple[Branch, dict] | None:
    """本線の手を替えた続き（設計書 5.6）を判定して、当たれば枝を1本返す。"""
    r_rate = rollin_rates.get(dtype, 0.0)
    if r_rate <= 0.0:
        return None
    top_cand = min(range(inp["n_cands"]), key=lambda i: (-scores[i], tie[i]))
    if played != top_cand:
        return None
    if r_rate < 1.0 and _hash_u01("rollin", train_seed, iteration, b.game_id, d_no) >= r_rate:
        return None
    if compare_cache is None:
        compare_cache = select_candidates(
            inp,
            scores,
            tie,
            played,
            dtype,
            random.Random(_hash_u64("rollin_cand", train_seed, iteration, b.game_id, d_no)),
        )
    alt_c = pick_rollin_candidate(
        compare_cache,
        scores,
        tie,
        random.Random(_hash_u64("rollin_pick", train_seed, iteration, b.game_id, d_no)),
        played=played,
    )
    if alt_c == played:
        return None
    opp = aux_head.extract_opp_targets(b.env, pid) if opp_cache is None else opp_cache
    rec_r = PendingRecord(
        game_id=b.game_id,
        decision_no=d_no,
        kind=dtype,
        is_val=is_validation_game(b.game_id),
        source="rollin_root",
        pid=pid,
        played=played,
        bonus_before=bonus_before_pid,
        score_before=score_before_pid,
        log_start_idx=log_start,
        n_cands=inp["n_cands"],
        inputs={k: inp[k] for k in INPUT_KEYS},
        compare=[played, alt_c],
        opp=opp,
    )
    b.round_records.append(rec_r)
    all_records.append(rec_r)
    return _make_child_branch(
        b, actions, pid, inp, alt_c, rec_r, bonus_before_pid, is_rollin=True, origin_decision=d_no
    )


def _spawn_rollouts(
    b: Branch,
    actions: dict,
    chosen_info: dict[int, tuple[dict, list[float], list[int], int, int]],
    rates: dict[str, float],
    rollin_rates: dict[str, float],
    train_seed: int,
    iteration: int,
    all_records: list[PendingRecord],
) -> list[tuple[Branch, dict]]:
    """本線・手を替えた続きの抜き取った判断ごとに、打ち直しと手を替えた続きの卓を作って返す。"""
    bonus_before = _bonus(b.env)
    scores_before = [int(x) for x in b.env.scores()]
    log_start = len(b.env.mjai_log)
    out: list[tuple[Branch, dict]] = []
    for pid, (inp, scores, tie, played, d_no) in chosen_info.items():
        dtype = classify_decision(inp)
        if dtype is None:
            continue
        opp_cache: list[dict] | None = None
        if b.is_main:
            rate = rates.get(dtype, 0.0)
            hit = rate > 0.0 and (rate >= 1.0 or _hash_u01("sample", train_seed, iteration, b.game_id, d_no) < rate)
            source = "main"
            sel_seed = _hash_u64("select", train_seed, iteration, b.game_id, d_no)
        else:
            hit = (
                b.is_rollin
                and pid == b.rollin_seat
                and b.rollin_sampled < ROLLIN_MAX_STEPS
                and _hash_u01("rollin_step", train_seed, iteration, b.game_id, b.rollin_origin_decision, d_no)
                < ROLLIN_STEP_RATE
            )
            source = "rollin_step"
            sel_seed = _hash_u64("rollin_sel", train_seed, iteration, b.game_id, b.rollin_origin_decision, d_no)

        compare_cache: list[int] | None = None
        if hit:
            compare_cache = select_candidates(inp, scores, tie, played, dtype, random.Random(sel_seed))
            if len(compare_cache) >= 2:
                if b.is_rollin:
                    b.rollin_sampled += 1
                opp_cache = aux_head.extract_opp_targets(b.env, pid)
                rec = PendingRecord(
                    game_id=b.game_id,
                    decision_no=d_no,
                    kind=dtype,
                    is_val=is_validation_game(b.game_id),
                    source=source,
                    pid=pid,
                    played=played,
                    bonus_before=bonus_before[pid],
                    score_before=scores_before[pid],
                    log_start_idx=log_start,
                    n_cands=inp["n_cands"],
                    inputs={k: inp[k] for k in INPUT_KEYS},
                    compare=compare_cache,
                    opp=opp_cache,
                )
                b.round_records.append(rec)
                all_records.append(rec)
                for alt_c in compare_cache:
                    if alt_c != played:
                        out.append(_make_child_branch(b, actions, pid, inp, alt_c, rec, bonus_before[pid]))

        if b.is_main:
            child = _maybe_spawn_rollin(
                b,
                actions,
                pid,
                inp,
                scores,
                tie,
                played,
                d_no,
                dtype,
                rollin_rates,
                train_seed,
                iteration,
                compare_cache,
                opp_cache,
                bonus_before[pid],
                scores_before[pid],
                log_start,
                all_records,
            )
            if child is not None:
                out.append(child)
    return out


def _after_step_branch(
    b: Branch,
    obs: dict,
    end_value_fn: Callable[[RiichiEnv], list[float]],
    all_end_states: list[dict],
) -> None:
    """1手進めた後の、局の終わりと半荘の終わりの処理。"""
    b.obs = obs
    ended = b.env.zan_rounds_ended()
    if b.env.done():
        _finish_round_for_main(b, end_value_fn)
        if b.is_main and b.end_states:
            final_chips = [int(x) for x in b.env.zan_chips()["total"]]
            for st in b.end_states:
                st["target"] = [float(final_chips[i] - st["chips_before"][i]) for i in range(3)]
                all_end_states.append(st)
            b.end_states.clear()
        if not b.is_main:
            _finish_rollout(b, end_value_fn)
        b.done = True
    elif not b.is_main and ended >= b.stop_after_rounds:
        _finish_round_for_main(b, end_value_fn)
        _finish_rollout(b, end_value_fn)
    elif ended > b.rounds_ended:
        _finish_round_for_main(b, end_value_fn)
        if b.is_main:
            st = endval.extract_end_state(b.env, b.obs if b.obs else b.env.get_observations())
            st["game_id"] = b.game_id
            b.end_states.append(st)
        b.rounds_ended = ended
        b.pending.clear()
        b.seat_decision_no = [0, 0, 0]
    if not b.done and not b.obs:
        b.obs = b.env.get_observations()


def collect_games(
    net: ZanValueNet,
    rule: SanmaRule,
    dims: list[int],
    device: torch.device,
    iteration: int,
    game_ids: list[int],
    train_seed: int = 0,
    game_mode: str = "3p-red-half",
    workers: int = 0,
    max_active: int = 1024,
    half: bool = True,
    random_rate: float = DEFAULT_RANDOM_RATE,
    sample_rates: dict[str, float] | None = None,
    rollin_rates: dict[str, float] | None = None,
    end_value_fn: Callable[[RiichiEnv], list[float]] = initial_round_end_value,
) -> tuple[list[dict], dict]:
    """指定した半荘の並び（`game_ids`）を打ち、抜き取ったデータ（実測値つき）と集計を返す。"""
    rates = SAMPLE_RATES if sample_rates is None else sample_rates
    r_rates = ROLLIN_RATES if rollin_rates is None else rollin_rates
    pending_games = list(game_ids)
    active: list[Branch] = []
    all_records: list[PendingRecord] = []
    all_end_states: list[dict] = []
    rollouts_started = 0

    def refill() -> None:
        while pending_games and len(active) < max_active:
            active.append(_new_main(rule, game_mode, train_seed, pending_games.pop(0)))

    refill()
    while active:
        jobs = _gather_branches(active, workers)
        inferred = _infer_values(jobs, net, dims, device, half)
        moving: list[Branch] = []
        actions_list: list[dict] = []
        spawned: list[Branch] = []
        for b in active:
            if b.done:
                continue
            actions, chosen_info = _decide_branch(b, inferred, random_rate)
            if not actions:
                continue
            if (b.is_main or b.is_rollin) and chosen_info:
                for alt, alt_actions in _spawn_rollouts(
                    b, actions, chosen_info, rates, r_rates, train_seed, iteration, all_records
                ):
                    moving.append(alt)
                    actions_list.append(alt_actions)
                    spawned.append(alt)
                    rollouts_started += 1
            moving.append(b)
            actions_list.append(actions)
        if moving:
            for b, obs in zip(moving, zan_step_batch([b.env for b in moving], actions_list, workers)):
                _after_step_branch(b, obs, end_value_fn, all_end_states)
        active = [b for b in active if not b.done] + [b for b in spawned if not b.done]
        refill()

    records = [rec.to_dict() for rec in all_records]
    by_kind: dict[str, int] = {}
    for rec in records:
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
    return records, {
        "games": len(game_ids),
        "records": len(records),
        "rollouts": rollouts_started,
        "by_kind": by_kind,
        "end_states": all_end_states,
    }


def chunk_paths(out_dir: Path, chunk_idx: int) -> tuple[Path, Path]:
    stem = f"chunk_{chunk_idx:05d}"
    return out_dir / f"{stem}.pt", out_dir / f"{stem}.done"


def load_chunk_payload(data_path: Path) -> dict:
    """塊のファイルを読み込む（軽量圧縮と旧無圧縮の両方に対応）。"""
    with data_path.open("rb") as f:
        magic = f.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(data_path, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=False)
    return torch.load(data_path, map_location="cpu", weights_only=False)


def iter_chunk_paths(out_dir: Path) -> list[Path]:
    """終わった印のある塊のファイル一覧を、番号の順で返す。"""
    if not out_dir.exists():
        return []
    return [done_path.with_suffix(".pt") for done_path in sorted(out_dir.glob("chunk_*.done"))]


def save_chunk(
    out_dir: Path, chunk_idx: int, records: list[dict], stats: dict, end_states: list[dict] | None = None
) -> Path:
    """塊のデータを軽量圧縮で一時ファイルに書いてから名前を替え、最後に終わった印を書く（設計書 6.2）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path, done_path = chunk_paths(out_dir, chunk_idx)
    tmp = data_path.with_suffix(".pt.tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        torch.save({"records": records, "stats": stats, "end_states": end_states or []}, f)
    tmp.replace(data_path)
    done_tmp = done_path.with_suffix(".done.tmp")
    done_tmp.write_text("ok\n", encoding="utf-8")
    done_tmp.replace(done_path)
    return data_path


def load_chunks(out_dir: Path) -> list[dict]:
    """終わった印のある塊のデータを、番号の順に全て読み込む。"""
    records: list[dict] = []
    for data_path in iter_chunk_paths(out_dir):
        payload = load_chunk_payload(data_path)
        records.extend(payload["records"])
    return records


def load_chunk_end_states(out_dir: Path) -> list[dict]:
    """終わった印のある塊の本線の局終了記録を、番号の順に全て読み込む。"""
    states: list[dict] = []
    for data_path in iter_chunk_paths(out_dir):
        payload = load_chunk_payload(data_path)
        states.extend(payload.get("end_states", []))
    return states


def collect_chunks(
    out_dir: Path,
    net: ZanValueNet,
    rule: SanmaRule,
    dims: list[int],
    device: torch.device,
    iteration: int,
    n_games: int,
    chunk_size: int = 256,
    train_seed: int = 0,
    game_mode: str = "3p-red-half",
    workers: int = 0,
    max_active: int = 1024,
    half: bool = True,
    random_rate: float = DEFAULT_RANDOM_RATE,
    sample_rates: dict[str, float] | None = None,
    rollin_rates: dict[str, float] | None = None,
    end_value_fn: Callable[[RiichiEnv], list[float]] = initial_round_end_value,
) -> dict:
    """反復1回分の半荘を塊ごとに集めて保存する。終わった印のある塊は飛ばし、続きから再開する（設計書 6.2）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = -(-n_games // chunk_size) if n_games > 0 else 0
    skipped = completed = total_records = total_rollouts = 0
    for chunk_idx in range(n_chunks):
        data_path, done_path = chunk_paths(out_dir, chunk_idx)
        if done_path.exists() and data_path.exists():
            payload = load_chunk_payload(data_path)
            total_records += len(payload["records"])
            total_rollouts += payload.get("stats", {}).get("rollouts", 0)
            skipped += 1
            continue
        start = chunk_idx * chunk_size
        end = min(n_games, start + chunk_size)
        gids = [game_id_of(iteration, i) for i in range(start, end)]
        records, stats = collect_games(
            net=net,
            rule=rule,
            dims=dims,
            device=device,
            iteration=iteration,
            game_ids=gids,
            train_seed=train_seed,
            game_mode=game_mode,
            workers=workers,
            max_active=max_active,
            half=half,
            random_rate=random_rate,
            sample_rates=sample_rates,
            rollin_rates=rollin_rates,
            end_value_fn=end_value_fn,
        )
        end_states = stats.pop("end_states", [])
        save_chunk(out_dir, chunk_idx, records, stats, end_states)
        total_records += stats["records"]
        total_rollouts += stats["rollouts"]
        completed += 1
    return {
        "chunks": n_chunks,
        "skipped_chunks": skipped,
        "completed_chunks": completed,
        "records": total_records,
        "rollouts": total_rollouts,
    }
