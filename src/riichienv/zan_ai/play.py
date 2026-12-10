"""ザンルールの対局を打つ（docs/sanma_zan_ai_design.md 5章・6章）。

多数の卓を同時に進め、判断の場面ごとに、席に座ったモデル（最新の重みか、過去の世代の重み）で行動を選ぶ。
2段の行動（リーチして打牌、ポンして打牌）は、1つの候補として選び、2つ目の打牌は続けて自動で渡す。
最新の重みの席の判断を、学習のデータとして残す。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from riichienv import ActionType, RiichiEnv, SanmaRule

from .model import ZanNet, collate


def make_rule(name: str) -> SanmaRule:
    return SanmaRule.preset(name)


@dataclass
class Decision:
    inputs: dict
    choice: int
    logp: float
    values: tuple[float, float]
    progress: float
    kyoku: int
    bonus_before: int  # 判断の時点の、この席の祝儀・飛び賞のチップの合計


@dataclass
class SeatTrace:
    decisions: list[Decision] = field(default_factory=list)


@dataclass
class Table:
    env: RiichiEnv
    seats: list[int]  # 席ごとのモデルの番号（0 が最新の重み）
    record: bool  # 最新の重みの席の判断を残すか
    greedy: bool
    obs: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)  # 席 → 2段の行動の2つ目に切る牌
    traces: list[SeatTrace] = field(default_factory=lambda: [SeatTrace() for _ in range(3)])
    kyoku: int = 0
    kyoku_key: tuple = ()
    kyoku_end_bonus: list[list[int]] = field(default_factory=list)  # 局ごとの、局の終わりの各席の祝儀・飛び賞
    done: bool = False


def _bonus(env: RiichiEnv) -> list[int]:
    c = env.zan_chips()
    return [c["bonus"][i] + c["tobi"][i] for i in range(3)]


def _key(env: RiichiEnv) -> tuple:
    return (env.round_wind, env.oya, env.honba)


def new_table(rule: SanmaRule, mode: str, seed: int, seats: list[int], record: bool, greedy: bool) -> Table:
    env = RiichiEnv(game_mode=mode, seed=seed, rule=rule)
    t = Table(env=env, seats=seats, record=record, greedy=greedy)
    t.obs = env.reset()
    t.kyoku_key = _key(env)
    return t


def _auto_second(t: Table, pid: int, legal) -> object | None:
    tile = t.pending.get(pid)
    if tile is None:
        return None
    for a in legal:
        if a.action_type == ActionType.DISCARD and a.tile == tile:
            return a
    for a in legal:
        if a.action_type == ActionType.DISCARD and a.tile // 4 == tile // 4:
            return a
    return None


def _gather(tables: list[Table]) -> list[tuple[Table, int, dict]]:
    """判断の要る席（2段の行動の2つ目を除く）の入力を集める。"""
    jobs = []
    for t in tables:
        if t.done:
            continue
        for pid in sorted(t.obs):
            legal = t.obs[pid].legal_actions()
            if not legal or _auto_second(t, pid, legal) is not None:
                continue
            t.pending.pop(pid, None)
            jobs.append((t, pid, t.env.zan_inputs(t.obs[pid])))
    return jobs


def _infer(jobs, nets: list[ZanNet], dims: list[int], device: torch.device) -> dict:
    """モデルごとにまとめて推論し、選んだ候補・その対数確率・価値を返す。"""
    chosen: dict[tuple[int, int], tuple] = {}
    by_net: dict[int, list[int]] = {}
    for j, (t, pid, _) in enumerate(jobs):
        by_net.setdefault(t.seats[pid], []).append(j)
    with torch.no_grad():
        for net_id, idx in by_net.items():
            batch = collate([jobs[j][2] for j in idx], dims, device)
            logits, values = nets[net_id](batch)
            logp = torch.log_softmax(logits, dim=-1)
            for row, j in enumerate(idx):
                t, pid, inp = jobs[j]
                lp = logp[row, : inp["n_cands"]]
                c = int(torch.argmax(lp).item()) if t.greedy else int(torch.multinomial(lp.exp(), 1).item())
                chosen[(id(t), pid)] = (inp, c, float(lp[c].item()), values[row].tolist())
    return chosen


def _act(t: Table, chosen: dict) -> None:
    """1つの卓に行動を渡し、局の区切りと終わりを記録する。"""
    actions = {}
    for pid in sorted(t.obs):
        legal = t.obs[pid].legal_actions()
        if not legal:
            continue
        auto = _auto_second(t, pid, legal)
        if auto is not None:
            actions[pid] = auto
            t.pending.pop(pid, None)
            continue
        inp, c, lp, v = chosen[(id(t), pid)]
        _, first, second = inp["candidates"][c]
        actions[pid] = first
        if second is not None:
            t.pending[pid] = second
        if t.record and t.seats[pid] == 0:
            t.traces[pid].decisions.append(
                Decision(inp, c, lp, (v[0], v[1]), inp["progress"], t.kyoku, _bonus(t.env)[pid])
            )
    if actions:
        t.obs = t.env.step(actions)
    if t.env.done():
        t.kyoku_end_bonus.append(_bonus(t.env))
        t.done = True
        return
    key = _key(t.env)
    if key != t.kyoku_key:
        # 局が変わったら、2段の行動の予約（ポンがロンに負けた場合など）を捨てる。
        t.pending.clear()
        t.kyoku_end_bonus.append(_bonus(t.env))
        t.kyoku += 1
        t.kyoku_key = key
    if not t.obs:
        t.obs = t.env.get_observations()


def play(tables: list[Table], nets: list[ZanNet], dims: list[int], device: torch.device, rng: random.Random) -> None:
    """卓をすべて終わりまで進める。"""
    while not all(t.done for t in tables):
        chosen = _infer(_gather(tables), nets, dims, device)
        for t in tables:
            if not t.done:
                _act(t, chosen)


def returns(t: Table, pid: int, cfg) -> list[tuple]:
    """席 `pid` の判断ごとの（有利さの材料）：祝儀・飛び賞と精算のそれぞれの報酬、価値、局の区切り。

    祝儀・飛び賞の報酬は、次の判断までに（局の最後の判断は局の終わりまでに）動いたこの席のチップ。精算の報酬は、
    半荘の最後の判断に、精算のチップ。値は尺度で割る。
    """
    ds = t.traces[pid].decisions
    settle = t.env.zan_chips()["settle"][pid]
    out = []
    for i, d in enumerate(ds):
        nxt = ds[i + 1] if i + 1 < len(ds) else None
        same = nxt is not None and nxt.kyoku == d.kyoku
        after = nxt.bonus_before if same else t.kyoku_end_bonus[d.kyoku][pid]
        r_b = (after - d.bonus_before) / cfg.bonus_scale
        r_s = (settle / cfg.settle_scale) if nxt is None else 0.0
        out.append((r_b, r_s, same, nxt is None))
    return out


def gae(ds: list[Decision], rr: list[tuple], lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """祝儀・飛び賞の有利さ（局の終わりで区切る）と精算の有利さ（半荘の終わりまで）、それぞれの価値の目標。"""
    n = len(ds)
    adv_b = np.zeros(n, dtype=np.float32)
    adv_s = np.zeros(n, dtype=np.float32)
    last_b = last_s = 0.0
    for i in reversed(range(n)):
        r_b, r_s, same, final = rr[i]
        v_b, v_s = ds[i].values
        nv_b = ds[i + 1].values[0] if same else 0.0
        nv_s = ds[i + 1].values[1] if not final else 0.0
        delta_b = r_b + nv_b - v_b
        last_b = delta_b + (lam * last_b if same else 0.0)
        adv_b[i] = last_b
        delta_s = r_s + nv_s - v_s
        last_s = delta_s + (lam * last_s if not final else 0.0)
        adv_s[i] = last_s
    vb = np.array([d.values[0] for d in ds], dtype=np.float32)
    vs = np.array([d.values[1] for d in ds], dtype=np.float32)
    return adv_b, adv_s, adv_b + vb, adv_s + vs


def seat_models(rng: random.Random, n_generations: int, p_latest: float) -> list[int]:
    """各席のモデル（0 が最新の重み、1.. が過去の世代）。1卓に1席は必ず最新。"""
    seats = [0 if (n_generations == 0 or rng.random() < p_latest) else rng.randint(1, n_generations) for _ in range(3)]
    if 0 not in seats:
        seats[rng.randrange(3)] = 0
    return seats
