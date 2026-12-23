"""ザンルールの対局を打つ（docs/sanma_zan_ai_design.md 5章・6章）。

多数の卓を同時に進め、判断の場面ごとに、席に座ったモデル（最新の重みか、過去の世代の重み）で行動を選ぶ。
2段の行動（リーチして打牌、ポンして打牌）は、1つの候補として選び、2つ目の打牌は続けて自動で渡す。
最新の重みの席の判断を、学習のデータとして残す。

速さのための作り：入力の計算は、判断の要る席の分をまとめて、本体の側でコアの数だけ並列に計算する
（`zan_inputs_batch`）。卓を進める処理も、進める卓の分をまとめて、本体の側で並列に行う（`zan_step_batch`）。
選べる行動が1つしかなく、学習のデータにも残さない判断は、入力の計算も推論もせずに、その行動を渡す。
推論の結果（選んだ候補・その対数確率・価値）は、まとめて1回で取り出す。
推論は、入力のトークンの数が近い判断どうしをまとめて行う（1回の推論では、いちばん長い入力に合わせて、短い入力の後ろに
値が0のトークンを足す。長さの近い判断どうしをまとめると、足す分が減り、計算が減る。判断ごとの答えは変わらない）。
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from riichienv import ActionType, RiichiEnv, SanmaRule, zan_inputs_batch, zan_step_batch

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


def table_seed(base: int, index: int) -> int:
    """半荘の山の種を、（もとの種、番号）から作る。種を続き番号にしない：本体は、半荘の種に局の通し番号を足して
    局ごとの山を作るので、種が1つ違いの半荘は、1局ずれで同じ山を使う。"""
    return int.from_bytes(hashlib.blake2b(f"{base}:{index}".encode(), digest_size=8).digest(), "little")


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


def _recorded(t: Table, pid: int) -> bool:
    """この席の判断を、学習のデータに残すか。"""
    return t.record and t.seats[pid] == 0


def _forced(t: Table, pid: int, legal) -> bool:
    """選べる行動が1つしかなく、学習のデータにも残さない判断か（入力の計算も推論もしない）。"""
    return len(legal) == 1 and not _recorded(t, pid)


def _tick(meter: dict | None, key: str, start: float, device: torch.device | None = None) -> None:
    """時間の計測（colab/measure_zan.py）のとき、区間の時間を足す。ふだん（meter が None）は何もしない。"""
    if meter is None:
        return
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize()  # GPU の計算が終わるのを待つ（待たないと、時間が後の区間に付く）
    meter[key] = meter.get(key, 0.0) + time.perf_counter() - start


def _gather(tables: list[Table], workers: int = 0, meter: dict | None = None) -> list[tuple[Table, int, dict]]:
    """判断の要る席（2段の行動の2つ目と、選べる行動が1つで残さない判断を除く）の入力を、まとめて計算する。"""
    waiting = []
    for t in tables:
        if t.done:
            continue
        for pid in sorted(t.obs):
            legal = t.obs[pid].legal_actions()
            if not legal or _auto_second(t, pid, legal) is not None or _forced(t, pid, legal):
                continue
            t.pending.pop(pid, None)
            waiting.append((t, pid))
    start = time.perf_counter()
    inputs = zan_inputs_batch([t.env for t, _ in waiting], [t.obs[pid] for t, pid in waiting], workers)
    _tick(meter, "inputs", start)
    return [(t, pid, inp) for (t, pid), inp in zip(waiting, inputs)]


def pick(logits: torch.Tensor, values: torch.Tensor, greedy: torch.Tensor) -> tuple[list, list, list]:
    """推論の結果から、判断ごとに候補を選ぶ（greedy なら値の最も高い候補、そうでなければ確率で）。
    選んだ候補・その対数確率・価値を、まとめて1回で取り出す。"""
    logp = torch.log_softmax(logits, dim=-1)
    chosen = logp.argmax(dim=-1)
    if not bool(greedy.all()):
        chosen = torch.where(greedy, chosen, torch.multinomial(logp.exp(), 1).squeeze(1))
    lp = logp.gather(1, chosen[:, None]).squeeze(1)
    return chosen.tolist(), lp.tolist(), values.tolist()


# 推論の組の分け方。Colab（T4）の計測で決めた。2048 件の判断を、トークンの数の順に4組に分けると、計算するトークンが
# 1件あたり 117 個から 88 個に減った（本当のトークンは 69 個）。半精度の推論は1回ごとに決まった手間がかかるため、
# 512 件では4組より2組の方が速く（0.042 と 0.036 ミリ秒）、1組は 256 件以上、組の数は4組までにする。
INFER_ROWS = 256  # 1組の判断の数の下限。これより少ない組には、分けない（少ないと、かえって遅い）
INFER_GROUPS = 4  # 組の数の上限


def _groups(idx: list[int], jobs, most: int = INFER_GROUPS, rows: int = INFER_ROWS) -> list[list[int]]:
    """判断（`jobs` の番号）を、入力のトークンの数の順に並べ、近いものどうしの組に分ける。
    組の数は `most` まで。1組は `rows` 件以上。"""
    # 局・各者・牌の種類・自分の手のトークンの数は、どの判断も同じ。違うのは、捨て牌・副露・候補の数。
    order = sorted(idx, key=lambda j: jobs[j][2]["n_discards"] + jobs[j][2]["n_melds"] + jobs[j][2]["n_cands"])
    n = max(1, min(most, len(order) // rows))
    size = -(-len(order) // n)
    return [order[i : i + size] for i in range(0, len(order), size)]


def _infer(
    jobs, nets: list[ZanNet], dims: list[int], device: torch.device, meter: dict | None = None, half: bool = False
) -> dict:
    """モデルごとにまとめて推論し、選んだ候補・その対数確率・価値を返す。`half` が真なら、GPU の推論を半精度で行う。"""
    half = half and device.type == "cuda"
    chosen: dict[tuple[int, int], tuple] = {}
    by_net: dict[int, list[int]] = {}
    for j, (t, pid, _) in enumerate(jobs):
        by_net.setdefault(t.seats[pid], []).append(j)
    with torch.no_grad():
        for net_id, idx in ((net_id, group) for net_id, all_idx in by_net.items() for group in _groups(all_idx, jobs)):
            start = time.perf_counter()
            batch = collate([jobs[j][2] for j in idx], dims, device)
            _tick(meter, "collate", start, device)
            start = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                logits, values = nets[net_id](batch)
            logits, values = logits.float(), values.float()
            _tick(meter, "forward", start, device)
            start = time.perf_counter()
            greedy = torch.tensor([jobs[j][0].greedy for j in idx], device=device)
            cs, lps, vs = pick(logits, values, greedy)
            for j, c, lp, v in zip(idx, cs, lps, vs):
                t, pid, inp = jobs[j]
                chosen[(id(t), pid)] = (inp, c, lp, v)
            _tick(meter, "pick", start)
    return chosen


def _actions(t: Table, chosen: dict, meter: dict | None = None) -> dict:
    """1つの卓の、いま渡す行動を決める（選んだ候補、2段の行動の2つ目、1つしか選べない行動）。残す判断は、記録する。"""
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
        if _forced(t, pid, legal):
            actions[pid] = legal[0]
            t.pending.pop(pid, None)
            if meter is not None:
                meter["forced"] = meter.get("forced", 0) + 1
            continue
        inp, c, lp, v = chosen[(id(t), pid)]
        _, first, second = inp["candidates"][c]
        actions[pid] = first
        if second is not None:
            t.pending[pid] = second
        if _recorded(t, pid):
            t.traces[pid].decisions.append(
                Decision(inp, c, lp, (v[0], v[1]), inp["progress"], t.kyoku, _bonus(t.env)[pid])
            )
    return actions


def _after_step(t: Table) -> None:
    """卓を進めた後：局の区切りと終わりを記録する。"""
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


def _advance(tables: list[Table], chosen: dict, workers: int = 0, meter: dict | None = None) -> None:
    """終わっていない卓に行動を渡して進め、局の区切りと終わりを記録する。卓を進める処理は、本体の側でまとめて、
    コアの数だけ並列に行う。"""
    live = [t for t in tables if not t.done]
    moving, actions = [], []
    for t in live:
        a = _actions(t, chosen, meter)
        if a:
            moving.append(t)
            actions.append(a)
    start = time.perf_counter()
    for t, obs in zip(moving, zan_step_batch([t.env for t in moving], actions, workers)):
        t.obs = obs
    _tick(meter, "step", start)
    for t in live:
        _after_step(t)


def play(
    tables: list[Table],
    nets: list[ZanNet],
    dims: list[int],
    device: torch.device,
    rng: random.Random,
    workers: int = 0,
    meter: dict | None = None,
    half: bool = False,
) -> None:
    """卓をすべて終わりまで進める。`workers` は、入力の計算と卓を進める処理を並列にする数
    （0 なら、使えるコアの全部）。"""
    while not all(t.done for t in tables):
        chosen = _infer(_gather(tables, workers, meter), nets, dims, device, meter, half)
        _advance(tables, chosen, workers, meter)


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
