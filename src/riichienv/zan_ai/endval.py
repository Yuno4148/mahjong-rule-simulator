"""局の終わりの値を学ぶネットと、切り替え・見張り（docs/sanma_zan_ai_design.md 4.4）。

半荘が続いている局の終わりから、半荘の終わりまでに各席が得るチップの見込みを、小さいネット（幅 128 が2段）で
学ぶ。反復の初め（1段目）に、前の反復の本線の半荘で採点して切り替え・見張りを行い、次の候補の重みを学ぶ。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from riichienv import ActionType, RiichiEnv

# 入力の幅：場風2 + 局数6 + 相対親3 + 本場1 + 供託1 + 残り局数1 + オーラス選択1
#          + 各席（持ち点1 + 着順3）× 3 + 点差3 = 30。
ENDVAL_DIM = 30
STARTING_SCORE = 50000
SCORE_UNIT = 10000.0


def _places(scores: list[int], start_oya: int) -> list[int]:
    order = sorted(range(3), key=lambda s: (-scores[s], (s - start_oya) % 3))
    out = [0, 0, 0]
    for rank, s in enumerate(order, start=1):
        out[s] = rank
    return out


def extract_end_state(env: RiichiEnv, obs: dict) -> dict:
    """局の結果が決まった時点（まだ半荘が続いているとき）の卓の情報を抜き出す。"""
    is_all_last_choice = any(
        a.action_type in (ActionType.CONTINUE_GAME, ActionType.END_GAME)
        for o in obs.values()
        for a in o.legal_actions()
    )
    scores = [int(x) for x in env.scores()]
    # 起親は、最初の start_kyoku の親（取れなければ 0）。
    start_oya = 0
    for ev in env.mjai_log:
        if ev.get("type") == "start_kyoku":
            start_oya = int(ev.get("oya", 0))
            break
    wind = int(env.round_wind)
    oya = int(env.oya)
    kyoku_idx = min(5, max(0, wind * 3 + (oya - start_oya) % 3))
    rem_rounds = max(1, 6 - kyoku_idx)
    settle = env.zan_settlement_now()
    return {
        "wind": wind,
        "kyoku_idx": kyoku_idx,
        "oya": oya,
        "start_oya": start_oya,
        "honba": int(env.honba),
        "riichi_sticks": int(env.riichi_sticks),
        "scores": scores,
        "rem_rounds": rem_rounds,
        "is_all_last_choice": is_all_last_choice,
        "settle_now": [float(x) for x in settle] if settle is not None else None,
        "chips_before": [int(x) for x in env.zan_chips()["total"]],
    }


def encode_end_state(state: dict, me: int) -> list[float]:
    """見る席 `me` から見た入力ベクトル（幅 `ENDVAL_DIM`）。"""
    scores = state["scores"]
    pl = _places(scores, state["start_oya"])
    out = [0.0] * ENDVAL_DIM
    out[min(1, max(0, state["wind"]))] = 1.0
    out[2 + min(5, max(0, state["kyoku_idx"]))] = 1.0
    out[8 + (state["oya"] - me) % 3] = 1.0
    out[11] = state["honba"] / 5.0
    out[12] = state["riichi_sticks"] / 4.0
    out[13] = state["rem_rounds"] / 6.0
    out[14] = 1.0 if state["is_all_last_choice"] else 0.0
    pos = 15
    rel_scores = []
    for k in range(3):
        s = (me + k) % 3
        rel_scores.append(scores[s])
        out[pos] = (scores[s] - STARTING_SCORE) / SCORE_UNIT
        out[pos + 1 + (pl[s] - 1)] = 1.0
        pos += 4
    out[27] = (rel_scores[0] - rel_scores[1]) / SCORE_UNIT
    out[28] = (rel_scores[0] - rel_scores[2]) / SCORE_UNIT
    out[29] = (rel_scores[1] - rel_scores[2]) / SCORE_UNIT
    return out


def encode_all_seats(states: list[dict]) -> np.ndarray:
    """N 件の局の終わりを `(N, 3, ENDVAL_DIM)` の float32 配列にする。"""
    if not states:
        return np.zeros((0, 3, ENDVAL_DIM), dtype=np.float32)
    arr = np.empty((len(states), 3, ENDVAL_DIM), dtype=np.float32)
    for i, st in enumerate(states):
        for s in range(3):
            arr[i, s] = encode_end_state(st, s)
    return arr


class EndValueNet(nn.Module):
    """局の終わりの値を出す小さいネット（幅 128 が2段。3席の合計が0になるように平均を引く）。"""

    def __init__(self, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ENDVAL_DIM, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """`x`: (B, 3, ENDVAL_DIM) → 戻り値: (B, 3)（各行の和は 0）。"""
        raw = self.net(x).squeeze(-1)
        return raw - raw.mean(dim=-1, keepdim=True)


def predict_states(net: EndValueNet | None, states: list[dict], device: torch.device) -> np.ndarray:
    """`net` が None なら初めの精算値、そうでなければネットの予測 `(N, 3)` を返す。"""
    if not states:
        return np.zeros((0, 3), dtype=np.float32)
    if net is None:
        return np.array([st["settle_now"] or [0.0, 0.0, 0.0] for st in states], dtype=np.float32)
    net.eval()
    x = torch.from_numpy(encode_all_seats(states)).to(device)
    out = []
    with torch.no_grad():
        for start in range(0, len(states), 4096):
            out.append(net(x[start : start + 4096]).cpu().numpy())
    return np.concatenate(out, axis=0)


def _initial_settlement(env: RiichiEnv) -> list[float]:
    if env.done():
        return [float(x) for x in env.zan_chips()["settle"]]
    settle = env.zan_settlement_now()
    if settle is None:
        raise RuntimeError(f"精算の表にない持ち点で局の終わりの値が出ない：{env.scores()}")
    return [float(x) for x in settle]


def make_end_value_fn(net: EndValueNet | None, device: torch.device):
    """`collect.collect_games` に渡す `end_value_fn(env)` を作る。"""
    if net is None:
        return _initial_settlement

    net.eval()

    def fn(env: RiichiEnv) -> list[float]:
        if env.done():
            return [float(x) for x in env.zan_chips()["settle"]]
        obs = env.get_observations()
        st = extract_end_state(env, obs)
        x = torch.from_numpy(encode_all_seats([st])).to(device)
        with torch.no_grad():
            return net(x)[0].cpu().tolist()

    return fn


def score_mse_by_game(preds: np.ndarray, targets: np.ndarray, game_ids: list[int]) -> dict[int, float]:
    """半荘ごとの平均二乗誤差（席ごと）を返す。"""
    sq = ((preds - targets) ** 2).mean(axis=1)
    sums: dict[int, list[float]] = {}
    for gid, val in zip(game_ids, sq.tolist()):
        sums.setdefault(gid, []).append(val)
    return {gid: float(np.mean(vs)) for gid, vs in sums.items()}


def compare_models(
    cand_net: EndValueNet | None,
    curr_net: EndValueNet | None,
    states: list[dict],
    device: torch.device,
) -> tuple[float, float, float, float]:
    """候補と現在を採点し、(候補のMSE, 現在のMSE, 差=候補-現在, 標準誤差) を返す。"""
    targets = np.array([st["target"] for st in states], dtype=np.float32)
    gids = [st["game_id"] for st in states]
    p_cand = predict_states(cand_net, states, device)
    p_curr = predict_states(curr_net, states, device)
    m_cand = score_mse_by_game(p_cand, targets, gids)
    m_curr = score_mse_by_game(p_curr, targets, gids)
    keys = sorted(m_cand)
    diffs = np.array([m_cand[k] - m_curr[k] for k in keys], dtype=np.float64)
    cand_mean = float(np.mean([m_cand[k] for k in keys])) if keys else 0.0
    curr_mean = float(np.mean([m_curr[k] for k in keys])) if keys else 0.0
    diff_mean = float(diffs.mean()) if len(diffs) else 0.0
    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    return cand_mean, curr_mean, diff_mean, se


def monotonicity_violation_rate(
    net: EndValueNet | None,
    states: list[dict],
    device: torch.device,
    seed: int = 0,
    max_states: int = 4096,
) -> float:
    """持ち点の順の確かめ（設計書 4.4）。逆向きの割合を返す。初めの精算値は単調なので 0。"""
    if not states or net is None:
        return 0.0
    rng = random.Random(seed)
    idx = list(range(len(states)))
    if len(idx) > max_states:
        idx = rng.sample(idx, max_states)
    base_states = [states[i] for i in idx]
    base_pred = predict_states(net, base_states, device)

    perturbed: list[dict] = []
    meta: list[tuple[int, int, int]] = []
    for bi, st in enumerate(base_states):
        for delta in (1000, 4000, 12000):
            for donor in range(3):
                if st["scores"][donor] - delta <= 0:
                    continue
                for receiver in range(3):
                    if receiver == donor:
                        continue
                    sc = list(st["scores"])
                    sc[donor] -= delta
                    sc[receiver] += delta
                    perturbed.append(dict(st, scores=sc))
                    meta.append((bi, donor, receiver))
    if not perturbed:
        return 0.0
    pert_pred = predict_states(net, perturbed, device)
    bad = 0
    for (bi, donor, receiver), p_after in zip(meta, pert_pred):
        p_before = base_pred[bi]
        if p_after[receiver] < p_before[receiver] - 1e-6 or p_after[donor] > p_before[donor] + 1e-6:
            bad += 1
    return bad / len(meta)


def _build_endval_tensors(
    iter_states: list[tuple[int, list[dict]]],
    current_iter: int,
    half_life: float,
    device: torch.device,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    usable = []
    for t, sts in iter_states:
        if t <= 2 or not sts:
            continue
        age = max(0, (current_iter - 1) - t)
        w = 0.5 ** (age / max(0.25, half_life))
        if w >= 1.0 / 16.0:
            usable.append((t, w, sts))
    if not usable:
        return None, None, None, None, None
    recent_iters = {t for t, _, _ in sorted(usable, key=lambda x: x[0])[-2:]}
    train_x, train_y, train_w, val_x, val_y = [], [], [], [], []
    for t, w, sts in usable:
        enc = encode_all_seats(sts)
        tgt = np.array([s["target"] for s in sts], dtype=np.float32)
        for i, s in enumerate(sts):
            if t in recent_iters and (s["game_id"] % 16 == 0):
                val_x.append(enc[i])
                val_y.append(tgt[i])
            else:
                train_x.append(enc[i])
                train_y.append(tgt[i])
                train_w.append(w)
    if not train_x:
        return None, None, None, None, None
    tx = torch.from_numpy(np.stack(train_x)).to(device)
    ty = torch.from_numpy(np.stack(train_y)).to(device)
    tw = torch.tensor(train_w, dtype=torch.float32, device=device)
    vx = torch.from_numpy(np.stack(val_x)).to(device) if val_x else None
    vy = torch.from_numpy(np.stack(val_y)).to(device) if val_y else None
    return tx, ty, tw, vx, vy


def train_end_value_net(
    iter_states: list[tuple[int, list[dict]]],
    current_iter: int,
    device: torch.device,
    init_state_dict: dict | None = None,
    half_life: float = 1.0,
    batch_size: int = 4096,
    seed: int = 0,
) -> EndValueNet:
    """設計書 4.4 に従って局の終わりの値のネットを学習する。"""
    net = EndValueNet().to(device)
    if init_state_dict is not None:
        net.load_state_dict(init_state_dict)
    tx, ty, tw, vx, vy = _build_endval_tensors(iter_states, current_iter, half_life, device)
    if tx is None or ty is None or tw is None:
        return net

    lr = 0.0003 if init_state_dict is not None else 0.001
    max_epochs = 1 if init_state_dict is not None else 16
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed + current_iter)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    no_improve = 0
    n = len(tx)
    half_steps = max(1, (n // batch_size) // 2)

    for _ in range(max_epochs):
        order = torch.from_numpy(rng.permutation(n)).to(device)
        steps_in_epoch = 0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            net.train()
            pred = net(tx[idx])
            per_row = ((pred - ty[idx]) ** 2).mean(dim=-1)
            loss = (per_row * tw[idx]).sum() / tw[idx].sum().clamp(min=1e-8)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            steps_in_epoch += 1
            if vx is not None and vy is not None and (steps_in_epoch % half_steps == 0 or start + batch_size >= n):
                net.eval()
                with torch.no_grad():
                    v_loss = float(((net(vx) - vy) ** 2).mean().item())
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve == 2:
                        lr *= 0.5
                        for g in opt.param_groups:
                            g["lr"] = lr
                    elif no_improve >= 4:
                        net.load_state_dict(best_state)
                        return net
    if vx is not None:
        net.load_state_dict(best_state)
    return net


@dataclass
class EndValManagerState:
    """局の終わりの値の切り替えと見張りの状態（設計書 4.4）。"""

    active_name: str = "initial"  # "initial" またはモデルファイル名
    prev_name: str = "initial"
    pending_candidate: str | None = None
    half_life: float = 1.0
    stopped_retraining: bool = False
    rollback_until_iter: int = 0
    rollback_mse_floor: float | None = None
    watch_rows: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> EndValManagerState:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def load_endval_net(endval_dir: Path, name: str, device: torch.device) -> EndValueNet | None:
    if name == "initial":
        return None
    p = endval_dir / name
    if not p.exists():
        return None
    net = EndValueNet().to(device)
    net.load_state_dict(torch.load(p, map_location=device, weights_only=False))
    net.eval()
    return net


def _run_watch(
    mgr: EndValManagerState, endval_dir: Path, iteration: int, prev_states: list[dict], device: torch.device
) -> bool:
    """見張り（設計書 4.4）。悪化して戻した場合は True を返す。"""
    if not prev_states or mgr.active_name == mgr.prev_name:
        return False
    curr_net = load_endval_net(endval_dir, mgr.active_name, device)
    prev_net = load_endval_net(endval_dir, mgr.prev_name, device)
    curr_mse, _, diff, se = compare_models(curr_net, prev_net, prev_states, device)
    mgr.watch_rows.append({"iteration": iteration, "diff": diff, "se": se, "mse": curr_mse})
    if len(mgr.watch_rows) < 8 or len(mgr.watch_rows) % 8 != 0:
        return False
    block = mgr.watch_rows[-8:]
    avg_diff = float(np.mean([r["diff"] for r in block]))
    avg_se = math.sqrt(sum(r["se"] ** 2 for r in block)) / 8.0
    if avg_diff <= 2.0 * avg_se:
        mgr.half_life = min(mgr.half_life, 1.0)
        return False
    if mgr.half_life > 1.0:
        mgr.stopped_retraining = True
    else:
        mgr.half_life = 2.0
    recent = [h for h in mgr.history[-8:] if h.get("name")]
    if recent:
        best_h = min(recent, key=lambda h: h["mse"])
        mgr.prev_name = mgr.active_name
        mgr.active_name = best_h["name"]
        mgr.rollback_until_iter = iteration + 8
        mgr.rollback_mse_floor = best_h["mse"]
    return True


def _maybe_switch(
    mgr: EndValManagerState,
    endval_dir: Path,
    iteration: int,
    prev_states: list[dict],
    device: torch.device,
    seed: int,
) -> bool:
    """候補を採点して切り替える（設計書 4.4）。初めの値から学習した値へ切り替わったら True。"""
    if not prev_states or not mgr.pending_candidate:
        return False
    cand_net = load_endval_net(endval_dir, mgr.pending_candidate, device)
    curr_net = load_endval_net(endval_dir, mgr.active_name, device)
    cand_mse, _, diff, se = compare_models(cand_net, curr_net, prev_states, device)
    cand_mono = monotonicity_violation_rate(cand_net, prev_states, device, seed + iteration)
    curr_mono = monotonicity_violation_rate(curr_net, prev_states, device, seed + iteration)
    mono_ok = cand_mono <= max(curr_mono * 1.5, 0.005)
    floor_ok = (
        iteration > mgr.rollback_until_iter or mgr.rollback_mse_floor is None or cand_mse <= mgr.rollback_mse_floor + se
    )
    better = diff < -2.0 * se if mgr.active_name == "initial" else diff <= 2.0 * se
    switched_from_initial = False
    if mono_ok and floor_ok and better:
        switched_from_initial = mgr.active_name == "initial"
        mgr.prev_name = mgr.active_name
        mgr.active_name = mgr.pending_candidate
        mgr.history.append({"iteration": iteration, "name": mgr.active_name, "mse": cand_mse})
    mgr.pending_candidate = None
    return switched_from_initial


def step_endval_stage1(
    endval_dir: Path,
    iteration: int,
    iter_states: list[tuple[int, list[dict]]],
    device: torch.device,
    min_games: int = 8192,
    seed: int = 0,
) -> tuple[EndValueNet | None, dict]:
    """反復 t の1段目：見張り → 候補の採点と切り替え → 次の候補の学習（設計書 4.4）。"""
    endval_dir.mkdir(parents=True, exist_ok=True)
    state_path = endval_dir / "state.json"
    mgr = EndValManagerState.load(state_path)
    prev_states = next((sts for t, sts in iter_states if t == iteration - 1), [])

    rolled_back = _run_watch(mgr, endval_dir, iteration, prev_states, device)
    switched_from_initial = (
        False if rolled_back else _maybe_switch(mgr, endval_dir, iteration, prev_states, device, seed)
    )

    usable_games = len({s["game_id"] for t, sts in iter_states if t > 2 for s in sts})
    if not mgr.stopped_retraining and (mgr.active_name != "initial" or usable_games >= min_games) and usable_games > 0:
        curr_net = load_endval_net(endval_dir, mgr.active_name, device)
        init_sd = curr_net.state_dict() if curr_net is not None else None
        next_net = train_end_value_net(iter_states, iteration, device, init_sd, mgr.half_life, seed=seed)
        cand_name = f"endval_iter_{iteration:06d}.pt"
        tmp = (endval_dir / cand_name).with_suffix(".pt.tmp")
        torch.save(next_net.state_dict(), tmp)
        tmp.replace(endval_dir / cand_name)
        mgr.pending_candidate = cand_name

    mgr.save(state_path)
    active_net = load_endval_net(endval_dir, mgr.active_name, device)
    return active_net, {
        "active_endval": mgr.active_name,
        "switched_from_initial": switched_from_initial,
        "half_life": mgr.half_life,
        "stopped_retraining": mgr.stopped_retraining,
    }
