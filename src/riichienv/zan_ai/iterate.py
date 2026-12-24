"""ザンルールの新しい学習の、1回の反復を通す流れ（docs/sanma_zan_ai_design.md 5.2・5.8・6章・6.2）。

    python -m riichienv.zan_ai.iterate --run RUN --iterations 1

反復 t は、次の4段を順に行い、段ごとに終わった印（.done）を書く。途中で止まっても、同じコマンドで
終わった段（2段目は終わった塊）を飛ばして続きから再開できる。

1. 局の終わりの値を決める（いまは初めの精算値を使う）。
2. 版 t の重みで本線を打ち、打ち直しでデータを塊ごとに集める（`collect.py`）。
3. 版 t の重みから、集めたデータで学習する（`fit.py`）。
4. 版 t+1 として保存し、前の版（版 t）と打ち比べて記録する（`stats.py`）。
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from riichienv import SanmaRule, zan_step_batch

from . import aux_head, collect, endval, fit, luck, play, stats
from .model import ZanValueNet, best, collate
from .train import input_dims, pick_device

DISCARD_PLAIN_KINDS = ("discard_early", "discard_mid", "discard_late")


@dataclass
class IterConfig:
    # --- モデル ---
    width: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 512

    # --- 対局・収集 ---
    game_mode: str = "3p-red-half"
    rule: str = "zan"
    seed: int = 0
    workers: int = 0
    max_active: int = 1024
    half: bool = True
    random_rate: float = collect.DEFAULT_RANDOM_RATE
    chunk_size: int = 256
    games_override: int = 0  # 0 なら設計書 5.2 の表の半荘数。試験用に上書きしたいときだけ正の数
    keep_data_iters: int = 0

    # --- 学習（設計書 5.8） ---
    batch_size: int = 4096
    micro_batch: int = 512
    max_steps: int = 2000
    lr_peak: float = 0.0012
    lr_min: float = 0.00006
    warmup_share: float = 0.05
    max_grad_norm: float = 0.5

    # --- 局の終わりの値の学習（設計書 4.4） ---
    endval_min_games: int = 8192

    # --- 評価（前の版との打ち比べ。設計書 6章） ---
    eval_walls: int = 341
    eval_seed: int = 1_000_000_000_000
    device: str = "auto"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> IterConfig:
        data = json.loads(text)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def games_for_iteration(iteration: int, override: int = 0) -> int:
    """反復 t で打つ本線の半荘の数（設計書 5.2）。"""
    if override > 0:
        return override
    if iteration <= 8:
        return 8192
    if iteration <= 16:
        return 16384
    if iteration <= 24:
        return 32768
    return 65536


def lr_at(step: int, total_steps: int, k: float, lr_peak: float, lr_min: float, warmup_share: float) -> float:
    """学習のステップ `step`（0始まり）での学習率（設計書 5.8）。"""
    warmup = max(1, int(math.ceil(total_steps * warmup_share)))
    if step < warmup:
        lr = lr_peak * (step + 1) / warmup
    else:
        rem = max(1, total_steps - warmup)
        progress = min(1.0, (step - warmup) / rem)
        lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * progress))
    if k < 0.25:
        lr *= k / 0.25
    return lr


def _prepare_minibatch(
    recs: list[dict], dims: list[int], device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = collate([r["inputs"] for r in recs], dims, device)
    b = len(recs)
    n_c = batch["cands"].shape[1]
    measured = torch.zeros((b, n_c), dtype=torch.bool, device=device)
    vals = torch.zeros((b, n_c), dtype=torch.float32, device=device)
    lams = torch.empty(b, dtype=torch.float32, device=device)
    for i, r in enumerate(recs):
        m = len(r["measured"])
        measured[i, :m] = torch.tensor(r["measured"], dtype=torch.bool, device=device)
        vals[i, :m] = torch.tensor(r["values"], dtype=torch.float32, device=device) / fit.SCALE
        lams[i] = fit.LAMBDA_DISCARD if r["kind"] in DISCARD_PLAIN_KINDS else fit.LAMBDA_OTHER
    return batch, measured, vals, lams


def _release_ram() -> None:
    """使い終わった Python/CUDA/OS ヒープのメモリを明示的に解放する。"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def _truncate_and_remove_file(path: Path) -> None:
    """巨大ファイルがドライブのゴミ箱やキャッシュに残らないよう、0 バイトに空にしてから消す。"""
    if not path.exists():
        return
    try:
        if path.is_file() and path.stat().st_size > 0:
            with path.open("wb"):
                pass
    except OSError:
        pass
    path.unlink(missing_ok=True)


def _truncate_and_remove_dir(path: Path) -> None:
    """ディレクトリ内の全ファイルを 0 バイトにしてから削除する。"""
    if not path.exists():
        return
    for item in path.rglob("*"):
        if item.is_file():
            _truncate_and_remove_file(item)
    shutil.rmtree(path, ignore_errors=True)


def _train_step(
    net: ZanValueNet,
    frozen: ZanValueNet,
    opt: torch.optim.Optimizer,
    mb: list[dict],
    dims: list[int],
    device: torch.device,
    k: float,
    lr: float,
    micro: int,
    max_grad_norm: float,
) -> float:
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad()
    step_loss = 0.0
    n_mb = len(mb)
    for m_start in range(0, n_mb, micro):
        sub = mb[m_start : m_start + micro]
        batch, measured, vals, lams = _prepare_minibatch(sub, dims, device)
        with torch.no_grad():
            teach = fit.teaching(frozen(batch), vals, k)
        s, opp_pred, outcome_pred = net.forward_with_aux(batch, measured)
        main_l = fit.loss(s, teach, measured, lams, k, batch["cand_kind"])
        aux_l = aux_head.aux_loss(opp_pred, outcome_pred, sub, measured, batch["cand_kind"], device)
        val = (main_l + k * aux_l) * (len(sub) / n_mb)
        val.backward()
        step_loss += float(val.item())
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
    opt.step()
    return step_loss


def _eval_val_chunk(
    net: ZanValueNet,
    frozen: ZanValueNet,
    val_recs: list[dict],
    dims: list[int],
    device: torch.device,
    k: float,
    micro: int,
) -> tuple[float, int]:
    v_sum = 0.0
    v_count = 0
    was_training = net.training
    net.eval()
    with torch.no_grad():
        for start in range(0, len(val_recs), micro):
            sub = val_recs[start : start + micro]
            batch, measured, vals, lams = _prepare_minibatch(sub, dims, device)
            teach = fit.teaching(frozen(batch), vals, k)
            s = net(batch, measured)
            v_sum += float(fit.loss(s, teach, measured, lams, k, batch["cand_kind"]).item()) * len(sub)
            v_count += len(sub)
    if was_training:
        net.train()
    return v_sum, v_count


def _fit_luck_from_dir(chunk_paths: list[Path]) -> tuple[luck.LuckModel, int, int]:
    acc = luck.LuckAccumulator()
    n_train = 0
    n_val = 0
    for path in chunk_paths:
        recs = collect.load_chunk_payload(path)["records"]
        acc.add_records(recs)
        for r in recs:
            if r["is_val"]:
                n_val += 1
            else:
                n_train += 1
        del recs
    model = acc.fit()
    del acc
    _release_ram()
    return model, n_train, n_val


def train_one_iteration_from_dir(
    net: ZanValueNet,
    data_dir: Path,
    dims: list[int],
    device: torch.device,
    iteration: int,
    cfg: IterConfig,
    r_prev: float = 0.0,
) -> dict:
    """塊を1つずつ読みながら学習し、1反復分のメモリ消費を一定に抑える。"""
    k = fit.gain(iteration, r_prev)
    chunk_paths = collect.iter_chunk_paths(data_dir)
    luck_model, n_train, n_val = _fit_luck_from_dir(chunk_paths)
    if n_train == 0:
        return {
            "k": k,
            "luck_r": 0.0,
            "steps": 0,
            "train_records": 0,
            "val_records": n_val,
            "train_loss": 0.0,
            "val_loss": None,
        }

    frozen = ZanValueNet(dims, cfg.width, cfg.layers, cfg.heads, cfg.ff).to(device)
    frozen.load_state_dict(net.state_dict())
    frozen.eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr_peak, weight_decay=0.0)
    rng = np.random.default_rng(cfg.seed + iteration)
    total_steps = min(cfg.max_steps, math.ceil(n_train / cfg.batch_size))
    micro = max(1, min(cfg.batch_size, cfg.micro_batch))

    net.train()
    step, loss_sum, v_sum, v_count, var_before, var_after = 0, 0.0, 0.0, 0, 0.0, 0.0
    buf: list[dict] = []

    for c_idx in rng.permutation(len(chunk_paths)):
        recs = collect.load_chunk_payload(chunk_paths[int(c_idx)])["records"]
        adj, vb, va = luck_model.adjust_records(recs)
        var_before += vb
        var_after += va
        c_val = [r for r in adj if r["is_val"]]
        c_train = [r for r in adj if not r["is_val"]]
        del recs, adj
        if c_val:
            vs, vc = _eval_val_chunk(net, frozen, c_val, dims, device, k, micro)
            v_sum += vs
            v_count += vc
        if c_train:
            order = rng.permutation(len(c_train))
            buf.extend(c_train[int(i)] for i in order)
        del c_val, c_train
        while len(buf) >= cfg.batch_size and step < total_steps:
            mb, buf = buf[: cfg.batch_size], buf[cfg.batch_size :]
            lr = lr_at(step, total_steps, k, cfg.lr_peak, cfg.lr_min, cfg.warmup_share)
            loss_sum += _train_step(net, frozen, opt, mb, dims, device, k, lr, micro, cfg.max_grad_norm)
            step += 1

    if buf and step < total_steps:
        lr = lr_at(step, total_steps, k, cfg.lr_peak, cfg.lr_min, cfg.warmup_share)
        loss_sum += _train_step(net, frozen, opt, buf, dims, device, k, lr, micro, cfg.max_grad_norm)
        step += 1
    buf.clear()
    del frozen, opt
    _release_ram()

    eff_r = max(0.0, 1.0 - var_after / var_before) if var_before > 1e-12 else 0.0
    return {
        "k": k,
        "luck_r": eff_r,
        "steps": step,
        "train_records": n_train,
        "val_records": n_val,
        "train_loss": loss_sum / max(1, step),
        "val_loss": v_sum / v_count if v_count > 0 else None,
    }


def train_one_iteration(
    net: ZanValueNet,
    records: list[dict],
    dims: list[int],
    device: torch.device,
    iteration: int,
    cfg: IterConfig,
    r_prev: float = 0.0,
) -> dict:
    """集めたデータで、運の分を引いた実測値と補助出力を使って版 t の重みから1周ぶん学ぶ（設計書 5.7〜5.9）。"""
    k = fit.gain(iteration, r_prev)
    adjusted, eff_r = luck.apply_luck_adjustment(records)
    train_recs = [r for r in adjusted if not r["is_val"]]
    val_recs = [r for r in adjusted if r["is_val"]]
    frozen = ZanValueNet(dims, cfg.width, cfg.layers, cfg.heads, cfg.ff).to(device)
    frozen.load_state_dict(net.state_dict())
    frozen.eval()

    if not train_recs:
        return {
            "k": k,
            "luck_r": eff_r,
            "steps": 0,
            "train_records": 0,
            "val_records": len(val_recs),
            "train_loss": 0.0,
            "val_loss": None,
        }

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr_peak, weight_decay=0.0)
    rng = np.random.default_rng(cfg.seed + iteration)
    order = rng.permutation(len(train_recs))
    total_steps = min(cfg.max_steps, math.ceil(len(train_recs) / cfg.batch_size))
    micro = max(1, min(cfg.batch_size, cfg.micro_batch))

    net.train()
    loss_sum = 0.0
    for step in range(total_steps):
        lr = lr_at(step, total_steps, k, cfg.lr_peak, cfg.lr_min, cfg.warmup_share)
        start = step * cfg.batch_size
        mb = [train_recs[int(i)] for i in order[start : start + cfg.batch_size]]
        loss_sum += _train_step(net, frozen, opt, mb, dims, device, k, lr, micro, cfg.max_grad_norm)

    val_loss = None
    if val_recs:
        v_sum, v_count = _eval_val_chunk(net, frozen, val_recs, dims, device, k, micro)
        val_loss = v_sum / max(1, v_count)

    return {
        "k": k,
        "luck_r": eff_r,
        "steps": total_steps,
        "train_records": len(train_recs),
        "val_records": len(val_recs),
        "train_loss": loss_sum / max(1, total_steps),
        "val_loss": val_loss,
    }


def play_value(
    tables: list[play.Table],
    nets: list[ZanValueNet],
    dims: list[int],
    device: torch.device,
    workers: int = 0,
    half: bool = True,
) -> None:
    """`ZanValueNet` どうしの対局を、数が最も高い候補（同点は順位つき）で終わりまで進める。"""
    half = half and device.type == "cuda"
    while not all(t.done for t in tables):
        jobs = play._gather(tables, workers)
        chosen: dict[tuple[int, int], tuple[dict, int]] = {}
        by_net: dict[int, list[int]] = {}
        for j, (t, pid, _) in enumerate(jobs):
            by_net.setdefault(t.seats[pid], []).append(j)
        with torch.no_grad():
            for net_id, idx in (
                (nid, group) for nid, all_idx in by_net.items() for group in play._groups(all_idx, jobs)
            ):
                batch = collate([jobs[j][2] for j in idx], dims, device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                    s = nets[net_id](batch)
                cs = best(s.float(), batch["cand_tie"]).tolist()
                for j, c in zip(idx, cs):
                    t, pid, inp = jobs[j]
                    chosen[(id(t), pid)] = (inp, c)
        live = [t for t in tables if not t.done]
        moving, actions_list = [], []
        for t in live:
            actions = {}
            for pid in sorted(t.obs):
                legal = t.obs[pid].legal_actions()
                if not legal:
                    continue
                auto = play._auto_second(t, pid, legal)
                if auto is not None:
                    actions[pid] = auto
                    t.pending.pop(pid, None)
                    continue
                if len(legal) == 1:
                    actions[pid] = legal[0]
                    t.pending.pop(pid, None)
                    continue
                inp, c = chosen[(id(t), pid)]
                _, first, second = inp["candidates"][c]
                actions[pid] = first
                if second is not None:
                    t.pending[pid] = second
            if actions:
                moving.append(t)
                actions_list.append(actions)
        if moving:
            for t, obs in zip(moving, zan_step_batch([t.env for t in moving], actions_list, workers)):
                t.obs = obs
        for t in live:
            play._after_step(t)


def evaluate_against_prev(
    new_net: ZanValueNet,
    prev_net: ZanValueNet,
    against_name: str,
    iteration: int,
    rule: SanmaRule,
    dims: list[int],
    device: torch.device,
    cfg: IterConfig,
) -> dict:
    """新しい版と前の版で、同じ山で新1人・旧2人の3席を回して打ち比べる（設計書 6章）。"""
    new_net.eval()
    prev_net.eval()
    nets = [new_net, prev_net]
    all_tables: list[play.Table] = []
    for w in range(cfg.eval_walls):
        seed = play.table_seed(cfg.eval_seed, w)
        setup = [0, 1, 1]
        for rot in range(3):
            seats = setup[rot:] + setup[:rot]
            all_tables.append(play.new_table(rule, cfg.game_mode, seed, seats, False, True))
    # メモリ上限（max_active）ごとにまとめて並列に対局する。
    for start in range(0, len(all_tables), max(3, cfg.max_active)):
        play_value(all_tables[start : start + max(3, cfg.max_active)], nets, dims, device, cfg.workers, cfg.half)

    groups = []
    for w in range(cfg.eval_walls):
        chunk = all_tables[w * 3 : (w + 1) * 3]
        vals = [t.env.chips()[t.seats.index(0)] for t in chunk]
        groups.append(float(np.mean(vals)))
    g = np.array(groups, dtype=np.float64)
    half_ci = 1.96 * g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else float("nan")
    out = {
        "update": iteration,
        "against": against_name,
        "walls": len(g),
        "chips_per_new_seat": float(g.mean()),
        "ci95_low": float(g.mean() - half_ci),
        "ci95_high": float(g.mean() + half_ci),
    }
    out.update(stats.collect(all_tables, rule))
    return out


def _write_done(path: Path, text: str = "ok\n") -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class IterRunner:
    """新しい学習の反復を管理し、4段ごとに終わった印を書きながら進める（設計書 5.2・6.2）。"""

    def __init__(self, run: Path, cfg: IterConfig):
        self.run = run
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.rule = play.make_rule(cfg.rule)
        self.dims = input_dims(self.rule)
        self.versions_dir = run / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(cfg.to_json(), encoding="utf-8")
        # 版1（学習前の重み）がまだなければ作る。
        v1 = self.version_path(1)
        if not v1.exists():
            torch.manual_seed(cfg.seed)
            net = self._new_net()
            tmp = v1.with_suffix(".pt.tmp")
            torch.save(net.state_dict(), tmp)
            tmp.replace(v1)
        # 起動時に、学習まで完了済みの過去反復の収集データを即座に掃除する。
        self._cleanup_completed_data()

    def _new_net(self) -> ZanValueNet:
        c = self.cfg
        return ZanValueNet(self.dims, c.width, c.layers, c.heads, c.ff).to(self.device)

    def version_path(self, version: int) -> Path:
        return self.versions_dir / f"ver_{version:07d}.pt"

    def load_version(self, version: int) -> ZanValueNet:
        net = self._new_net()
        net.load_state_dict(torch.load(self.version_path(version), map_location=self.device, weights_only=False))
        net.eval()
        return net

    def next_iteration(self) -> int:
        """まだ4段目が終わっていない最初の反復番号（1始まり）。"""
        t = 1
        while (self.run / f"iter_{t:06d}" / "stage4_eval.done").exists():
            t += 1
        return t

    def _cleanup_old_data(self, current_iter: int) -> None:
        cutoff = current_iter - self.cfg.keep_data_iters
        for t in range(1, cutoff + 1):
            t_dir = self.run / f"iter_{t:06d}"
            data_dir = t_dir / "data"
            if data_dir.exists() and (t_dir / "stage3_train.done").exists():
                _truncate_and_remove_dir(data_dir)

    def _cleanup_completed_data(self) -> None:
        done_iters = [
            int(p.name.split("_")[1])
            for p in self.run.glob("iter_*")
            if p.is_dir() and (p / "stage3_train.done").exists()
        ]
        if done_iters:
            self._cleanup_old_data(max(done_iters))

    def _run_stage4(self, iteration: int, t_dir: Path, log_row: dict, times: dict[str, float]) -> None:
        s4 = t_dir / "stage4_eval.done"
        if s4.exists():
            return
        a = time.perf_counter()
        next_v = self.version_path(iteration + 1)
        if not next_v.exists():
            tmp = next_v.with_suffix(".pt.tmp")
            shutil.copyfile(t_dir / "trained.pt", tmp)
            tmp.replace(next_v)
        ev = evaluate_against_prev(
            self.load_version(iteration + 1),
            self.load_version(iteration),
            self.version_path(iteration).name,
            iteration,
            self.rule,
            self.dims,
            self.device,
            self.cfg,
        )
        times["stage4_s"] = round(time.perf_counter() - a, 2)
        log_row["times"] = times
        _append_jsonl(self.run / "eval.jsonl", ev)
        _append_jsonl(self.run / "log.jsonl", log_row)
        _write_done(s4)
        _truncate_and_remove_file(t_dir / "trained.pt")
        self._cleanup_old_data(iteration)
        _release_ram()

    def _load_past_end_states(self, up_to_iter: int) -> list[tuple[int, list[dict]]]:
        out: list[tuple[int, list[dict]]] = []
        for t in range(1, up_to_iter):
            p = self.run / f"iter_{t:06d}" / "end_states.pt"
            if p.exists():
                out.append((t, torch.load(p, map_location="cpu", weights_only=False)))
        return out

    def _prev_luck_r(self, iteration: int, switched_from_initial: bool) -> float:
        if iteration <= 1 or switched_from_initial:
            return 0.0
        p = self.run / f"iter_{iteration - 1:06d}" / "stage3_train.json"
        if not p.exists():
            return 0.0
        return float(json.loads(p.read_text(encoding="utf-8")).get("luck_r", 0.0))

    def _run_stage1(
        self, iteration: int, t_dir: Path, times: dict[str, float]
    ) -> tuple[endval.EndValueNet | None, dict]:
        endval_dir = self.run / "endval"
        s1 = t_dir / "stage1_endval.done"
        s1_meta = t_dir / "stage1_endval.json"
        if not s1.exists():
            a = time.perf_counter()
            active_ev, ev_info = endval.step_endval_stage1(
                endval_dir,
                iteration,
                self._load_past_end_states(iteration),
                self.device,
                min_games=self.cfg.endval_min_games,
                seed=self.cfg.seed,
            )
            times["stage1_s"] = round(time.perf_counter() - a, 2)
            _write_done(s1_meta, json.dumps(ev_info, ensure_ascii=False))
            _write_done(s1)
            return active_ev, ev_info
        ev_info = json.loads(s1_meta.read_text(encoding="utf-8"))
        return endval.load_endval_net(endval_dir, ev_info["active_endval"], self.device), ev_info

    def run_iteration(
        self,
        iteration: int,
        sample_rates: dict[str, float] | None = None,
        rollin_rates: dict[str, float] | None = None,
    ) -> dict:
        """反復 `iteration` の4段を実行する（終わった段は飛ばす）。"""
        t_dir = self.run / f"iter_{iteration:06d}"
        t_dir.mkdir(parents=True, exist_ok=True)
        data_dir = t_dir / "data"
        times: dict[str, float] = {}

        # --- 1段目：局の終わりの値を決める（見張り・採点・切り替え・学習。設計書 4.4） ---
        active_ev, ev_info = self._run_stage1(iteration, t_dir, times)

        # --- 2段目：版 t でデータを集める（塊ごとの再開つき） ---
        s2 = t_dir / "stage2_collect.done"
        s2_meta = t_dir / "stage2_collect.json"
        if not s2.exists():
            a = time.perf_counter()
            c_stats = collect.collect_chunks(
                out_dir=data_dir,
                net=self.load_version(iteration),
                rule=self.rule,
                dims=self.dims,
                device=self.device,
                iteration=iteration,
                n_games=games_for_iteration(iteration, self.cfg.games_override),
                chunk_size=self.cfg.chunk_size,
                train_seed=self.cfg.seed,
                game_mode=self.cfg.game_mode,
                workers=self.cfg.workers,
                max_active=self.cfg.max_active,
                half=self.cfg.half,
                random_rate=self.cfg.random_rate,
                sample_rates=sample_rates,
                rollin_rates=rollin_rates,
                end_value_fn=endval.make_end_value_fn(active_ev, self.device),
            )
            es_tmp = (t_dir / "end_states.pt").with_suffix(".pt.tmp")
            torch.save(collect.load_chunk_end_states(data_dir), es_tmp)
            es_tmp.replace(t_dir / "end_states.pt")
            times["stage2_s"] = round(time.perf_counter() - a, 2)
            _write_done(s2_meta, json.dumps(c_stats, ensure_ascii=False))
            _write_done(s2)
        else:
            c_stats = json.loads(s2_meta.read_text(encoding="utf-8"))

        # --- 3段目：版 t の重みから学習する（運の分の引き算＋補助出力） ---
        s3 = t_dir / "stage3_train.done"
        s3_meta = t_dir / "stage3_train.json"
        trained_path = t_dir / "trained.pt"
        if not s3.exists():
            a = time.perf_counter()
            net = self.load_version(iteration)
            r_prev = self._prev_luck_r(iteration, bool(ev_info.get("switched_from_initial")))
            t_stats = train_one_iteration_from_dir(
                net, data_dir, self.dims, self.device, iteration, self.cfg, r_prev=r_prev
            )
            tmp = trained_path.with_suffix(".pt.tmp")
            torch.save(net.state_dict(), tmp)
            tmp.replace(trained_path)
            times["stage3_s"] = round(time.perf_counter() - a, 2)
            _write_done(s3_meta, json.dumps(t_stats, ensure_ascii=False))
            _write_done(s3)
            del net
            self._cleanup_old_data(iteration)
            _release_ram()
        else:
            t_stats = json.loads(s3_meta.read_text(encoding="utf-8"))

        # --- 4段目：版 t+1 を保存し、前の版と打ち比べる ---
        log_row = {"iteration": iteration, **ev_info, **c_stats, **t_stats, "times": times}
        self._run_stage4(iteration, t_dir, log_row, times)
        return log_row


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for f in fields(IterConfig):
        if isinstance(f.default, bool):
            parser.add_argument("--" + f.name, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            parser.add_argument("--" + f.name, type=type(f.default), default=None)


def apply_arguments(cfg: IterConfig, args: argparse.Namespace) -> IterConfig:
    for f in fields(IterConfig):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="ザンルールの対局AIの新しい学習（反復）")
    ap.add_argument("--run", required=True)
    ap.add_argument("--iterations", type=int, required=True, help="この回に行う反復の数")
    add_arguments(ap)
    args = ap.parse_args(argv)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    cfg_path = run / "config.json"
    cfg = IterConfig.from_json(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else IterConfig()
    cfg = apply_arguments(cfg, args)
    runner = IterRunner(run, cfg)
    start = runner.next_iteration()
    for t in range(start, start + args.iterations):
        row = runner.run_iteration(t)
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
