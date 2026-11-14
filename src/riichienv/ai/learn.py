"""本番のモデルの学習：押し引き・行動・価値の網を、局の成績から PPO で学ばせる（読みの網は固定）。

1回の更新：
1. 学習の対局（東風戦の割合 `learn_east_ratio`、残りは半荘戦。1局で打ち切らず、最後まで打つ）を `learn_games`
   卓打つ。学ぶ側の席（対局の番号を4で割った余り）は最新の重み。ほかの席は、局ごとに、確率 `learn_machine_prob`
   で全ツッパの機械（既定は0）、残りは確率 `learn_gen_prob` で過去の世代（その更新で選んだ `learn_gen_per_update`
   個のどれか）、そうでなければ最新の重み。最新の重みの席の判断の場面を、すべて学習に使う。
   割合 `learn_high_ratio` の卓は、牌譜から集めた、高い手が要る局の始まり（reads.py の `high_starts`。その席が
   アガって順位を上げるのに満貫以上が要る）から、その席を学ぶ側にして始める（世代の比べと目標の判定には使わない）。
   過去の世代は、新しいもの `learn_gen_recent` 個と、`learn_gen_old_every` 回ごとの古いもの最大 `learn_gen_old` 個を
   残す。
2. 局の成績（局の前後の成績の見込みの差。最後の局は確定の値）を `learn_reward_scale` で割り、局の終わりに返す。
   局の中は γ＝1、λ＝`learn_gae_lambda` で有利さを出す。有利さは、集めた場面すべてでならす。
3. PPO：押し引きの決定（取りに行くもの・相手ごとの放銃の許容・高打点の下限）と行動は、確率の比を別々に持ち、
   場面の有利さを共有する。価値の見積もりは1つ（別の網）。迷いを残す項は、決定と行動で重みを分ける。
   押し引きの決定に、こちらが決めた正解は与えない（規則の正解の損失は、2026-11-14 に外した。利用者の指摘：
   こちらが正解を作ると、その正解を目指してしまい、試行錯誤にならない）。
   方策の動き（確率の比 r について (r − 1) − log r の平均。負にならない。決定の分と行動の分を足す）は、
   各ミニバッチの重みを動かす前に測る。
   `learn_target_kl` を超えたら、その更新の残りは価値だけを学ぶ（押し引き・行動の網には勾配を作らないので、
   Adam の勢いでも動かない）。

評価（`evaluate`）は、学ぶ側1人と全ツッパの機械3人で、東風戦と半荘戦を打ち、成績の式の平均と順位の分布を出す。
いちばん確率の高いものを選ぶ評価と、確率どおりに選ぶ評価の両方を出す。

    python -m riichienv.ai.learn --run RUN --updates N [--resume] [設定 --名前 値]

RUN には、局の分析モデル（analysis.pt）と、読みの網を学ばせた重み（brain.pt）が要る。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from . import memory, nets
from . import play as pl
from .agent import Brain, to_batch
from .analysis import load_analysis
from .checkpoint import resolve_device, save_cpu
from .config import AiConfig, add_config_arguments, config_from_args
from .inputs import fill
from .reads import _full, _half, high_starts_path, load_brain, save_brain
from .seating import LATEST, MACHINE

LEARN_SEED = 7_000_000_000_000  # 学習の対局の卓の番号の始まり（山は、対局ごとにその場で引いた乱数で決まる）
EVAL_SEED = 8_000_000_000_000  # 学習中の評価の卓の番号（山は、対局ごとにその場で引いた乱数で決まる）
POLICY_PARTS = ("push", "action", "value")


def resource_usage(device) -> dict:
    """メモリ（プロセス・GPU の確保量と、この更新の間の最大）と、GPU の使用率（その時点。nvidia-smi）。"""
    out = memory.usage(device)
    if device.type == "cuda":
        out["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
        try:
            q = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.split(",")
            out["gpu_util_pct"], out["gpu_used_mb"], out["gpu_total_mb"] = (float(x) for x in q[:3])
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    out["cpus"] = os.cpu_count()
    return out


class Trainer:
    def __init__(self, run: str, cfg: AiConfig, resume: bool):
        self.run, self.cfg = run, cfg
        self.device = resolve_device(cfg.device)
        self.analysis, _ = load_analysis(os.path.join(run, "analysis.pt"), self.device)
        state_path = os.path.join(run, "learn.pt")
        self.brain = load_brain(os.path.join(run, "brain.pt"), self.device)
        params = [p for k in POLICY_PARTS for p in getattr(self.brain, k).parameters()]
        self.opt = torch.optim.Adam(params, lr=cfg.learn_lr)
        self.updates = 0
        self.gens: list[int] = []
        self.rebuilt_at = 0  # 最後に読みのモデルを作り直し終えた更新の番号
        self.last_ev = 0.0  # 直近の更新の、価値の当たり具合
        if resume and os.path.exists(state_path):
            d = torch.load(state_path, map_location=self.device, weights_only=False)
            self.brain.load_state_dict(d["brain"])
            self.opt.load_state_dict(d["opt"])
            self.updates = d["updates"]
            # 世代のファイルが消えていたら（保存の前に止まったなど）、残っているものだけを使う
            self.gens = [g for g in d["gens"] if os.path.exists(self._gen_path(g))]
            self.rebuilt_at, self.last_ev = d.get("rebuilt_at", 0), d.get("last_ev", 0.0)
        self._gen_cache: dict[int, Brain] = {}
        self.last_gens: list[int] = []

    # ---- 卓 ----

    def _gen_path(self, g: int) -> str:
        return os.path.join(self.run, "gens", f"gen_{g:05d}.pt")

    def _gen_brain(self, g: int) -> Brain:
        if g not in self._gen_cache:
            self._gen_cache[g] = load_brain(self._gen_path(g), self.device)
        return self._gen_cache[g]

    def chosen_gens(self, salt: int = 0) -> list[int]:
        """この更新で使う過去の世代（残している世代から `learn_gen_per_update` 個）。"""
        if not self.gens:
            return []
        rng = np.random.default_rng([self.cfg.seed, self.updates, salt, 2])
        k = min(self.cfg.learn_gen_per_update, len(self.gens))
        return sorted(int(g) for g in rng.choice(self.gens, size=k, replace=False))

    def high_starts(self) -> list[dict]:
        """牌譜から集めた、高い手が要る局の始まり（読みのデータを作るときに書かれる）。"""
        path = high_starts_path(self.run)
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return json.load(f)

    def specs(self, salt: int = 0) -> list[pl.TableSpec]:
        """学習の対局の卓。`salt` を変えると、同じ更新の番号でも、卓の番号と、席・対局の長さの決め方が別になる
        （価値の合わせ直しで使う）。山は、卓の番号とは関係なく、対局ごとにその場で引いた乱数で決まる。"""
        cfg = self.cfg
        u = self.updates
        pool = self.chosen_gens(salt)
        highs = self.high_starts()
        rng = np.random.default_rng([cfg.seed, u, salt])
        out = []
        for i in range(cfg.learn_games):
            learner = i % 4
            mode = "4p-east" if rng.random() < cfg.learn_east_ratio else "4p-half"
            start = None
            if highs and rng.random() < cfg.learn_high_ratio:
                h = highs[int(rng.integers(len(highs)))]
                learner, mode, start = int(h["seat"]), h["game_mode"], dict(h["start"])
            seed = LEARN_SEED + u * 10_000 + salt * 100 + i
            table_rng = np.random.default_rng([cfg.seed, u, salt, i])

            def seats(k: int, learner=learner, table_rng=table_rng):
                r = np.random.default_rng([int(table_rng.integers(1 << 30)), k])
                kinds = []
                for s in range(4):
                    if s == learner:
                        kinds.append(LATEST)
                    elif r.random() < cfg.learn_machine_prob:
                        kinds.append(MACHINE)
                    elif pool and r.random() < cfg.learn_gen_prob:
                        kinds.append(pool[int(r.integers(len(pool)))])
                    else:
                        kinds.append(LATEST)
                return tuple(kinds)

            out.append(pl.TableSpec(seed, mode, learner, seats, start))
        return out

    # ---- 1回の更新 ----

    def draw_max_shanten(self) -> int | None:
        return None if self.cfg.learn_draw_max_shanten < 0 else self.cfg.learn_draw_max_shanten

    def collect(self, salt: int = 0) -> tuple[list[pl.Segment], list[pl.Result], pl.Timing]:
        """学習の対局を打つ（今の重みで。山は、対局ごとにその場で引いた乱数で決まる）。"""
        u = self.updates
        timing = pl.Timing()
        segs: list[pl.Segment] = []

        def keep(seg: pl.Segment):
            for st in seg.steps:
                st.scene = _half(st.scene)
            segs.append(seg)

        brains = {LATEST: self.brain}
        chosen = self.chosen_gens(salt)
        self.last_gens = chosen  # 記録用：この対局で使った世代
        self._gen_cache = {g: b for g, b in self._gen_cache.items() if g in chosen}
        for g in chosen:
            brains[g] = self._gen_brain(g)
        results = pl.play(
            self.specs(salt),
            brains,
            self.analysis,
            self.cfg.rule,
            self.device,
            self.cfg.n_envs,
            on_segment=keep,
            seed_rng=u * 100 + salt,
            draw_max_shanten=self.draw_max_shanten(),
            timing=timing,
            threads=self.cfg.learn_threads or None,
        )
        return segs, results, timing

    def advantages(self, segs: list[pl.Segment]):
        lam = self.cfg.learn_gae_lambda
        steps, adv, ret = [], [], []
        for seg in segs:
            v = np.array([st.choice.value for st in seg.steps], np.float64)
            r = seg.reward / self.cfg.learn_reward_scale
            nxt = np.append(v[1:], r)
            delta = nxt - v
            a = np.zeros_like(v)
            acc = 0.0
            for t in range(len(v) - 1, -1, -1):
                acc = delta[t] + lam * acc
                a[t] = acc
            steps += seg.steps
            adv += a.tolist()
            ret += (a + v).tolist()
        adv = np.array(adv, np.float32)
        ret = np.array(ret, np.float32)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        return steps, adv_n, ret, adv

    def ppo(self, steps, adv, ret) -> dict:  # noqa: PLR0915  PPO の1回の流れを1か所で読めるようにする
        cfg = self.cfg
        self.brain.train()
        self.brain.opp.eval()
        self.brain.progress.eval()
        rng = np.random.default_rng([cfg.seed, self.updates, 1])
        stats: dict[str, list[float]] = {}
        stop_policy = False  # 方策の動きが learn_target_kl を超えたら、残りは価値だけを学ぶ
        policy_steps = 0
        parts = {k: list(getattr(self.brain, k).parameters()) for k in POLICY_PARTS}
        for _ in range(cfg.learn_epochs):
            order = rng.permutation(len(steps))
            for i in range(0, len(order), cfg.learn_minibatch):
                idx = order[i : i + cfg.learn_minibatch]
                n = len(idx)
                # ミニバッチを小分け（learn_chunk 場面ずつ）に通し、勾配を足し合わせてから重みを1回動かす。
                # 損失は小分けごとに「ミニバッチ全体の平均」への寄与にして足すので、勾配は1回で通すときと同じ
                chunk = chunk_size(cfg)
                sums: dict[str, float] = {}
                stopped_before = stop_policy
                self.opt.zero_grad(set_to_none=True)
                for c in range(0, n, chunk):
                    part = _ppo_chunk(self, steps, idx[c : c + chunk], adv, ret, n, stopped_before, chunk)
                    for k, v in part.items():
                        sums[k] = sums.get(k, 0.0) + v
                # 方策の動き：このミニバッチで重みを動かす前に測る（それまでの歩で動いた分）
                kl_a, kl_d = sums["kl_action"], sums["kl_decide"]
                kl = kl_a + kl_d
                if "kl0_action" not in stats:  # 最初の重みの更新の前：対局のときの確率との食い違い（0 に近いはず）
                    stats["kl0_action"] = [sums["kl_abs_action"]]
                    stats["kl0_decide"] = [sums["kl_abs_decide"]]
                if kl > cfg.learn_target_kl and not stop_policy:
                    stop_policy = True
                    stats["stopped_at"] = [float(policy_steps)]
                    stats["kl_stop_action"] = [kl_a]
                    stats["kl_stop_decide"] = [kl_d]
                if stop_policy:
                    # 価値だけ：押し引き・行動の網の勾配を捨てる（Adam は勾配のない重みを動かさない）。押し引き・行動の
                    # 損失は、押し引き・行動の網だけに勾配を作り、価値の損失は価値の網だけに作る（読みは勾配を流さない）
                    for k in ("push", "action"):
                        for p in parts[k]:
                            p.grad = None
                else:
                    policy_steps += 1
                for (
                    k,
                    ps,
                ) in parts.items():  # 網ごとの勾配の大きさ（切り詰める前。打ち切った後の押し引き・行動は数えない）
                    if stop_policy and k != "value":
                        continue
                    g = [p.grad.detach().norm() for p in ps if p.grad is not None]
                    stats.setdefault(f"grad_{k}", []).append(float(torch.stack(g).norm()) if g else 0.0)
                nn.utils.clip_grad_norm_([p for ps in parts.values() for p in ps], 1.0)
                self.opt.step()
                for k in ("loss_pi", "loss_v", "ent_decide", "ent_goal", "ent_tol", "ent_floor", "ent_action"):
                    stats.setdefault(k, []).append(sums[k])
                stats.setdefault("kl", []).append(kl)
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out["policy_steps"] = float(policy_steps)
        out["kl_end"] = stats["kl"][-1] if stats.get("kl") else 0.0
        return out

    @staticmethod
    def value_ev(steps, ret) -> float:
        """価値の当たり具合：1 − Var(局の成績の目標 − 価値) ÷ Var(目標)。"""
        if not steps:
            return 0.0
        v = np.array([st.choice.value for st in steps])
        return float(1.0 - np.var(ret - v) / max(np.var(ret), 1e-8))

    def update(self) -> dict:
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        segs, results, timing = self.collect()
        t1 = time.time()
        # 対局が終わり、PPO の前（ほかのスレッドが GPU を使っていない所）で、1回だけ GPU の置き場を捨てる
        memory.empty_gpu_cache(memory.gpu_in_use(self.device))
        steps, adv, ret, raw = self.advantages(segs)
        ev = self.value_ev(steps, ret)
        stats = self.ppo(steps, adv, ret) if steps else {}
        self.updates += 1
        self.last_ev = ev
        goals = np.sum([r.goals for r in results], 0)
        kyokus = max(sum(r.kyokus for r in results), 1)
        plain = [r for r in results if not r.high_start]
        tols = [st.choice.tol for st in steps]
        row = {
            "update": self.updates,
            "games": len(results),
            "steps": len(steps),
            "seconds": round(time.time() - t0, 1),
            "seconds_collect": round(t1 - t0, 1),
            "reward_rms": float(np.sqrt(np.mean([s.reward**2 for s in segs]))) if segs else 0.0,
            "adv_raw_std": float(raw.std()) if len(raw) else 0.0,
            "ev": ev,
            "learner_payoff": float(np.mean([r.payoff[r.learner] for r in plain])) if plain else 0.0,
            "win": sum(r.win for r in results) / kyokus,
            "deal_in": sum(r.deal_in for r in results) / kyokus,
            "riichi": sum(r.riichi for r in results) / kyokus,
            "calls": sum(r.calls for r in results) / kyokus,
            "draw": sum(r.draws for r in results) / kyokus,
            "goal_share": (goals / max(goals.sum(), 1)).round(3).tolist(),
            **mismatch_rates(results),
            "gens_used": self.last_gens,
            "high_tables": sum(1 for r in results if r.high_start),
            "tol_mean": float(np.mean(tols)) if tols else 0.0,
            "floor_mean": float(np.mean([st.choice.floor for st in steps])) if steps else 0.0,
            **stats,
            **(probe(self.brain, steps, self.device, self.cfg, seed=self.updates)),
            **timing.row(),
            **resource_usage(self.device),
        }
        if self.updates % self.cfg.learn_gen_every == 0:
            self.save_generation()
        self.save()
        self.prune_generations()  # learn.pt に残す世代を書いた後で、残さないファイルを消す
        return row

    def value_warmup(self, max_updates: int) -> list[float]:
        """読みの網を作り直した直後：方策を動かさず、価値だけを学ばせる。価値の当たり具合が、作り直しの前の値
        （`last_ev`）の9割に戻るまで（上限 `max_updates` 回）。対局は、そのつど新しく打つ（山は対局ごとの乱数）。"""
        out = []
        opt = torch.optim.Adam(self.brain.value.parameters(), lr=self.cfg.learn_lr)
        for k in range(max_updates):
            segs, _, _ = self.collect(salt=50 + k)
            steps, _, ret, _ = self.advantages(segs)
            out.append(self.value_ev(steps, ret))
            if out[-1] >= 0.9 * self.last_ev:
                break
            size = self.cfg.learn_minibatch
            chunk = chunk_size(self.cfg)
            for i in range(0, len(steps), size):
                n = min(size, len(steps) - i)
                opt.zero_grad()
                for c in range(i, i + n, chunk):  # 小分けに通して勾配を足す（PPO と同じ）
                    mb = steps[c : min(c + chunk, i + n)]
                    full = fill(mb, self.device, chunk)
                    x = to_batch([_full(s.scene) for s in full], [s.groups for s in full], self.device)
                    x2, _, _ = self.brain.reads(x)
                    target = torch.from_numpy(ret[c : c + len(mb)]).to(self.device)
                    loss = ((self.brain.value_of(x2)[: len(mb)] - target) ** 2).sum() / n
                    loss.backward()
                opt.step()
        return out

    # ---- 保存 ----

    def save(self) -> None:
        save_cpu(
            {
                "brain": self.brain.state_dict(),
                "opt": self.opt.state_dict(),
                "updates": self.updates,
                "gens": self.gens,
                "rebuilt_at": self.rebuilt_at,
                "last_ev": self.last_ev,
            },
            os.path.join(self.run, "learn.pt"),
        )
        save_brain(os.path.join(self.run, "brain.pt"), self.brain, {"updates": self.updates})

    def save_generation(self) -> None:
        """世代を残し、残す数を超えたものを消す：新しいもの `learn_gen_recent` 個と、`learn_gen_old_every` 回ごとの
        古いもの最大 `learn_gen_old` 個。"""
        cfg = self.cfg
        os.makedirs(os.path.join(self.run, "gens"), exist_ok=True)
        save_brain(self._gen_path(self.updates), self.brain)
        self.gens = keep_generations(
            self.gens + [self.updates], cfg.learn_gen_recent, cfg.learn_gen_old, cfg.learn_gen_old_every
        )

    def prune_generations(self) -> None:
        """残さない世代のファイルを消す（learn.pt を保存した後に呼ぶ）。"""
        folder = os.path.join(self.run, "gens")
        if not os.path.isdir(folder):
            return
        for name in os.listdir(folder):
            m = re.fullmatch(r"gen_(\d+)\.pt", name)
            if m and int(m.group(1)) not in self.gens:
                os.remove(os.path.join(folder, name))


def _ppo_chunk(self, steps, idx, adv, ret, n: int, value_only: bool, chunk: int) -> dict:
    """ミニバッチの小分け1つ：順に通して損失の勾配を足し（`backward`）、記録の値の寄与を返す。

    どの値も「ミニバッチ全体（n 場面）の平均」への寄与（小分けの和 ÷ n）。`value_only` なら、価値の損失だけの
    勾配を作る（打ち切った後）。"""
    cfg = self.cfg
    dev = self.device
    mb = [steps[j] for j in idx]
    m = len(mb)  # MPS では端数を写しで埋め（形を1種類にする）、網の出力を m 行に切る
    full = fill(mb, dev, chunk)
    x = to_batch([_full(s.scene) for s in full], [s.groups for s in full], dev)
    x2, opp, progress = self.brain.reads(x)
    goal = torch.tensor([s.choice.goal for s in full], device=dev)
    tol = torch.from_numpy(np.stack([s.choice.tol for s in full])).to(dev)
    floor = torch.tensor([s.choice.floor for s in full], device=dev)
    action = torch.tensor([s.choice.action for s in mb], device=dev)
    old_d = torch.tensor([s.choice.logp_decide for s in mb], device=dev)
    old_a = torch.tensor([s.choice.logp_action for s in mb], device=dev)
    a = torch.from_numpy(adv[idx]).to(dev)
    rt = torch.from_numpy(ret[idx]).to(dev)
    with torch.set_grad_enabled(not value_only):  # 価値だけの歩では、方策の網は動きを測るためだけに通す
        la = self.brain.action_logits(x2, opp, progress, goal, tol, floor)[:m]
        d = {k: v[:m] for k, v in self.brain.decide_logits(x2).items()}
    goal, tol, floor = goal[:m], tol[:m], floor[:m]
    new_d = (
        d["goal"].gather(-1, goal[:, None])[:, 0]
        + d["tol"].gather(-1, tol[..., None])[..., 0].sum(-1)
        + d["floor"].gather(-1, floor[:, None])[:, 0]
    )
    new_a = la.gather(-1, action[:, None])[:, 0]
    value = self.brain.value_of(x2)[:m]
    loss_pi = 0.0
    for new, old in ((new_d, old_d), (new_a, old_a)):
        ratio = torch.exp(new - old)
        clipped = torch.clamp(ratio, 1 - cfg.learn_clip, 1 + cfg.learn_clip)
        loss_pi = loss_pi - torch.min(ratio * a, clipped * a).sum() / n
    ent = lambda lp: -(lp.exp() * lp).sum(-1)  # noqa: E731
    ent_goal = ent(d["goal"]).sum() / n
    ent_tol = ent(d["tol"]).mean(-1).sum() / n  # 相手3人の平均（1回で通すときの mean と同じ）
    ent_floor = ent(d["floor"]).sum() / n
    ent_d = ent_goal + ent_tol + ent_floor
    valid = x["cand_mask"][:m]
    ent_a = (-(la.exp() * la.masked_fill(~valid, 0)).sum(-1)).sum() / n
    loss_v = ((value - rt) ** 2).sum() / n
    if value_only:
        loss = cfg.learn_value_coef * loss_v
    else:
        loss = loss_pi - cfg.learn_ent_decide * ent_d - cfg.learn_ent_action * ent_a + cfg.learn_value_coef * loss_v
    if not torch.isfinite(loss):
        raise FloatingPointError("学習の損失が有限でない")
    loss.backward()
    f = lambda v: float(v.detach()) if torch.is_tensor(v) else float(v)  # noqa: E731
    return {
        "loss_pi": f(loss_pi),
        "loss_v": f(loss_v),
        "ent_decide": f(ent_d),
        "ent_goal": f(ent_goal),
        "ent_tol": f(ent_tol),
        "ent_floor": f(ent_floor),
        "ent_action": f(ent_a),
        "kl_action": f(_moved(new_a - old_a).sum() / n),
        "kl_decide": f(_moved(new_d - old_d).sum() / n),
        "kl_abs_action": f((old_a - new_a).abs().sum() / n),
        "kl_abs_decide": f((old_d - new_d).abs().sum() / n),
    }


@torch.no_grad()
def probe(brain: Brain, steps, device, cfg: AiConfig, n: int = 1024, seed: int = 0) -> dict:
    """押し引きの決定だけを書き換えて、行動を選ぶモデルの確率がどう変わるかを見る確かめ（学習には使わない）。

    同じ場面（最大 `n` 個）で、決定の1つだけを替え、ほかはそのままにして、行動の確率を比べる。
    - `probe_tv_goal_0_1`・`probe_tv_goal_0_2`：取りに行くものを 0（アガリ）から 1（テンパイ）・2（失点しないこと）
      に替えたときの、行動の確率の動き（2つの確率の差の絶対値の合計 ÷ 2 の平均。0 なら何も変わらない）。
    - `probe_tv_tol`：放銃の許容を、3人とも 0（絶対に打たない）にしたときと、3人ともいちばん上（何点でもよい）に
      したときの、行動の確率の動き。`probe_tv_floor`：高打点の下限を、0 といちばん上で比べた動き。
    - `probe_unsafe_goal`：取りに行くものが 0・1・2 のそれぞれのときに、当たりうる形のある牌（3人のだれかに
      対して、当たりうる形の数が0でない牌）を切る確率の合計の平均。`probe_unsafe_tol`：許容が 0 のときと、
      いちばん上のときの、同じ値。どちらも、当たりうる形のない牌と、ある牌の両方を切れる場面だけで数える
      （`probe_unsafe_scenes` が、その場面の数）。"""
    if not steps:
        return {}
    rng = np.random.default_rng([cfg.seed, seed, 3])
    pick = rng.choice(len(steps), size=min(n, len(steps)), replace=False)
    chunk = chunk_size(cfg)
    tv = {"goal_0_1": 0.0, "goal_0_2": 0.0, "tol": 0.0, "floor": 0.0}
    unsafe_goal, unsafe_tol, scenes = np.zeros(3), np.zeros(2), 0
    for c in range(0, len(pick), chunk):
        mb = [steps[j] for j in pick[c : c + chunk]]
        m = len(mb)
        full = fill(mb, device, chunk)
        x = to_batch([_full(s.scene) for s in full], [s.groups for s in full], device)
        x2, opp, progress = brain.reads(x)
        goal = torch.tensor([s.choice.goal for s in full], device=device)
        tol = torch.from_numpy(np.stack([s.choice.tol for s in full])).to(device)
        floor = torch.tensor([s.choice.floor for s in full], device=device)
        variants = (
            [(torch.full_like(goal, g), tol, floor) for g in range(nets.GOALS)]
            + [(goal, torch.full_like(tol, v), floor) for v in (0, nets.TOL - 1)]
            + [(goal, tol, torch.full_like(floor, v)) for v in (0, nets.FLOOR - 1)]
        )
        probs = [brain.action_logits(x2, opp, progress, g, t, f)[:m].exp() for g, t, f in variants]
        by_goal, by_tol, by_floor = probs[:3], probs[3:5], probs[5:]
        dist = lambda a, b: float((a - b).abs().sum(-1).sum()) / 2  # noqa: E731
        tv["goal_0_1"] += dist(by_goal[0], by_goal[1])
        tv["goal_0_2"] += dist(by_goal[0], by_goal[2])
        tv["tol"] += dist(*by_tol)
        tv["floor"] += dist(*by_floor)
        cand = x["cand"][:m]
        discard = cand[..., nets.CAND_DISCARD : nets.CAND_DISCARD + 34].sum(-1) > 0.5
        danger = cand[..., pl.DANGER : pl.DANGER + 15].reshape(m, -1, 3, 5).sum(-1) > 0
        unsafe = (discard & danger.any(-1)).float()
        both = (unsafe.sum(-1) > 0) & ((discard.float() - unsafe).sum(-1) > 0)
        scenes += int(both.sum())
        weight = unsafe * both.float().unsqueeze(-1)  # 当たりうる形のある牌を切る確率を、両方切れる場面だけで足す
        unsafe_goal += [float((q * weight).sum()) for q in by_goal]
        unsafe_tol += [float((q * weight).sum()) for q in by_tol]
    k = len(pick)
    out = {f"probe_tv_{name}": v / k for name, v in tv.items()}
    out["probe_unsafe_scenes"] = scenes
    out["probe_unsafe_goal"] = (unsafe_goal / max(scenes, 1)).round(4).tolist()
    out["probe_unsafe_tol"] = (unsafe_tol / max(scenes, 1)).round(4).tolist()
    return out


def _moved(log_ratio: torch.Tensor) -> torch.Tensor:
    """方策の動いた量（場面ごと）：確率の比 r＝exp(log_ratio) について (r − 1) − log r。負にならない
    （設計書9章の測り方）。平均すると、対局のときの確率から、いまの確率への動きの見積もりになる。"""
    lr = log_ratio.detach()
    return torch.expm1(lr) - lr


def chunk_size(cfg: AiConfig) -> int:
    """ミニバッチを小分けに通す大きさ（MPS で埋める大きさも同じ）。ミニバッチより大きくしない。"""
    return min(cfg.learn_chunk, cfg.learn_minibatch) if cfg.learn_chunk > 0 else cfg.learn_minibatch


def keep_generations(gens: list[int], recent: int, old: int, old_every: int) -> list[int]:
    """残す世代：新しいもの `recent` 個と、それより前で `old_every` 回ごとのもの（新しい方から最大 `old` 個）。"""
    gens = sorted(set(gens))
    new = gens[-recent:] if recent > 0 else []
    rest = [g for g in gens if g not in new and g % old_every == 0]
    return sorted(new + (rest[-old:] if old > 0 else []))


def mismatch_rates(results: list[pl.Result]) -> dict:
    """押し引きの決定と行動の食い違いの割合（play.py の `mismatch`）。"""
    m = np.sum([r.mismatch for r in results], 0) if results else np.zeros(4)
    return {
        "goal2_scenes": int(m[0]),
        "goal2_unsafe": float(m[1] / max(m[0], 1)),
        "tol0_count": int(m[2]),
        "tol0_unsafe": float(m[3] / max(m[2], 1)),
    }


def evaluate(brain: Brain, analysis, cfg: AiConfig, device, games: int, seed: int = EVAL_SEED) -> dict:
    """学ぶ側1人と全ツッパの機械3人で、東風戦と半荘戦を打つ。いちばん確率の高いものを選ぶ評価（`4p-east` など）と、
    確率どおりに選ぶ評価（`4p-east/sample` など）。山は、評価のたびに、対局ごとにその場で引いた乱数で決まる
    （決まった山は使わない。利用者の指示：成長していれば、山が違っても勝つ）。"""
    out = {}
    for mode, greedy in (("4p-east", True), ("4p-half", True), ("4p-east", False), ("4p-half", False)):
        specs = pl.eval_tables(seed + (0 if mode == "4p-east" else 10**9), games, mode)
        dms = None if cfg.learn_draw_max_shanten < 0 else cfg.learn_draw_max_shanten
        res = pl.play(
            specs,
            {LATEST: brain},
            analysis,
            cfg.rule,
            device,
            cfg.n_envs,
            greedy=greedy,
            keep=False,
            draw_max_shanten=dms,
        )
        pay = np.array([r.payoff[r.learner] for r in res])
        ranks = np.array([r.ranks[r.learner] for r in res])
        kyokus = max(sum(r.kyokus for r in res), 1)
        goals = np.sum([r.goals for r in res], 0)
        out[mode if greedy else f"{mode}/sample"] = {
            "games": len(res),
            "payoff": float(pay.mean()),
            "ci95": float(1.96 * pay.std(ddof=1) / math.sqrt(len(pay))) if len(pay) > 1 else 0.0,
            "ranks": [float((ranks == k).mean()) for k in (1, 2, 3, 4)],
            "win": sum(r.win for r in res) / kyokus,
            "deal_in": sum(r.deal_in for r in res) / kyokus,
            "riichi": sum(r.riichi for r in res) / kyokus,
            "calls": sum(r.calls for r in res) / kyokus,
            "goal_share": (goals / max(goals.sum(), 1)).round(3).tolist(),
            **mismatch_rates(res),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    tr = Trainer(args.run, cfg, args.resume)
    with open(os.path.join(args.run, "learn_config.json"), "w") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=1)
    for _ in range(args.updates):
        row = tr.update()
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with open(os.path.join(args.run, "learn_log.jsonl"), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if tr.updates % cfg.learn_eval_every == 0:
            ev = {"update": tr.updates, **evaluate(tr.brain, tr.analysis, cfg, tr.device, cfg.learn_eval_games)}
            print(json.dumps(ev, ensure_ascii=False), flush=True)
            with open(os.path.join(args.run, "learn_eval.jsonl"), "a") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
