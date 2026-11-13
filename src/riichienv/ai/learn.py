"""本番のモデルの学習：押し引き・行動・価値の網を、局の成績から PPO で学ばせる（読みの網は固定）。

1回の更新：
1. 学習の対局（既定は半荘戦。1局で打ち切らず、最後まで打つ）を `learn_games` 卓打つ。学ぶ側の席（対局の番号を
   4で割った余り）は最新の重み。ほかの席は、局ごとに、確率 `learn_machine_prob` で全ツッパの機械、残りは確率
   `learn_gen_prob` で過去の世代、そうでなければ最新の重み。最新の重みの席の判断の場面を、すべて学習に使う。
   割合 `learn_high_ratio` の卓は、高い手が要る点数状況（南場で、学ぶ側が3着と 8,000〜16,000 点差の4着）から
   始める（世代の比べと目標の判定には使わない）。
2. 局の成績（局の前後の成績の見込みの差。最後の局は確定の値）を `learn_reward_scale` で割り、局の終わりに返す。
   局の中は γ＝1、λ＝`learn_gae_lambda` で有利さを出す。有利さは、集めた場面すべてでならす。
3. PPO：押し引きの決定（取りに行くもの・相手ごとの放銃の許容・高打点の下限）と行動は、確率の比を別々に持ち、
   場面の有利さを共有する。価値の見積もりは1つ（別の網）。迷いを残す項は、決定と行動で重みを分ける。
   規則で決まる場面（`rule_targets`）では、押し引きの正解の損失を足す。

評価（`evaluate`）は、学ぶ側1人と全ツッパの機械3人で、東風戦と半荘戦を打ち、成績の式の平均と順位の分布を出す。

    python -m riichienv.ai.learn --run RUN --updates N [--resume] [設定 --名前 値]

RUN には、局の分析モデル（analysis.pt）と、読みの網を学ばせた重み（brain.pt）が要る。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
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
from .reads import _full, _half, load_brain, save_brain
from .seating import LATEST, MACHINE

LEARN_SEED = 7_000_000_000_000  # 学習の対局の山（ほかの範囲と重ならない）
EVAL_SEED = 8_000_000_000_000  # 学習中の評価の山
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


def rule_targets(groups: np.ndarray, round_token: np.ndarray) -> tuple[np.ndarray, int]:
    """規則で決まる場面の、押し引きの正解。(相手ごとの放銃の許容（3。なしは −1）, 高打点の下限（なしは −1）)

    - 放銃の許容：その相手が自分からロンする行が、すべて対局の終わり（確定の値）の場面。正解は、自分の最終順位が
      下がる最小の段（その段以上を打たない）。下がる段がなければ「何点でもよい」。
    - 高打点の下限：自分が4位で、自分のロンの行（3人のどの相手からも）がすべて対局の終わりの場面。正解は、
      3人のどの相手からのロンでも最終順位が上がる最小の段。そういう段がなければ、正解を与えない。
    """
    rank_now = int(np.argmax(round_token[4:8])) + 1
    rows = lambda g: groups[g, :-1].reshape(nets.GROUP_ROWS, nets.ROW_DIM)  # noqa: E731
    count = lambda g: round(float(groups[g, -1]) * nets.GROUP_ROWS)  # noqa: E731
    tol = np.full(3, -1, np.int64)
    for o in (1, 2, 3):
        g = o * 4 + 0  # 相手 o が、自分（0）からロン
        n = count(g)
        r = rows(g)[:n]
        if n and (r[:, 5] > 0.5).all():
            final = r[:, :4].argmax(1) + 1
            worse = np.flatnonzero(final > rank_now)
            tol[o - 1] = int(worse[0]) if len(worse) else nets.TOL - 1
    floor = -1
    if rank_now == 4:
        gs = [0 * 4 + t for t in (1, 2, 3)]
        ns = [count(g) for g in gs]
        if min(ns) > 0 and all((rows(g)[:n, 5] > 0.5).all() for g, n in zip(gs, ns)):
            n = min(ns)
            ok = np.all([rows(g)[:n, :4].argmax(1) + 1 < 4 for g in gs], 0)
            hit = np.flatnonzero(ok)
            if len(hit):
                floor = min(int(hit[0]), nets.FLOOR - 1)
    return tol, floor


def high_start(rng: np.random.Generator, learner: int) -> dict:
    """高い手が要る点数状況：南場、学ぶ側が4着で、3着との点差が 8,000〜16,000 点。"""
    g = int(rng.integers(8, 17))
    gap = g * 1000
    # 1着 ≥ 2着 ≥ 3着 が作れる範囲で、3着の点数を引く（3着 ≤ 25,000 + 2.5 × 点差）
    third = int(rng.integers(200, min(300, 250 + (5 * g) // 2) + 1)) * 100
    mine = third - gap
    rest = 100000 - mine - third  # 1着と2着の合計
    second = int(rng.integers(third // 100, rest // 200 + 1)) * 100
    others = [rest - second, second, third]  # 1着・2着・3着
    order = [s for s in rng.permutation(4).tolist() if s != learner]
    scores = [0, 0, 0, 0]
    for s, v in zip(order, others):
        scores[s] = v
    scores[learner] = mine
    return {"oya": int(rng.integers(4)), "round_wind": 1, "scores": scores, "honba": 0, "kyotaku": 0}


class Trainer:
    def __init__(self, run: str, cfg: AiConfig, resume: bool):
        self.run, self.cfg = run, cfg
        self.device = resolve_device(cfg.device)
        self.analysis, _ = load_analysis(os.path.join(run, "analysis.pt"), self.device)
        state_path = os.path.join(run, "learn.pt")
        self.brain = load_brain(os.path.join(run, "brain.pt"), self.device)
        groups = [
            {"params": list(self.brain.push.parameters()), "lr": cfg.learn_lr * cfg.learn_push_lr_scale},
            {"params": list(self.brain.action.parameters()), "lr": cfg.learn_lr},
            {"params": list(self.brain.value.parameters()), "lr": cfg.learn_lr},
        ]
        self.opt = torch.optim.Adam(groups)
        self.updates = 0
        self.gens: list[int] = []
        self.rebuilt_at = 0  # 最後に読みのモデルを作り直し終えた更新の番号
        self.last_ev = 0.0  # 直近の更新の、価値の当たり具合
        if resume and os.path.exists(state_path):
            d = torch.load(state_path, map_location=self.device, weights_only=False)
            self.brain.load_state_dict(d["brain"])
            try:
                self.opt.load_state_dict(d["opt"])
            except ValueError:  # 学習率の組の分け方が前と違う保存：重みだけ続け、Adam の状態は作り直す
                print("learn.pt の Adam の状態は、組の分け方が違うので使わない", flush=True)
            self.updates, self.gens = d["updates"], d["gens"]
            self.rebuilt_at, self.last_ev = d.get("rebuilt_at", 0), d.get("last_ev", 0.0)
        self._gen_cache: dict[int, Brain] = {}
        self._prefetch = None  # PPO の間に打っている、次の更新の対局（Future）
        self.rebuild_every: int | None = (
            None  # 読みのモデルを作り直す間隔（cycle から回すとき。作り直しの直前は先打ちしない）
        )
        self.target: int | None = None  # 回す更新の回数の合計（分かっていれば。最後の更新の後に、次の対局を打たない）
        self._bg = ThreadPoolExecutor(max_workers=1)

    # ---- 卓 ----

    def _gen_brain(self, g: int) -> Brain:
        if g not in self._gen_cache:
            self._gen_cache = {g: load_brain(os.path.join(self.run, "gens", f"gen_{g:05d}.pt"), self.device)}
        return self._gen_cache[g]

    def specs(self, salt: int = 0, update: int | None = None, gens: list[int] | None = None) -> list[pl.TableSpec]:
        """学習の対局の卓（更新の番号 `update`。省くと今の番号）。

        `salt` を変えると、同じ更新の番号でも別の山・別の乱数になる（価値の合わせ直しで使う）。"""
        cfg = self.cfg
        u = self.updates if update is None else update
        gens = self.gens if gens is None else gens
        rng = np.random.default_rng([cfg.seed, u, salt])
        gen = gens[-1] if gens else None
        out = []
        for i in range(cfg.learn_games):
            learner = i % 4
            mode = "4p-east" if rng.random() < cfg.learn_east_ratio else "4p-half"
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
                    elif gen is not None and r.random() < cfg.learn_gen_prob:
                        kinds.append(gen)
                    else:
                        kinds.append(LATEST)
                return tuple(kinds)

            start = high_start(rng, learner) if rng.random() < cfg.learn_high_ratio else None
            out.append(pl.TableSpec(seed, mode, learner, seats, start))
        return out

    # ---- 1回の更新 ----

    def draw_max_shanten(self) -> int | None:
        return None if self.cfg.learn_draw_max_shanten < 0 else self.cfg.learn_draw_max_shanten

    def collect(
        self, salt: int = 0, update: int | None = None, brain: Brain | None = None, gens: list[int] | None = None
    ) -> tuple[list[pl.Segment], list[pl.Result], pl.Timing]:
        """学習の対局を打つ。`brain` を渡すと、その重みで打つ（次の更新の対局を、PPO の間に打つときの写し）。"""
        u = self.updates if update is None else update
        gens = list(self.gens) if gens is None else gens
        timing = pl.Timing()
        segs: list[pl.Segment] = []

        def keep(seg: pl.Segment):
            for st in seg.steps:
                st.scene = _half(st.scene)
            segs.append(seg)

        brains = {LATEST: brain or self.brain}
        if gens:
            brains[gens[-1]] = self._gen_brain(gens[-1])
        results = pl.play(
            self.specs(salt, u, gens),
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

    def drop_prefetch(self) -> None:
        """PPO の間に打ち始めた次の更新の対局を、待ってから捨てる（読みのモデルを作り直す前と、終わるとき）。"""
        if self._prefetch is not None:
            self._prefetch.result()
            self._prefetch = None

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

    def _forward(self, mb, dev):
        """小分け1つを網に通す。(決定の確率の対数, 行動の確率の対数, 価値, 決定の出力, 行動の出力, 入力)"""
        x = to_batch([_full(s.scene) for s in mb], [s.groups for s in mb], dev)
        x2, opp, progress = self.brain.reads(x)
        goal = torch.tensor([s.choice.goal for s in mb], device=dev)
        tol = torch.from_numpy(np.stack([s.choice.tol for s in mb])).to(dev)
        floor = torch.tensor([s.choice.floor for s in mb], device=dev)
        action = torch.tensor([s.choice.action for s in mb], device=dev)
        d = self.brain.decide_logits(x2)
        lp_d = (
            d["goal"].gather(-1, goal[:, None])[:, 0]
            + d["tol"].gather(-1, tol[..., None])[..., 0].sum(-1)
            + d["floor"].gather(-1, floor[:, None])[:, 0]
        )
        la = self.brain.action_logits(x2, opp, progress, goal, tol, floor)
        lp_a = la.gather(-1, action[:, None])[:, 0]
        return lp_d, lp_a, self.brain.value_of(x2), d, la, x

    @torch.no_grad()
    def _base(self, steps, dev) -> tuple[np.ndarray, np.ndarray]:
        """PPO の前の重みでの、場面ごとの決定と行動の確率の対数（比と打ち切りの基準）。"""
        bd, ba = [], []
        for i in range(0, len(steps), self.cfg.learn_minibatch):
            lp_d, lp_a, _, _, _, _ = self._forward(steps[i : i + self.cfg.learn_minibatch], dev)
            bd.append(lp_d.float().cpu().numpy())
            ba.append(lp_a.float().cpu().numpy())
        return np.concatenate(bd), np.concatenate(ba)

    def ppo(self, steps, adv, ret) -> dict:  # noqa: PLR0915  PPO の1回の流れを1か所で読めるようにする
        """PPO。比は「今の重み ÷ PPO の前の重み」で切り、対局のときの重み（1つ前の重みで打った場面はそれ）との
        食い違いは、有利さに掛ける重み min(1, 前の重み ÷ 対局のときの重み) で扱う（決定と行動で別々）。
        方策の動き（PPO の前の重みとの食い違い）が learn_target_kl を超えたら、その小分けから、押し引きと行動の網は
        動かさない（勾配を捨てる。価値の網は続ける）。"""
        cfg = self.cfg
        dev = self.device
        self.brain.train()
        self.brain.opp.eval()
        self.brain.progress.eval()
        rng = np.random.default_rng([cfg.seed, self.updates, 1])
        stats: dict[str, list[float]] = {}
        targets = [rule_targets(st.groups, st.scene.round.astype(np.float32)) for st in steps]
        old_d_all = np.array([s.choice.logp_decide for s in steps], np.float32)
        old_a_all = np.array([s.choice.logp_action for s in steps], np.float32)
        base_d_all, base_a_all = self._base(steps, dev)
        off = float(np.log(1 + cfg.learn_clip))
        stats["kl0_decide"] = [float(np.abs(base_d_all - old_d_all).mean())]
        stats["kl0_action"] = [float(np.abs(base_a_all - old_a_all).mean())]
        stats["off_decide"] = [float((np.abs(base_d_all - old_d_all) > off).mean())]
        stats["off_action"] = [float((np.abs(base_a_all - old_a_all) > off).mean())]
        w_d_all = np.minimum(np.exp(base_d_all - old_d_all), 1.0).astype(np.float32)
        w_a_all = np.minimum(np.exp(base_a_all - old_a_all), 1.0).astype(np.float32)
        # 押し引きの網と行動の網は、それぞれの動き（PPO の前の重みとの食い違い）が決めた値を超えたら、その小分けから
        # 動かさない（勾配を捨てる。Adam は、勾配のない重みを動かさない）。価値の網は続ける。
        parts = {
            "decide": {"params": list(self.brain.push.parameters()), "target": cfg.learn_target_kl_decide},
            "action": {"params": list(self.brain.action.parameters()), "target": cfg.learn_target_kl},
        }
        stopped = {k: -1 for k in parts}
        n_mb = 0
        for _ in range(cfg.learn_epochs):
            order = rng.permutation(len(steps))
            for i in range(0, len(order), cfg.learn_minibatch):
                idx = order[i : i + cfg.learn_minibatch]
                mb = [steps[j] for j in idx]
                new_d, new_a, value, d, la, x = self._forward(mb, dev)
                t = lambda arr, idx=idx: torch.from_numpy(arr[idx]).to(dev)  # noqa: E731
                base_d, base_a = t(base_d_all), t(base_a_all)
                a = t(adv)
                rt = t(ret)
                kl_d = float((base_d - new_d).mean().detach())
                kl_a = float((base_a - new_a).mean().detach())
                for k, v in (("decide", kl_d), ("action", kl_a)):
                    if v > parts[k]["target"] and stopped[k] < 0:
                        stopped[k] = n_mb
                kl = kl_d + kl_a
                loss_pi = 0.0
                for new, base, w in ((new_d, base_d, t(w_d_all)), (new_a, base_a, t(w_a_all))):
                    ratio = torch.exp(new - base)
                    clipped = torch.clamp(ratio, 1 - cfg.learn_clip, 1 + cfg.learn_clip)
                    loss_pi = loss_pi - torch.min(ratio * a * w, clipped * a * w).mean()
                ent = lambda lp: -(lp.exp() * lp).sum(-1)  # noqa: E731
                ent_d = ent(d["goal"]).mean() + ent(d["tol"]).mean() + ent(d["floor"]).mean()
                valid = x["cand_mask"]
                ent_a = (-(la.exp() * la.masked_fill(~valid, 0)).sum(-1)).mean()
                loss_v = ((value - rt) ** 2).mean()
                # 規則で決まる場面の正解
                tt = torch.from_numpy(np.stack([targets[j][0] for j in idx])).to(dev)
                ft = torch.tensor([targets[j][1] for j in idx], device=dev)
                rule = torch.zeros((), device=dev)
                m = tt >= 0
                if m.any():
                    rule = rule - d["tol"].gather(-1, tt.clamp_min(0)[..., None])[..., 0][m].mean()
                m = ft >= 0
                if m.any():
                    rule = rule - d["floor"].gather(-1, ft.clamp_min(0)[:, None])[:, 0][m].mean()
                loss = (
                    cfg.learn_value_coef * loss_v
                    + loss_pi
                    - cfg.learn_ent_decide * ent_d
                    - cfg.learn_ent_action * ent_a
                    + cfg.learn_rule_coef * rule
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("学習の損失が有限でない")
                self.opt.zero_grad()
                loss.backward()
                for k, part in parts.items():
                    if stopped[k] >= 0:
                        for p in part["params"]:
                            p.grad = None
                nn.utils.clip_grad_norm_([p for k in POLICY_PARTS for p in getattr(self.brain, k).parameters()], 1.0)
                self.opt.step()
                n_mb += 1
                for k, v in (
                    ("loss_pi", loss_pi),
                    ("loss_v", loss_v),
                    ("ent_decide", ent_d),
                    ("ent_action", ent_a),
                    ("rule", rule),
                    ("rule_n", float((tt >= 0).sum() + (ft >= 0).sum())),
                    ("kl", kl),
                ):
                    stats.setdefault(k, []).append(float(v.detach()) if torch.is_tensor(v) else float(v))
        # PPO の後の動き：最初の小分けの場面を、今の重みで通し直して、PPO の前の重みとの差を出す
        with torch.no_grad():
            head = steps[: cfg.learn_minibatch]
            end_d, end_a, _, _, _, _ = self._forward(head, dev)
            n = len(head)
            stats["kl_end_decide"] = [float((torch.from_numpy(base_d_all[:n]).to(dev) - end_d).abs().mean())]
            stats["kl_end_action"] = [float((torch.from_numpy(base_a_all[:n]).to(dev) - end_a).abs().mean())]
        stats["stopped_decide"] = [float(stopped["decide"])]
        stats["stopped_action"] = [float(stopped["action"])]
        stats["minibatches"] = [float(n_mb)]
        return {k: float(np.mean(v)) for k, v in stats.items()}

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
        stale = self._prefetch is not None
        if stale:
            segs, results, timing = self._prefetch.result()
            self._prefetch = None
        else:
            segs, results, timing = self.collect()
        t1 = time.time()
        nxt = self.updates + 1  # 次の更新の番号（この更新のあとに +1 する）
        before_rebuild = self.rebuild_every is not None and nxt % self.rebuild_every == 0
        if self.cfg.learn_overlap and (self.target is None or nxt < self.target) and not before_rebuild:
            # 次の更新の対局を、今の重みの写しで、PPO の間に打ち始める（1つ前の重みで打つことになる）
            snapshot = copy.deepcopy(self.brain).eval()
            self._prefetch = self._bg.submit(self.collect, 0, self.updates + 1, snapshot, list(self.gens))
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
            "stale": int(stale),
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
            "tol_mean": float(np.mean(tols)) if tols else 0.0,
            "floor_mean": float(np.mean([st.choice.floor for st in steps])) if steps else 0.0,
            **stats,
            **timing.row(),
            **resource_usage(self.device),
        }
        if self.updates % self.cfg.learn_gen_every == 0:
            self.save_generation()
        self.save()
        return row

    def value_warmup(self, max_updates: int) -> list[float]:
        """読みの網を作り直した直後：方策を動かさず、価値だけを学ばせる。価値の当たり具合が、作り直しの前の値
        （`last_ev`）の9割に戻るまで（上限 `max_updates` 回）。山は、本番の更新と重ならないように変える。"""
        out = []
        opt = torch.optim.Adam(self.brain.value.parameters(), lr=self.cfg.learn_lr)
        for k in range(max_updates):
            segs, _, _ = self.collect(salt=50 + k)
            steps, _, ret, _ = self.advantages(segs)
            out.append(self.value_ev(steps, ret))
            if out[-1] >= 0.9 * self.last_ev:
                break
            for i in range(0, len(steps), self.cfg.learn_minibatch):
                mb = steps[i : i + self.cfg.learn_minibatch]
                x = to_batch([_full(s.scene) for s in mb], [s.groups for s in mb], self.device)
                x2, _, _ = self.brain.reads(x)
                loss = ((self.brain.value_of(x2) - torch.from_numpy(ret[i : i + len(mb)]).to(self.device)) ** 2).mean()
                opt.zero_grad()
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
        os.makedirs(os.path.join(self.run, "gens"), exist_ok=True)
        save_brain(os.path.join(self.run, "gens", f"gen_{self.updates:05d}.pt"), self.brain)
        self.gens.append(self.updates)


def evaluate(brain: Brain, analysis, cfg: AiConfig, device, games: int, seed: int = EVAL_SEED) -> dict:
    """学ぶ側1人と全ツッパの機械3人で、東風戦と半荘戦を打つ（いちばん確率の高いものを選ぶ）。"""
    out = {}
    for mode in ("4p-east", "4p-half"):
        specs = pl.eval_tables(seed + (0 if mode == "4p-east" else 10**9), games, mode)
        dms = None if cfg.learn_draw_max_shanten < 0 else cfg.learn_draw_max_shanten
        res = pl.play(
            specs,
            {LATEST: brain},
            analysis,
            cfg.rule,
            device,
            cfg.n_envs,
            greedy=True,
            keep=False,
            draw_max_shanten=dms,
        )
        pay = np.array([r.payoff[r.learner] for r in res])
        ranks = np.array([r.ranks[r.learner] for r in res])
        kyokus = max(sum(r.kyokus for r in res), 1)
        goals = np.sum([r.goals for r in res], 0)
        out[mode] = {
            "games": len(res),
            "payoff": float(pay.mean()),
            "ci95": float(1.96 * pay.std(ddof=1) / math.sqrt(len(pay))) if len(pay) > 1 else 0.0,
            "ranks": [float((ranks == k).mean()) for k in (1, 2, 3, 4)],
            "win": sum(r.win for r in res) / kyokus,
            "deal_in": sum(r.deal_in for r in res) / kyokus,
            "riichi": sum(r.riichi for r in res) / kyokus,
            "calls": sum(r.calls for r in res) / kyokus,
            "goal_share": (goals / max(goals.sum(), 1)).round(3).tolist(),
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
    tr.target = tr.updates + args.updates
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
    tr.drop_prefetch()


if __name__ == "__main__":
    main()
