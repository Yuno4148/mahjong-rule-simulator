"""ザンルールの対局AIの学習（docs/sanma_zan_ai_design.md 5章・6章）。

    python -m riichienv.zan_ai.train --run RUN --updates 1000

RUN/ に、設定（config.json）、重みと最適化の状態（state.pt）、世代（generations/）、更新ごとの記録（log.jsonl）、
評価の記録（eval.jsonl）を残す。同じ RUN で続きから再開する。

1回の更新：3席とも自分と同じモデルで半荘を打ち（各席は最新の重みか過去の世代の重み）、最新の重みの席の判断を
集める。行動の良し悪しは「祝儀・飛び賞の有利さ ＋ 精算の重み × 精算の有利さ」（精算の重みは、半荘戦では東1局で 1/6、
1局進むごとに 1/6 ずつ増え、オーラスで1。連荘では変わらない）。PPO で、方策と2つの価値を学ぶ。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from riichienv import RiichiEnv

from . import stats
from .config import ZanConfig, add_arguments, apply_arguments
from .model import ZanNet, adapt_state, collate
from .play import gae, make_rule, new_table, play, returns, seat_models, table_seed


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def input_dims(rule) -> list[int]:
    env = RiichiEnv(game_mode="3p-red-half", seed=0, rule=rule)
    obs = env.reset()
    for o in obs.values():
        if o.legal_actions():
            return list(env.zan_inputs(o)["dims"])
    raise RuntimeError("no decision at the start")


class Runner:
    def __init__(self, run: Path, cfg: ZanConfig):
        self.run = run
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.rule = make_rule(cfg.rule)
        self.dims = input_dims(self.rule)
        self.net = self._new_net()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.update = 0
        self.games = 0
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        (run / "generations").mkdir(parents=True, exist_ok=True)
        state = run / "state.pt"
        if state.exists():
            data = torch.load(state, map_location=self.device, weights_only=False)
            weights, changed = adapt_state(data["net"], self.net)
            self.net.load_state_dict(weights)
            if not changed:  # 入力の幅が変わったときは、最適化の状態を新しくする
                self.opt.load_state_dict(data["opt"])
            self.update = data["update"]
            self.games = data["games"]
            self.rng.setstate(data["rng"])
        # コマンドで変えた設定も含めて、いま使う設定を書き残す。
        (run / "config.json").write_text(cfg.to_json())

    def _new_net(self) -> ZanNet:
        c = self.cfg
        return ZanNet(self.dims, c.width, c.layers, c.heads, c.ff).to(self.device)

    def generations(self) -> list[Path]:
        return sorted((self.run / "generations").glob("gen_*.pt"))

    def load(self, path: Path) -> ZanNet:
        net = self._new_net()
        weights, _ = adapt_state(torch.load(path, map_location=self.device, weights_only=False), net)
        net.load_state_dict(weights)
        net.eval()
        return net

    def save(self) -> None:
        tmp = self.run / "state.pt.tmp"
        torch.save(
            {
                "net": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "update": self.update,
                "games": self.games,
                "rng": self.rng.getstate(),
            },
            tmp,
        )
        tmp.replace(self.run / "state.pt")

    def save_generation(self) -> None:
        torch.save(self.net.state_dict(), self.run / "generations" / f"gen_{self.update:07d}.pt")
        gens = self.generations()
        for old in gens[: max(0, len(gens) - self.cfg.keep_generations)]:
            old.unlink()

    # --- 対局を集める ---
    def collect(self):
        gens = self.generations()
        nets = [self.net] + [self.load(g) for g in gens]
        self.net.eval()
        decisions, tables_done = [], []
        while len(decisions) < self.cfg.batch_decisions:
            tables = []
            for _ in range(self.cfg.n_envs):
                seats = seat_models(self.rng, len(gens), self.cfg.p_latest)
                seed = table_seed(self.cfg.seed, self.games)
                self.games += 1
                tables.append(new_table(self.rule, self.cfg.game_mode, seed, seats, True, False))
            play(tables, nets, self.dims, self.device, self.rng, self.cfg.workers)
            for t in tables:
                for pid in range(3):
                    ds = t.traces[pid].decisions
                    if not ds:
                        continue
                    rr = returns(t, pid, self.cfg)
                    adv_b, adv_s, tgt_b, tgt_s = gae(ds, rr, self.cfg.lam)
                    for i, d in enumerate(ds):
                        decisions.append((d, adv_b[i] + d.progress * adv_s[i], tgt_b[i], tgt_s[i]))
            tables_done.extend(tables)
        return decisions, tables_done

    # --- PPO ---
    def learn(self, decisions) -> dict:
        cfg = self.cfg
        self.net.train()
        adv = np.array([x[1] for x in decisions], dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = np.arange(len(decisions))
        info = {"policy_loss": 0.0, "value_loss_bonus": 0.0, "value_loss_settle": 0.0, "entropy": 0.0, "kl": 0.0}
        steps = 0
        stop = False
        for _ in range(cfg.epochs):
            np.random.default_rng(self.update).shuffle(idx)
            for s in range(0, len(idx), cfg.minibatch):
                mb = idx[s : s + cfg.minibatch]
                items = [decisions[i][0] for i in mb]
                batch = collate([d.inputs for d in items], self.dims, self.device)
                logits, values = self.net(batch)
                logp_all = torch.log_softmax(logits, dim=-1)
                choice = torch.tensor([d.choice for d in items], device=self.device)
                logp = logp_all.gather(1, choice[:, None]).squeeze(1)
                old = torch.tensor([d.logp for d in items], device=self.device)
                a = torch.tensor(adv[mb], device=self.device)
                ratio = torch.exp(logp - old)
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                tb = torch.tensor([decisions[i][2] for i in mb], device=self.device)
                ts = torch.tensor([decisions[i][3] for i in mb], device=self.device)
                vl_b = ((values[:, 0] - tb) ** 2).mean()
                vl_s = ((values[:, 1] - ts) ** 2).mean()
                p = logp_all.exp()
                ent = -(p * logp_all.clamp(min=-1e9)).sum(-1).mean()
                loss = pl + cfg.vf_coef * (vl_b + vl_s) - cfg.ent_coef * ent
                with torch.no_grad():
                    r = ratio.detach()
                    kl = ((r - 1) - torch.log(r)).mean().item()
                if cfg.target_kl and kl > cfg.target_kl:
                    stop = True
                    break
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                steps += 1
                info["policy_loss"] += pl.item()
                info["value_loss_bonus"] += vl_b.item()
                info["value_loss_settle"] += vl_s.item()
                info["entropy"] += ent.item()
                info["kl"] += kl
            if stop:
                break
        for k in info:
            info[k] /= max(1, steps)
        info["minibatches"] = steps
        info["stopped_by_kl"] = stop
        return info

    # --- 評価：前の世代との打ち比べ ---
    def evaluate(self) -> dict | None:
        gens = self.generations()
        if not gens:
            return None
        prev = self.load(gens[-1])
        self.net.eval()
        nets = [self.net, prev]
        groups = []
        by_setup: list[list] = [[], []]  # 打ち方（新1人・新2人）ごとの卓
        for w in range(self.cfg.eval_walls):
            seed = table_seed(self.cfg.eval_seed, w)
            tables = []
            for setup in ([0, 1, 1], [0, 0, 1]):
                for rot in range(3):
                    seats = setup[rot:] + setup[:rot]
                    tables.append(new_table(self.rule, self.cfg.game_mode, seed, seats, False, True))
            play(tables, nets, self.dims, self.device, self.rng, self.cfg.workers)
            vals = []
            for t in tables:
                chips = t.env.chips()
                new_seats = [i for i in range(3) if t.seats[i] == 0]
                vals.append(sum(chips[i] for i in new_seats) / len(new_seats))
            groups.append(float(np.mean(vals)))
            by_setup[0].extend(tables[:3])
            by_setup[1].extend(tables[3:])
        g = np.array(groups)
        half = 1.96 * g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else float("nan")
        out = {
            "update": self.update,
            "against": gens[-1].name,
            "walls": len(g),
            "chips_per_new_seat": float(g.mean()),
            "ci95_low": float(g.mean() - half),
            "ci95_high": float(g.mean() + half),
        }
        # 新しい世代の席の成績。平均チップと同じく、2つの打ち方それぞれで出して、そのまま平均する
        # （だから、ここの chips は chips_per_new_seat と同じ値になる）。
        one, two = (stats.collect(ts, self.rule) for ts in by_setup)
        out.update({k: (one[k] + two[k]) / 2 for k in one})
        out["games"] = one["games"] + two["games"]
        return out

    def step(self) -> dict:
        t0 = time.time()
        decisions, tables = self.collect()
        info = self.learn(decisions)
        self.update += 1
        row = {"update": self.update, "decisions": len(decisions), "seconds": time.time() - t0}
        row.update(info)
        row.update(stats.collect(tables, self.rule))
        with open(self.run / "log.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.cfg.eval_every and self.update % self.cfg.eval_every == 0:
            ev = self.evaluate()
            if ev is not None:
                with open(self.run / "eval.jsonl", "a") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        if self.cfg.gen_every and self.update % self.cfg.gen_every == 0:
            self.save_generation()
        if self.cfg.save_every and self.update % self.cfg.save_every == 0:
            self.save()
        return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="ザンルールの対局AIの学習")
    ap.add_argument("--run", required=True)
    ap.add_argument("--updates", type=int, required=True, help="この回に行う更新の数")
    add_arguments(ap)
    args = ap.parse_args(argv)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    cfg_path = run / "config.json"
    cfg = ZanConfig.from_json(cfg_path.read_text()) if cfg_path.exists() else ZanConfig()
    cfg = apply_arguments(cfg, args)
    runner = Runner(run, cfg)
    if not runner.generations():
        runner.save_generation()
    for _ in range(args.updates):
        row = runner.step()
        print(json.dumps({k: row[k] for k in ("update", "decisions", "chips", "seconds")}, ensure_ascii=False))
    runner.save()


if __name__ == "__main__":
    main()
