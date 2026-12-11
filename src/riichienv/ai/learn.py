"""打牌選択モデルの学習：このAI1人と、相手3人（全ツッパの機械と、残した世代）が打つ対局から、打牌選択モデルを
学ばせる（設計書9章「本番のモデルの再設計・第2版」の「打牌選択だけを学ばせる段階」）。このファイルは、学習の処理（`Trainer`）とコマンドだけを
持つ。押し引きのお題と報酬関数は reward.py、記録と画面の数字は learn_numbers.py。

- 押し引き：押しの度合い（自分の手を和了に向けてどれくらい押し進めるか）と、相手ごとの引く度合い。この段階では、
  押し引きのモデルを使わず、学習させる側がお題として仮に決めて渡す（reward.py の `PushOrders`）。
- 局情報：卓の局の始まりの点数状況から、局の分析モデル（`--analysis`）で作るお題（play.py の `task_for`）。
- 学習の卓：`learn_game_mode` の対局（既定は半荘戦。RiichiLab の東南戦に合わせる）の1局勝負。`learn_games` 本の
  続きものの対局として打つ：卓 i の局が終わったときの点数・親・場風・本場・供託（`Result.next_start`）を、次の
  更新の卓 i の始まりにする。対局が終われば、東1局の全員25000点から始める。
- 学ばせるもの：打牌選択モデル（全部の候補の点数 S(c) から。reward.py の `candidate_scores`）と、相手の読みの
  モデルの局の結末の見込みの出力（局の実際の結果から。reward.py の `end_labels`）。ほかの読みのモデル（手牌価値
  モデル、相手の読みのモデルのほかの出力、局の分析モデル）と、押し引きのモデルは、固定で使う。

1回の更新：
1. 1局勝負を `learn_games` 局打つ（学ぶ席1つに最新の重み、ほかの3席に相手。学ぶ席は卓ごとに回す。相手は下の
   「学習の卓の相手」）。
   リーチ棒が出たら、席ごとに `learn_task_redraw` の確率で、そのときの点数状況から局情報を作り直す。同じ局の
   始まりから `learn_repeats` 回打つ（学ぶ側の席の配牌はそのまま、ほかの3席の手牌と山を配り直す）。打牌は、
   打牌選択の網の確率で選び、わざと選ぶ決まり（`Explore`）でわざと選ぶ。
2. 学ばせるものを、`learn_epochs` 回なぞる。
3. 判断の場面の材料と、学ぶ席の局ごとの結果を記録する（learn_numbers.py の `record_steps`）。

条件（どれも設定の項目で、起動の引数で変える。ソースは書き換えない。config.py の `AiConfig` の learn_ の項目）：

- 学習の卓の相手（`learn_opponents`）：gens（過去の世代と全ツッパの機械を混ぜる。下の「学習の卓の相手」）か
  machines（全ツッパの機械3人）。
- 評価の相手（`learn_eval_against`）：newest（いちばん新しい世代。まだなければ全ツッパの機械）か machines。
- 評価で有意に勝ったとき（`learn_on_win`）：promote（世代を残して続ける）か stop（止める）。
- 押し引きのお題：押しの度合いの決め方（`learn_push_rule`・`learn_eval_push_rule`）と、足し引きの量
  （`learn_order_scale`・`learn_order_turn`・`learn_order_reverse`）（reward.py の `PushOrders`）。
- 局の途中でお題を作り直す確率（`learn_task_redraw`）、対局の長さ（`learn_game_mode`）、わざと選ぶ決まり
  （`learn_explore_action`・`learn_call_chances`・`learn_no_call_share`。agent.py の `Explore`）。

2026-12-04 までのやり方（全ツッパの機械だけを相手に学び、勝てば止める）は、`--learn-opponents machines
--learn-eval-against machines --learn-on-win stop`。

世代：上手くなったかを測る目安の相手。最新の重みが目安の相手に勝ったら、その重みを凍らせて次の世代として残し
（RUN/gens/世代の番号.pt と RUN/gens.jsonl）、次からの目安の相手にする。目安の相手は、いちばん新しい世代（世代が
まだなければ、全ツッパの機械）。

- 評価（`evaluate`）：`learn_eval_every` 回の更新ごとに、このAI1人と評価の相手3人で、`learn_eval_games` 回打つ
  （いちばん選びやすい候補を選ぶ。押し引きのお題は評価の決め方）。結果を記録し（learn_numbers.py の `record_eval`）、
  平均着順が 2.5 より有意に良ければ（片側の水準 `learn_promote_p`）、`learn_on_win` のとおりにする。
- 頭打ちでは止めない（2026-12-06。利用者の指示）。止めるかどうかは利用者が決める。
- 学習の卓の相手：卓ごとに、ほかの3席それぞれに、`learn_newest_share` の割合で目安の相手を、残りで「古い相手」を
  座らせる。古い相手は、更新ごとに、全ツッパの機械と目安の相手より古い世代から1つ引く（1回の更新で網に通す打ち手の種類を
  3つまでに抑える）。いちばん新しい相手だけと打つと、その相手の癖に強いだけの打ち方になるので、古い相手を混ぜる。
  世代がまだなければ、3席とも全ツッパの機械。

進み具合の画面は、学習の中では上げない。学習とは別に動かしている上げ役（publish.py の `--watch`）が、学習のフォルダの
記録を見て上げる。

    python -m riichienv.ai.learn --updates N --fresh     # 始め直す
    python -m riichienv.ai.learn --updates N --resume    # 続きから（前の回の設定を土台に、渡した引数だけ変える）
    python -m riichienv.ai.learn --updates N --resume --learn-eval-against machines   # 評価の相手を機械にする

設定の項目（config.py の `AiConfig`）は、どれも `--項目の名前`（_ を - にする）で変えられる。

RUN（`--run`）は、渡さなければ ~/mahjong-runs/discard（runs.py）。`--fresh` は、前の中身を ~/mahjong-runs/archive
に移して始め直し、次のものを引き継ぐ（引数で渡せば、そちらを使う）：

- 手牌価値モデル（`--evals`）：~/mahjong-runs/solo/solo.pt（手牌価値モデルの学習の今の網）。
- 局の分析モデル（`--analysis`）：前の中身の analysis.pt。お題を作るのに要る。
- 相手の読みのモデル（`--opp`）：前の中身の learn.pt の、相手の読みのモデルの重み。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict

import numpy as np
import torch
from torch import nn

from . import agent as ag
from . import learn_numbers as nb
from . import memory, nets, reward, runs
from . import play as pl
from .analysis import load_analysis
from .checkpoint import resolve_device, save_cpu
from .config import AiConfig, add_config_arguments, config_from_args
from .inputs import fill
from .solo_nets import load_brain as load_evals

LEARN_SEED = 9_000_000_000_000  # 学習の対局の卓の番号の始まり（山は、対局ごとにその場で引いた乱数で決まる）
SEEDS_PER_UPDATE = 10_000  # 更新1回ごとの、学習の対局の卓の番号の幅
# 選び方の設定の項目と、選べる値
CHOICES = {
    "learn_opponents": ("gens", "machines"),
    "learn_eval_against": ("newest", "machines"),
    "learn_on_win": ("promote", "stop"),
}
EVAL_SEED = 9_500_000_000_000


def chunk_size(cfg: AiConfig) -> int:
    """ミニバッチを小分けに通す大きさ（MPS で埋める大きさも同じ）。ミニバッチより大きくしない。"""
    return min(cfg.learn_chunk, cfg.learn_minibatch) if cfg.learn_chunk > 0 else cfg.learn_minibatch


class Trainer:
    def __init__(
        self,
        run: str,
        cfg: AiConfig,
        resume: bool,
        evals: str | None = None,
        analysis: str | None = None,
        opp: str | None = None,
    ):
        self.run, self.cfg = run, cfg
        self.device = resolve_device(cfg.device)
        os.makedirs(run, exist_ok=True)
        evals_path = os.path.join(run, "evals.pt")
        if evals:
            shutil.copyfile(evals, evals_path)
        if not os.path.exists(evals_path):
            raise SystemExit("一人麻雀の評価モデルがない（--evals で、学習の済んだ網を渡す）")
        self.evals = load_evals(evals_path, self.device, need_odds=True)
        for p in self.evals.parameters():
            p.requires_grad_(False)
        analysis_path = os.path.join(run, "analysis.pt")
        if analysis:
            shutil.copyfile(analysis, analysis_path)
        if not os.path.exists(analysis_path):
            raise SystemExit("局の分析モデルがない（--analysis で、学習の済んだ網を渡す。お題を作るのに使う）")
        self.analysis, _ = load_analysis(analysis_path, self.device)
        pay = pl.rank_payoff(cfg.rule, cfg.learn_game_mode)
        self.scale = float(pay[0] - pay[-1])  # 成績の式の1着とラスの差（正解の値を、局情報と同じ単位にそろえる）
        torch.manual_seed(cfg.seed)
        self.brain = ag.Brain(cfg.brain_width, cfg.brain_layers).to(self.device)
        if opp:
            self._load_opp(opp)
        self.opt = torch.optim.Adam(self.learned(), cfg.learn_lr)
        for name, allowed in CHOICES.items():
            if getattr(cfg, name) not in allowed:
                flag = "--" + name.replace("_", "-")
                raise SystemExit(f"{flag} は {' か '.join(allowed)}（渡されたもの：{getattr(cfg, name)}）")
        self.orders = reward.PushOrders.from_config(cfg)
        self.eval_orders = reward.PushOrders.from_config(cfg, evaluation=True)
        self.explore = ag.Explore(cfg.learn_explore_action, cfg.learn_call_chances, cfg.learn_no_call_share)
        # 学ぶ席のお題の作り手を、打ち手の種類ごとに替えるもの（学習の対局と評価の対局。None なら、ほかの席と同じ
        # `orders`・`eval_orders`）。押し引きの学習（push_learn.py）が、押し引きの網に替える
        self.seat_orders: dict | None = None
        self.eval_seat_orders: dict | None = None
        self.gens = self._load_gens()  # 世代の番号 → 凍らせた網
        self.updates = 0
        # 続けていく対局ごとの、次の局の始まり（None は対局の最初）
        self.chains: list[dict | None] = [None] * self.chain_count()
        state = os.path.join(run, "learn.pt")
        if resume and os.path.exists(state):
            d = torch.load(state, map_location=self.device, weights_only=False)
            self.brain.load_saved(d["brain"])
            self.opt.load_state_dict(d["opt"])
            self.updates = d["updates"]
            chains = d.get("chains", [])
            self.chains[: len(chains)] = chains[: self.chain_count()]
        # 相手の読みのモデルは、局の結末の見込みの出力（`end`・`draw`）だけを学ばせ、ほかは固定。押し引きの網は、この
        # 段階では使わず、学ばせない
        for p in (*self.brain.opp.parameters(), *self.brain.push.parameters(), *self.analysis.parameters()):
            p.requires_grad_(False)
        for p in self.learned():
            p.requires_grad_(True)
        self.brain.opp.eval()
        self.analysis.eval()

    def learned(self) -> list[nn.Parameter]:
        """学ばせる重み：打牌選択の網と、相手の読みのモデルの局の結末の見込みの出力。"""
        opp = self.brain.opp
        return [*self.brain.discard.parameters(), *opp.end.parameters(), *opp.draw.parameters()]

    def _load_opp(self, path: str) -> None:
        """前の回の learn.pt から、相手の読みのモデルの重みを読む（局の結末の見込みの出力は、新しく学ぶ）。"""
        d = torch.load(path, map_location=self.device, weights_only=False)
        state = {k[len("opp.") :]: v for k, v in d["brain"].items() if k.startswith("opp.")}
        missing = [k for k in self.brain.opp.state_dict() if k not in state]
        if not all(k.startswith(("end.", "draw.")) for k in missing):
            raise SystemExit(f"相手の読みのモデルの形が、今の網と合わない：{missing}")
        self.brain.opp.load_state_dict(state, strict=False)

    # ---- 世代 ----

    def _frozen(self, state: dict) -> ag.Brain:
        brain = ag.Brain(self.cfg.brain_width, self.cfg.brain_layers).to(self.device)
        brain.load_saved(state)
        brain.eval()
        for p in brain.parameters():
            p.requires_grad_(False)
        return brain

    def _load_gens(self) -> dict[int, ag.Brain]:
        folder = os.path.join(self.run, nb.GENS)
        out = {}
        for row in nb.gens_log(self.run):
            d = torch.load(os.path.join(folder, f"{row['gen']:03d}.pt"), map_location=self.device, weights_only=False)
            out[row["gen"]] = self._frozen(d["brain"])
        return out

    def growing(self) -> bool:
        """評価で有意に勝ったとき、世代を残して続けるか（`learn_on_win` が promote）。"""
        return self.cfg.learn_on_win == "promote"

    def newest(self) -> pl.SeatKind:
        """いちばん新しい世代（世代がまだなければ、全ツッパの機械）。"""
        return max(self.gens) if self.gens else pl.MACHINE

    def bench(self) -> pl.SeatKind:
        """評価の相手（`learn_eval_against`）：newest なら `newest`、machines なら全ツッパの機械。"""
        return self.newest() if self.cfg.learn_eval_against == "newest" else pl.MACHINE

    def promote(self, ev: dict) -> int:
        """今の重みを凍らせて、次の世代として残す（RUN/gens/ と RUN/gens.jsonl）。残した世代の番号を返す。"""
        gen = len(self.gens)
        against = self.bench()
        folder = os.path.join(self.run, nb.GENS)
        os.makedirs(folder, exist_ok=True)
        save_cpu({"brain": self.brain.state_dict(), "updates": self.updates}, os.path.join(folder, f"{gen:03d}.pt"))
        self.gens[gen] = self._frozen(self.brain.state_dict())
        row = {
            "gen": gen,
            "update": self.updates,
            "against": nb.MACHINE_GEN if against == pl.MACHINE else against,
            "rank_mean": round(ev["rank_mean"], 4),
            "rank_p": ev["rank_p"],
        }
        with open(os.path.join(self.run, nb.GENS_LOG), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return gen

    # ---- 対局 ----

    def chain_count(self) -> int:
        """更新ごとに続けていく対局の数（学習の卓の数。押し引きの学習は、配牌の数）。"""
        return self.cfg.learn_games

    def opponents(self, rng: np.random.Generator) -> list[tuple[pl.SeatKind, pl.SeatKind, pl.SeatKind]]:
        """続けていく対局ごとの、ほかの3席の相手（docstring の「学習の卓の相手」）。"""
        games, newest, share = self.chain_count(), self.newest(), self.cfg.learn_newest_share
        if self.cfg.learn_opponents == "machines" or newest == pl.MACHINE:
            return [(pl.MACHINE,) * 3] * games
        older = [pl.MACHINE, *(g for g in self.gens if g != newest)]
        old = older[int(rng.integers(len(older)))]
        return [tuple(newest if rng.random() < share else old for _ in range(3)) for _ in range(games)]

    def specs(self) -> list[pl.TableSpec]:
        """1局勝負の卓：`learn_game_mode` の対局の、卓ごとの続きの局を配牌から1局（`chains`）。"""
        u, cfg = self.updates, self.cfg
        others = self.opponents(np.random.default_rng([cfg.seed, u]))
        return [
            pl.TableSpec(
                LEARN_SEED + u * SEEDS_PER_UPDATE + i,
                cfg.learn_game_mode,
                i % 4,
                pl.seated(i % 4, others[i]),
                self.chains[i],
                cfg.learn_repeats,
                True,
                cfg.learn_task_redraw,
            )
            for i in range(cfg.learn_games)
        ]

    def advance(self, results: list[pl.Result]) -> None:
        """卓ごとに、終わった局の次の局の始まりを、次の更新の始まりにする（対局が終われば None）。"""
        base = LEARN_SEED + self.updates * SEEDS_PER_UPDATE
        for r in results:
            self.chains[r.seed - base] = r.next_start

    def collect(self) -> tuple[list[pl.Segment], list[pl.Result], pl.Timing]:
        timing = pl.Timing()
        segs: list[pl.Segment] = []

        def keep(seg: pl.Segment):
            for st in seg.steps:
                st.scene = ag.half(st.scene)
            segs.append(seg)

        results = pl.play(
            self.specs(),
            {pl.LATEST: self.brain, **self.gens},
            self.evals,
            self.analysis,
            self.cfg.rule,
            self.device,
            self.cfg.n_envs,
            on_segment=keep,
            seed_rng=self.updates,
            timing=timing,
            threads=self.cfg.learn_threads or None,
            explore=self.explore,
            orders=self.orders,
            seat_orders=self.seat_orders,
        )
        return segs, results, timing

    # ---- 学ぶ ----

    def targets(self, segs: list[pl.Segment]) -> dict:
        """場面ごとの、相手の読みのモデルの局の結末の見込みの正解（reward.py の `end_labels`）：相手ごとの、その局で
        和了したか（won）と、和了したときの区分（klass。和了していなければ −1）と、その局が流局で終わったか（drawn）。
        打牌選択モデルの正解（候補ごとの点数）は、なぞるときに計算する（reward.py の `candidate_scores`）。"""
        steps, won, klass, drawn = [], [], [], []
        for seg in segs:
            w, k, d = reward.end_labels(seg)
            for st in seg.steps:
                steps.append(st)
                won.append(w)
                klass.append(k)
                drawn.append(d)
        return {
            "steps": steps,
            "won": np.array(won, np.float32).reshape(-1, nets.OPPONENTS),
            "klass": np.array(klass, np.int64).reshape(-1, nets.OPPONENTS),
            "drawn": np.array(drawn, np.float32),
        }

    def _inputs(self, mb: list, chunk: int):
        """場面の並びを、網に通す入力にする（MPS では端数を写しで埋める）：入力、手牌価値モデルの確率、和了の
        候補の中身。"""
        dev = self.device
        rows = fill(mb, dev, chunk)
        scenes = [ag.full(s.scene) for s in rows]
        x = ag.to_batch(scenes, [s.groups for s in rows], [s.view for s in rows], dev)
        odds = np.zeros((len(rows), x["cand"].shape[1], nets.ODDS_DIM), np.float32)
        for i, s in enumerate(rows):
            odds[i, : len(s.choice.odds)] = s.choice.odds
        return rows, x, torch.from_numpy(odds).to(dev), ag.win_batch(scenes, x["cand"].shape[1], dev)

    def _fit_chunk(self, tg: dict, idx, n: int, chunk: int) -> dict:
        """ミニバッチの小分け1つ：損失の勾配を足し（`backward`）、記録の値の寄与（小分けの和 ÷ n）を返す。損失は2つ：

        - 打牌選択（every）：−Σ 候補（打牌選択の網が候補を選ぶ確率 × 候補ごとの点数 S(c)。reward.py の
          `candidate_scores`）。点数の高い候補ほど選びやすくする。
        - 局の結末の見込み（ends）：相手の読みのモデルの、相手ごとの局の終わりまでに和了するかの2値の交差エントロピー、
          和了した相手の区分の交差エントロピー、局が流局で終わるかの2値の交差エントロピーの和。"""
        dev, brain = self.device, self.brain
        mb = [tg["steps"][j] for j in idx]
        m = len(mb)
        rows, x, odds, win = self._inputs(mb, chunk)
        opp = brain.reads(x)
        orders = torch.from_numpy(np.stack([s.choice.orders() for s in rows])).to(dev)
        parts = ag.score_parts(x, opp, odds, win)
        logits = brain.discard_out(parts, orders, x["cand_mask"])
        prob = torch.softmax(logits[:m].float(), -1)
        with torch.no_grad():
            scores = reward.candidate_scores(parts, orders, x["cand_mask"], self.cfg.learn_order_weight)[:m]
        every = -(prob * scores).sum() / n
        end, draw = brain.opp.ends(x)
        end, draw = end[:m].float(), draw[:m].float()
        won = torch.from_numpy(tg["won"][idx]).to(dev)
        klass = torch.from_numpy(tg["klass"][idx]).to(dev)
        drawn = torch.from_numpy(tg["drawn"][idx]).to(dev)
        bce = nn.functional.binary_cross_entropy_with_logits
        hit = klass >= 0
        ends = bce(end[..., 0], won, reduction="sum") / n + bce(draw, drawn, reduction="sum") / n
        if hit.any():
            ends = ends + nn.functional.cross_entropy(end[..., 1:][hit], klass[hit], reduction="sum") / n
        total = every + ends
        if not torch.isfinite(total):
            raise FloatingPointError("学習の損失が有限でない")
        total.backward()
        return {"loss_every": float(every.detach()), "loss_ends": float(ends.detach())}

    def fit(self, tg: dict) -> dict:
        cfg, brain = self.cfg, self.brain
        brain.train()
        brain.opp.eval()
        brain.push.eval()
        rng = np.random.default_rng([cfg.seed, self.updates, 1])
        params = self.learned()
        chunk = chunk_size(cfg)
        stats: dict[str, list[float]] = {}
        for _ in range(cfg.learn_epochs):
            order = rng.permutation(len(tg["steps"]))
            for i in range(0, len(order), cfg.learn_minibatch):
                idx = order[i : i + cfg.learn_minibatch]
                sums: dict[str, float] = {}
                self.opt.zero_grad(set_to_none=True)
                for c in range(0, len(idx), chunk):
                    for k, v in self._fit_chunk(tg, idx[c : c + chunk], len(idx), chunk).items():
                        sums[k] = sums.get(k, 0.0) + v
                nn.utils.clip_grad_norm_(params, 1.0)
                self.opt.step()
                # 候補の数が小分けごとに違うので、GPU の空きが形ごとに溜まる。ミニバッチごとに返す
                memory.empty_gpu_cache(memory.gpu_in_use(self.device))
                for k, v in sums.items():
                    stats.setdefault(k, []).append(v)
        return {k: float(np.mean(v)) for k, v in stats.items()}

    def update(self) -> dict:
        t0 = time.time()
        segs, results, timing = self.collect()
        self.advance(results)
        t1 = time.time()
        memory.empty_gpu_cache(memory.gpu_in_use(self.device))
        tg = self.targets(segs)
        steps = tg["steps"]
        stats = self.fit(tg) if steps else {}
        t2 = time.time()
        memory.empty_gpu_cache(memory.gpu_in_use(self.device))
        self.updates += 1
        nb.record_steps(self.run, self.updates, segs)
        row = {
            "update": self.updates,
            "games": len(results),
            "steps": len(steps),
            "seconds": round(time.time() - t0, 1),
            "seconds_collect": round(t1 - t0, 1),
            "seconds_fit": round(t2 - t1, 1),
            "by_rank": nb.by_rank(segs),
            "push_share": nb.push_share(steps),
            **stats,
            **timing.row(),
            **memory.usage(self.device),
        }
        self.save()
        return row

    def save(self) -> None:
        save_cpu(
            {
                "brain": self.brain.state_dict(),
                "opt": self.opt.state_dict(),
                "updates": self.updates,
                "chains": self.chains,
            },
            os.path.join(self.run, "learn.pt"),
        )

    def evaluate(
        self, games: int, seed: int = EVAL_SEED, trial: reward.Trial | None = None
    ) -> tuple[list[pl.Result], nb.StepRows | None]:
        """このAI1人と評価の相手（`bench`）3人で、`learn_game_mode` の対局を打つ（わざと選ぶことをせず、いちばん
        選びやすい候補を選ぶ）。集計はしない（learn_numbers.py の `record_eval` で記録に残す）。このAIの席の判断の
        場面は、局が終わるたびに材料の行にして返す（`StepRows`。押し引きの指示に従えたかを、選び方の乱数を混ぜずに
        測るため）。`trial`（性能試験。reward.py の `TRIALS`）を渡すと、お題の一部をその試験のものに替えて打ち、
        場面の材料は残さない（実際の結果だけを数える）。"""
        cfg = self.cfg
        rows = nb.StepRows() if trial is None else None
        results = pl.play(
            pl.eval_tables(seed, games, cfg.learn_game_mode, self.bench()),
            {pl.LATEST: self.brain, **self.gens},
            self.evals,
            self.analysis,
            cfg.rule,
            self.device,
            cfg.n_envs,
            greedy=True,
            on_segment=None if rows is None else rows.add,
            orders=self.eval_orders if trial is None else reward.PushOrders.from_config(cfg, True, trial),
            seat_orders=self.eval_seat_orders,
        )
        return results, rows


def trials_due(tr: Trainer) -> bool:
    """この評価で性能試験（reward.py の `TRIALS`）も打つか：まだ打っていなければ打ち、そのあとは前の試験から
    `learn_trial_every` 回の評価ごと（更新の回数で `learn_trial_every` × `learn_eval_every` 回あと）。0 なら
    打たない。"""
    every = tr.cfg.learn_trial_every
    last = nb.last_trial(tr.run)
    return every > 0 and (last is None or tr.updates - last >= every * tr.cfg.learn_eval_every)


def record_evaluation(tr: Trainer, trials: tuple[reward.Trial, ...] = ()) -> dict:
    """目安の相手と評価の対局を打って記録し（RUN/eval/ と RUN/learn_eval.jsonl。進み具合の画面は、ここから描く）、
    評価の数字（learn_numbers.py の `eval_numbers`）を返す。打牌選択の学習と押し引きの学習で共通。`trials`
    （性能試験）を渡すと、評価の対局と同じ配牌と山で試験ごとに打ち、RUN/trials/試験/ に記録して、評価の対局と試験の
    実際の結果（learn_numbers.py の `trial_numbers`）を評価の行に足す。"""
    cfg, t0, bench = tr.cfg, time.time(), tr.bench()
    against = nb.MACHINE_GEN if bench == pl.MACHINE else int(bench)
    results, rows = tr.evaluate(cfg.learn_eval_games)
    path = nb.record_eval(tr.run, tr.updates, results, against, rows)
    with np.load(path) as rec:
        ev = nb.eval_numbers(rec)  # 世代を残すかを決めるため（数字は残さない。画面の側が記録から計算する）
        done = {"base": nb.trial_numbers(rec)} if trials else {}
    for trial in trials:
        played, _ = tr.evaluate(cfg.learn_eval_games, trial=trial)
        folder = os.path.join(nb.TRIALS, trial.key)
        with np.load(nb.record_eval(tr.run, tr.updates, played, against, folder=folder)) as rec:
            done[trial.key] = nb.trial_numbers(rec)
    row = {"update": tr.updates, "games": ev["games"], "seconds": round(time.time() - t0, 1)}
    if done:
        row["trials"] = done
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(os.path.join(tr.run, "learn_eval.jsonl"), "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return ev


def evaluate_and_promote(tr: Trainer) -> bool:
    """評価を記録し（`record_evaluation`）、平均着順が 2.5 より有意に良ければ、gens なら次の世代を残す。勝ったかを
    返す。"""
    cfg, bench = tr.cfg, tr.bench()
    ev = record_evaluation(tr, reward.TRIALS if trials_due(tr) else ())
    if ev["rank_p"] >= cfg.learn_promote_p:
        return False
    name = "全ツッパの機械" if bench == pl.MACHINE else f"世代{bench}"
    won = f"{name}を相手にした平均着順 {ev['rank_mean']:.3f} が、2.5 より有意に良い（p＝{ev['rank_p']:.4f}）。"
    print(won + (f"世代{tr.promote(ev)}として残す" if tr.growing() else "止める"), flush=True)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run", default=runs.folder(runs.DISCARD), help="学習のフォルダ（渡さなければ ~/mahjong-runs/discard）"
    )
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="前の中身を ~/mahjong-runs/archive に移して、始め直す")
    parser.add_argument(
        "--evals", help="一人麻雀の評価モデルの網（solo.pt など。初めての回に渡す。RUN/evals.pt に写す）"
    )
    parser.add_argument(
        "--opp",
        help="相手の読みのモデルの重みを読む、前の回の learn.pt（初めての回に渡す。局の結末の見込みは新しく学ぶ）",
    )
    parser.add_argument(
        "--analysis",
        help="局の分析モデル（analysis.pt。お題を作るのに使う。渡さなければ、RUN にあるもの。なければ止まる）",
    )
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args, args.run if args.resume else None)
    if args.fresh and args.resume:
        raise SystemExit("--fresh と --resume は一緒に使えない")
    evals, analysis, opp = args.evals, args.analysis, args.opp
    if args.fresh:
        old = runs.start_over(args.run)
        carry = lambda name: os.path.join(old, name) if old and os.path.exists(os.path.join(old, name)) else None  # noqa: E731
        evals = evals or os.path.join(runs.folder(runs.SOLO), "solo.pt")
        analysis = analysis or carry("analysis.pt")
        opp = opp or carry("learn.pt")
    elif not args.resume and os.path.exists(os.path.join(args.run, "learn.pt")):
        raise SystemExit(f"{args.run} に前の回がある。続きから回すなら --resume、始め直すなら --fresh を付ける")
    runs.keep_output(args.run)
    tr = Trainer(args.run, cfg, args.resume, evals, analysis, opp)
    save_config(args.run, cfg)
    # 評価で勝ったときに止めるのは `learn_on_win` が stop のときだけ。頭打ちでは止めない
    run_updates(tr, args.run, args.updates, lambda t: evaluate_and_promote(t) and not t.growing())


def load_config(args: argparse.Namespace, base_run: str | None) -> AiConfig:
    """設定：`base_run` の learn_config.json（前の回の設定。なければ既定値）を土台に、渡した引数だけ変える
    （打牌選択の学習と押し引きの学習で共通）。"""
    saved = os.path.join(base_run, "learn_config.json") if base_run else None
    base = None
    if saved and os.path.exists(saved):
        with open(saved, encoding="utf-8") as f:
            base = AiConfig.from_dict(json.load(f))
    return config_from_args(args, base)


def save_config(run: str, cfg: AiConfig) -> None:
    """設定を RUN/learn_config.json に残す（続きから始めるときの土台）。"""
    with open(os.path.join(run, "learn_config.json"), "w") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=1)


def run_updates(tr: Trainer, run: str, updates: int, on_eval) -> None:
    """更新を `updates` 回回す（打牌選択の学習と押し引きの学習で共通。push_learn.py）：更新の行を画面と
    RUN/learn_log.jsonl に書き、`learn_eval_every` 回ごとに評価（`on_eval(tr)`。止めるなら True を返す）をする。
    画面は、ここでは上げない（publish.py の `--watch` が、記録を見て上げる）。"""
    cfg = tr.cfg
    for _ in range(updates):
        row = tr.update()
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with open(os.path.join(run, "learn_log.jsonl"), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if tr.updates % cfg.learn_eval_every == 0 and on_eval(tr):
            break


if __name__ == "__main__":
    main()
