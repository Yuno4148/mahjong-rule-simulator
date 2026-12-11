"""押し引きのモデルの学習：打牌選択モデルとほかのモデルは固定し、押し引きのモデル（nets.py の `PushNet`）だけを
学ばせる（設計書9章「押し引きのモデルを学ばせる段階」）。打牌選択モデルの学習（learn.py）で、打牌選択モデルが
押し引きの度合いに従って打つようになった後に使う。

- 押し引きのモデルは、毎巡、局面に加えて、配牌から前の巡までに自分が出した押し引き（nets.py の `history_row`）を
  受け取り、その巡の押し引きの度合い（押しの度合い・相手ごとの引く度合い）を出す。配牌から終局までの、
  押し引きの変え方の連なりは、モデルが前の巡までの自分の押し引きを受けて、毎巡その続きを決めることでできる。
- 打ち比べ：更新1回で `push_deals` 個の配牌を、それぞれ `push_copies` 回打つ。同じ配牌の卓は、同じ山の種と同じ
  始まりで作り、卓ごとに、ほかの3席の手牌と山だけを配り直す（play.py の `TableSpec.deal`）。学ぶ席は、毎巡、
  押し引きのモデルの度合いのロジットに、学ぶための乱数（標準偏差 `push_explore` の正規分布）を足して試す
  （`NetOrders`）ので、回ごとに違う連なりになる。ほかの3席（残した世代と全ツッパの機械）は、打牌選択モデルの学習と
  同じ適当なお題（reward.py の `PushOrders`）で打つ。
- 良し悪し：同じ配牌の全部の回の局の成績の平均が、その配牌を今のモデルで打ったときの期待値（基準）。回ごとの局の
  成績 − 基準が、その回の連なりの良し悪し。良かった回の連なりは、その回の毎巡の度合い（乱数を足した後のロジット）を、
  その巡の局面と前の巡までの押し引きのもとで出しやすく、悪かった回は出しにくくする（正規分布の対数確率 × 良し悪し）。
  基準は実際に打った平均なので、成績の見込みをモデルに覚えさせない。
- 評価（`learn_eval_every` 回の更新ごと）：打牌選択の学習の評価（learn.py の `record_evaluation`）を、このAIの席だけ
  押し引きのモデルのお題（乱数を足さない）で打つ。平均着順が 2.5 より有意に良ければ、押し引き＋打牌で、評価の相手
  （打牌選択の学習で残した世代）に勝ち越せている。記録も画面も、打牌選択の学習と同じ。世代は残さない。
- 押し引きの学習で書くのは、打牌選択の学習と違うところ（学ばせる網・卓の作り方・学ぶ席のお題の出し方・正解と
  損失）だけ。評価・設定の読み書き・更新の回し方は、learn.py のものを使う。
- 更新の回し方は、打牌選択の学習と同じ（learn.py の `run_updates`）。頭打ちで止めない。進み具合の画面は、
  打牌選択の学習と同じ作りの画面（learn_report.html）を、押し引きの学習の画面として、上げ役（publish.py の
  `--watch`）が記録を見て上げる（画面の上の切り替えで、打牌選択の学習の画面と行き来する）。

条件は設定の項目（config.py の `AiConfig` の push_ の項目と、評価の間隔などの learn_ の項目）。learn_config.json に
残り、続きからも引き継ぐ。

    python -m riichienv.ai.push_learn --updates N --fresh     # 打牌選択の学習のフォルダから、網を写して始める
    python -m riichienv.ai.push_learn --updates N --resume    # 続きから

RUN（`--run`）は、渡さなければ ~/mahjong-runs/push。`--fresh` は、打牌選択の学習のフォルダ（`--discard`。渡さなければ
~/mahjong-runs/discard）から、手牌価値モデル（evals.pt）・局の分析モデル（analysis.pt）・残した世代（gens/ と
gens.jsonl）・今の重み（learn.pt の網）を写して始める。
"""

from __future__ import annotations

import argparse
import os
import secrets
import shutil

import numpy as np
import torch
from torch import nn

from . import agent as ag
from . import learn_numbers as nb
from . import nets, runs
from . import play as pl
from .config import AiConfig, add_config_arguments
from .learn import LEARN_SEED, SEEDS_PER_UPDATE, Trainer, load_config, record_evaluation, run_updates, save_config

ORDER_WIDTH = 1 + nets.OPPONENTS  # お題のロジットの幅：押し・相手ごとの引く


class NetOrders:
    """押し引きの網でお題を出す（agent.py の `choose` に `orders` として渡す）。網は、局面と、配牌から前の巡までの
    押し引き（`history`）を受け取る。`explore` が正なら、ロジットに標準偏差 `explore` の正規分布の乱数を足す。返す
    もの：押しの度合い（B）・相手ごとの引く度合い（B, 3）と、乱数を足した後のロジット（B, ORDER_WIDTH。`Choice.raw`
    に残る）。"""

    def __init__(self, explore: float = 0.0):
        self.explore = explore

    def __call__(self, x: dict, u, odds, brain: ag.Brain, opp: dict, history, **_):
        g, pull = brain.push(nets.read_inputs(x, opp, odds), history)
        mean = torch.cat([g[:, None], pull], -1).float()
        raw = mean + self.explore * torch.randn_like(mean) if self.explore > 0 else mean
        s = torch.sigmoid(raw)
        return s[:, 0], s[:, 1:], raw


class PushTrainer(Trainer):
    """押し引きのモデルだけを学ばせる。卓は、同じ配牌の写しを並べる（`specs`）。相手・続きの局・保存は、打牌選択の
    学習（`Trainer`）と同じ。"""

    def __init__(self, run: str, cfg: AiConfig, resume: bool, brain: str | None = None):
        super().__init__(run, cfg, resume)
        if brain:  # 始めるとき：打牌選択の学習の今の重み（網全体）を読む
            d = torch.load(brain, map_location=self.device, weights_only=False)
            self.brain.load_saved(d["brain"])
        for p in self.brain.parameters():
            p.requires_grad_(False)
        for p in self.learned():
            p.requires_grad_(True)
        for group in self.opt.param_groups:
            group["lr"] = cfg.push_lr
        # 学ぶ席だけ、押し引きの網でお題を出す（学習の対局は乱数を足し、評価の対局は足さない）。ほかは打牌選択の
        # 学習と同じ
        self.seat_orders = {pl.LATEST: NetOrders(cfg.push_explore)}
        self.eval_seat_orders = {pl.LATEST: NetOrders(0.0)}

    def learned(self) -> list[nn.Parameter]:
        """学ばせる重み：押し引きの網だけ。"""
        return list(self.brain.push.parameters())

    def chain_count(self) -> int:
        """続けていく対局の数：配牌の数（`push_deals`）。"""
        return self.cfg.push_deals

    def specs(self) -> list[pl.TableSpec]:
        """1局勝負の卓：`push_deals` 個の配牌を、それぞれ `push_copies` 卓に配る（同じ配牌の卓は、同じ山の種・同じ
        始まり・同じ相手。ほかの3席の手牌と山は卓ごとに配り直す）。卓の番号は、配牌の順 × `push_copies` ＋ 写しの順。"""
        u, cfg = self.updates, self.cfg
        if cfg.push_deals * cfg.push_copies > SEEDS_PER_UPDATE:
            raise ValueError(f"更新1回の卓の数（push_deals × push_copies）は {SEEDS_PER_UPDATE} まで")
        others = self.opponents(np.random.default_rng([cfg.seed, u]))
        out = []
        for i in range(cfg.push_deals):
            deal = secrets.randbits(62)
            seats = pl.seated(i % 4, others[i])
            for k in range(cfg.push_copies):
                seed = LEARN_SEED + u * SEEDS_PER_UPDATE + i * cfg.push_copies + k
                start = self.chains[i]
                out.append(
                    pl.TableSpec(seed, cfg.learn_game_mode, i % 4, seats, start, 1, True, cfg.learn_task_redraw, deal)
                )
        return out

    def advance(self, results: list[pl.Result]) -> None:
        """配牌ごとに、1つ目の卓の、終わった局の次の局の始まりを、次の更新の始まりにする（対局が終われば None）。"""
        base = LEARN_SEED + self.updates * SEEDS_PER_UPDATE
        for r in results:
            i, k = divmod(r.seed - base, self.cfg.push_copies)
            if k == 0:
                self.chains[i] = r.next_start

    def targets(self, segs: list[pl.Segment]) -> dict:
        """場面ごとの、その回の連なりの良し悪し：局の成績（1着とラスの差を1とする単位）− 同じ配牌の全部の回の局の成績
        の平均。"""
        by_deal: dict[int, list[float]] = {}
        for seg in segs:
            by_deal.setdefault(seg.deal, []).append(seg.reward / self.scale)
        base = {d: float(np.mean(v)) for d, v in by_deal.items()}
        steps, adv = [], []
        for seg in segs:
            for st in seg.steps:
                steps.append(st)
                adv.append(seg.reward / self.scale - base[seg.deal])
        return {"steps": steps, "adv": np.array(adv, np.float32)}

    def _fit_chunk(self, tg: dict, idx, n: int, chunk: int) -> dict:
        """ミニバッチの小分け1つ。損失：−Σ 場面（良し悪し × 乱数を足した後のロジットの、網のロジットを平均とする正規
        分布の対数確率）。網には、その場面の局面と、前の巡までの押し引きを渡す。ほかに、網のお題の場面の間の散らばり
        （spread）を返す。"""
        dev, brain = self.device, self.brain
        mb = [tg["steps"][j] for j in idx]
        m = len(mb)
        rows, x, odds, _ = self._inputs(mb, chunk)
        opp = brain.reads(x)
        history = torch.from_numpy(np.stack([s.choice.history for s in rows])).to(dev)
        g, pull = brain.push(nets.read_inputs(x, opp, odds), history)
        mean = torch.cat([g[:, None], pull], -1)[:m].float()
        raw = torch.from_numpy(np.stack([s.choice.raw for s in rows[:m]])).to(dev).float()
        adv = torch.from_numpy(tg["adv"][idx]).to(dev)
        sigma = max(self.cfg.push_explore, 1e-3)
        logp = -((raw - mean) ** 2).sum(-1) / (2 * sigma * sigma)
        policy = -(adv * logp).sum() / n
        if not torch.isfinite(policy):
            raise FloatingPointError("学習の損失が有限でない")
        policy.backward()
        return {
            "loss_policy": float(policy.detach()),
            "adv_abs": float(adv.abs().sum()) / n,
            # 網のお題のロジット（乱数を足す前）の、場面の間の標準偏差（お題ごとの平均）。網が場面を見分けているか
            # を見る。0に近づいたら、どの場面でも同じお題を出している
            "spread": float(mean.detach().std(0).mean()) * m / n,
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run", default=runs.folder(runs.PUSH), help="学習のフォルダ（渡さなければ ~/mahjong-runs/push）"
    )
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="前の中身を ~/mahjong-runs/archive に移して、始め直す")
    parser.add_argument(
        "--discard", default=runs.folder(runs.DISCARD), help="写してくる打牌選択の学習のフォルダ（--fresh のとき）"
    )
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    if args.fresh == args.resume:
        raise SystemExit("--fresh（始める）か --resume（続きから）のどちらか1つを付ける")
    # 続きからは前の回の設定を、始めるときは打牌選択の学習の設定（対局の条件）を土台にする
    cfg = load_config(args, args.run if args.resume else args.discard)
    brain = None
    if args.fresh:
        runs.start_over(args.run)
        for name in ("evals.pt", "analysis.pt", nb.GENS_LOG):
            src = os.path.join(args.discard, name)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(args.run, name))
        if os.path.isdir(os.path.join(args.discard, nb.GENS)):
            shutil.copytree(os.path.join(args.discard, nb.GENS), os.path.join(args.run, nb.GENS))
        brain = os.path.join(args.discard, "learn.pt")
    runs.keep_output(args.run)
    tr = PushTrainer(args.run, cfg, args.resume, brain)
    save_config(args.run, cfg)
    # 評価は打牌選択の学習と同じ（記録も画面も同じ）。世代は残さず、頭打ちでも止めない
    run_updates(tr, args.run, args.updates, lambda t: record_evaluation(t) is None)


if __name__ == "__main__":
    main()
