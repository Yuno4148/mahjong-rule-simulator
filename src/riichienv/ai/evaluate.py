"""評価：決まった山（seed）で、学ぶ側1人と全ツッパの機械3人が打つ。席を回し、最も高いものを選ぶ。

対局の長さごとに打つ：1局だけの対局（`eval_games` 局）と、東風戦・半荘戦（それぞれ `eval_multi_games` 局。
0なら打たない）。記録するのは、
- 1局だけの対局：素点の増減（÷1000）の平均と標準誤差
- 東風戦・半荘戦：最終的なポイントの平均と標準誤差
- どちらも：和了率・テンパイ率・放銃率（局ごと）、押し度の分布（端に張り付いた割合を含む）、押し度と
  「切った牌の危険度」「リーチ者がいるか」との関係。

1局だけの対局は、同じ山で確率どおりに選ぶ評価（`single_sample`。素点の増減と和了率だけ）も打つ。

結果は、終わった対局から1対局ずつ集計する（`Accumulator`）。対局の記録（手番・判断ごとの記録）は貯めない。

    python -m riichienv.ai.evaluate --run 学習のフォルダ [--games 512] [--multi-games 128] [--checkpoint ファイル]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .checkpoint import load_player
from .config import AiConfig, seed_ranges
from .features import Normalizer
from .game import GameResult
from .models import AiModels
from .payoff import payoff_name
from .ppo import PUSH_HIGH, PUSH_LOW
from .runner import Actor, Runner, make_game_factory

# 対局の長さごとの、1局だけ・東風戦・半荘戦の割合（1つの長さだけ打つ）。
MODE_WEIGHTS = {"single": (1.0, 0.0, 0.0), "east": (0.0, 1.0, 0.0), "half": (0.0, 0.0, 1.0)}
HIST_BINS = 1000  # 押し度の分布を持つ細かさ（分位数は、この細かさの近似）


def rank_stats(ranks) -> dict:
    """平均着順・標準誤差と、片側の p 値（帰無仮説：平均着順は 2.5。対立仮説：2.5 より小さい。正規近似）。"""
    r = np.asarray(ranks, dtype=np.float64)
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else 0.0
    z = (2.5 - float(r.mean())) / se if se > 0 else 0.0
    return {"rank_mean": float(r.mean()), "rank_stderr": se, "rank_p": 0.5 * math.erfc(z / math.sqrt(2))}


def rank_growth(means: list[float], games: int, m: int = 4) -> dict | None:
    """直近 m 回の評価の平均着順と、その前の m 回の差（良くなった量）と、その片側 95% の上の端。自動では止めない。"""
    if len(means) < 2 * m or games < 2:
        return None
    d = float(np.mean(means[-2 * m : -m]) - np.mean(means[-m:]))
    se = 1.118 * math.sqrt(2 / (m * games))  # 着順の標準偏差を約1.118とした控えめな見積もり
    return {"window": m, "gain": d, "gain_upper": d + 1.645 * se}


class Accumulator:
    """対局の結果を1対局ずつ足して、評価の数字にする。判断の数だけの記録は貯めず、集計の値だけ持つ。"""

    def __init__(self, multi: bool = False):
        self.multi = multi  # 東風戦・半荘戦（最終的なポイントも集計する）
        self.n = 0
        self.by_seed: dict[int, float] = {}  # 対局ごとの素点の増減（装置どうしの比較に使う。1対局1つの数）
        self.points: list[float] = []  # 最終的なポイント（東風戦・半荘戦）
        self.ranks: list[int] = []  # 学ぶ側の着順（東風戦・半荘戦）
        self.kyokus = np.zeros(5)  # 局の数, 和了, 放銃, テンパイ, リーチ
        self.calls = 0
        # 押し度
        self.push_n = 0
        self.hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.low = 0
        self.high = 0
        self.sum_p = self.sum_d = self.sum_pp = self.sum_dd = self.sum_pd = 0.0
        self.cond = np.zeros((2, 3))  # [リーチ者あり・なし] × (数, 押し度の和, 危険度の和)

    def add(self, r: GameResult) -> None:
        self.n += 1
        self.by_seed[r.seed] = r.delta
        if self.multi:
            self.points.append(r.final_points)
            self.ranks.append(r.rank)
        for k in r.kyokus:
            self.kyokus += (1, k[0], k[1], k[2], k[3])
        self.calls += r.calls
        if len(r.samples) == 0:
            return
        push, danger, riichi = r.samples.arrays()
        push64, danger64 = push.astype(np.float64), danger.astype(np.float64)
        self.push_n += len(push)
        idx = np.minimum((push64 * HIST_BINS).astype(np.int64), HIST_BINS - 1)
        self.hist += np.bincount(idx, minlength=HIST_BINS)
        self.low += int((push < PUSH_LOW).sum())
        self.high += int((push > PUSH_HIGH).sum())
        self.sum_p += push64.sum()
        self.sum_d += danger64.sum()
        self.sum_pp += (push64**2).sum()
        self.sum_dd += (danger64**2).sum()
        self.sum_pd += (push64 * danger64).sum()
        for row, mask in enumerate((riichi, ~riichi)):
            self.cond[row] += (mask.sum(), push64[mask].sum(), danger64[mask].sum())

    def _quantile(self, q: float) -> float:
        cum = np.cumsum(self.hist)
        bin_ = int(np.searchsorted(cum, q * self.push_n, side="left"))
        return (min(bin_, HIST_BINS - 1) + 0.5) / HIST_BINS

    def _push_summary(self) -> dict:
        n = self.push_n
        mean_p, mean_d = self.sum_p / n, self.sum_d / n
        var_p, var_d = self.sum_pp / n - mean_p**2, self.sum_dd / n - mean_d**2
        cov = self.sum_pd / n - mean_p * mean_d
        corr = float(cov / np.sqrt(var_p * var_d)) if var_p > 1e-12 and var_d > 1e-12 else 0.0
        yes, no = self.cond
        return {
            "n": n,
            "mean": float(mean_p),
            "quantiles": {str(q): self._quantile(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "histogram": self.hist.reshape(10, HIST_BINS // 10).sum(1).tolist(),
            "push_low_frac": self.low / n,  # 押し度が 0.05 未満の割合
            "push_high_frac": self.high / n,  # 押し度が 0.95 超の割合
            # 押し度と、切った牌（鳴きの判断では、鳴いた後に切る牌）の危険度（コンボ数を正規化した値の合計）。
            "corr_with_danger": corr,
            "mean_when_opponent_riichi": float(yes[1] / yes[0]) if yes[0] else None,
            "mean_when_no_opponent_riichi": float(no[1] / no[0]) if no[0] else None,
            "danger_mean_when_opponent_riichi": float(yes[2] / yes[0]) if yes[0] else None,
            "danger_mean_when_no_opponent_riichi": float(no[2] / no[0]) if no[0] else None,
        }

    def summary(self) -> dict:
        n = self.n
        deltas = np.array(list(self.by_seed.values()))
        k = self.kyokus
        out: dict = {
            "games": n,
            "delta_mean": float(deltas.mean()),
            "delta_stderr": float(deltas.std() / np.sqrt(n)) if n > 1 else 0.0,
            # 率は局ごとに数える（1局だけの対局では、対局ごと）。
            "win_rate": float(k[1] / k[0]),
            "tenpai_rate": float(k[3] / k[0]),
            "deal_in_rate": float(k[2] / k[0]),
            "riichi_rate": float(k[4] / k[0]),
            "calls_per_game": self.calls / n,
        }
        if self.multi:
            p = np.array(self.points)
            out["points_mean"] = float(p.mean())
            out["points_stderr"] = float(p.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            out.update(rank_stats(self.ranks))
        if self.push_n:
            out["push"] = self._push_summary()
        return out


def default_seed(cfg: AiConfig, mode: str) -> int:
    """対局の長さごとの、評価の山の始まり。東風戦・半荘戦は同じ山（1局だけの山とは離す）。"""
    return seed_ranges(cfg)["eval_single" if mode == "single" else "eval_multi"][0]


def play_evaluation(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int | None = None,
    seed_base: int | None = None,
    mode: str = "single",
    greedy: bool = True,
) -> tuple[Accumulator, float]:
    """決まった山で、長さ `mode`（single / east / half）の対局を `games` 局打つ。(集計, かかった秒数) を返す。

    学ぶ側の席は対局ごとに回る。`models` は `device` に置いてあるもの（推論の場所）。`greedy` が偽なら、
    確率どおりに選ぶ（乱数は評価の seed から決める）。
    """
    if games is None:
        games = cfg.eval_games if mode == "single" else cfg.eval_multi_games
    seed_base = seed_base if seed_base is not None else default_seed(cfg, mode)
    models.eval()
    acc = Accumulator(multi=mode != "single")
    runner = Runner(
        Actor(models, device, None if greedy else torch.Generator().manual_seed(cfg.eval_seed), greedy=greedy),
        min(cfg.n_envs, games),
        make_game_factory(cfg, normalizer, seed_base, total=games, weights=MODE_WEIGHTS[mode], keep_turns=False),
        on_game=lambda g: acc.add(g.result) if g.result is not None else None,
    )
    start = time.time()
    runner.pump()
    return acc, time.time() - start


def run_evaluation(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int | None = None,
    seed_base: int | None = None,
    mode: str = "single",
    greedy: bool = True,
) -> dict:
    """`play_evaluation` を打って、数字（と、かかった秒数）を返す。"""
    acc, seconds = play_evaluation(models, cfg, normalizer, device, games, seed_base, mode, greedy)
    out = acc.summary()
    out["seconds"] = seconds
    if mode != "single":
        out["payoff"] = payoff_name(cfg.rule)
    return out


def run_evaluations(models: AiModels, cfg: AiConfig, normalizer: Normalizer, device) -> dict:
    """学習中の評価：1局だけの対局と、東風戦・半荘戦を打つ。長さごとに分けた記録と、かかった秒数を返す。"""
    start = time.time()
    out: dict = {}
    plan = [("single", cfg.eval_games)] + [(m, cfg.eval_multi_games) for m in cfg.eval_multi_modes.split(",")]
    for mode, games in plan:
        if games <= 0:
            continue
        out[mode] = run_evaluation(models, cfg, normalizer, device, games, mode=mode)
        if mode == "single":
            sample = run_evaluation(models, cfg, normalizer, device, games, mode=mode, greedy=False)
            out["single_sample"] = {k: sample[k] for k in ("games", "delta_mean", "delta_stderr", "win_rate")}
    out["seconds"] = time.time() - start
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（checkpoint.pt がある）")
    parser.add_argument("--checkpoint", help="保存のファイル（省略すると、フォルダの checkpoint.pt）")
    parser.add_argument("--games", type=int, default=None, help="1局だけの対局の評価の数（省略すると設定の値）")
    parser.add_argument(
        "--multi-games", type=int, default=None, help="東風戦・半荘戦の評価の数（省略すると設定の値。0なら打たない）"
    )
    parser.add_argument("--seed", type=int, default=None, help="1局だけの対局の評価の山の seed の始まり")
    parser.add_argument("--device", default=None, help="推論の場所（auto / mps / cpu / cuda。省略すると設定のとおり）")
    args = parser.parse_args(argv)
    cfg, models, normalizer, device, payload = load_player(
        args.checkpoint or os.path.join(args.run, "checkpoint.pt"), args.device
    )
    if args.games is not None:
        cfg.eval_games = args.games
    if args.multi_games is not None:
        cfg.eval_multi_games = args.multi_games
    if args.seed is not None:
        cfg.eval_seed = args.seed
    result = run_evaluations(models, cfg, normalizer, device)
    result["updates"] = payload["state"]["updates"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
