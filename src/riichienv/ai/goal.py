"""目標の判定の評価（段階2）：東風戦と半荘戦のそれぞれで、学ぶ側の最終的なポイントの平均が 0 を上回るか。

決まった山（seed）の決まった回数（既定は1万回。`--games` か設定の `goal_games` で変える）を、学ぶ側1人と
全ツッパの機械3人で、席を回して打つ。学ぶ側は最も高いものを選ぶ（評価）。東風戦と半荘戦で同じ山を使う。
学ぶ側の最終的なポイント（素点＋順位点。本体の `points()`）の平均と、その95%の信頼区間（正規近似：
平均 ± 1.96 × 標準誤差）を出し、「信頼区間の下の端が 0 を上回るか」を判定する。東風戦・半荘戦の両方で
上回れば、目標の達成。和了率・テンパイ率・放銃率（局ごと）と、押し度の分布、押し度と危険度・他家のリーチ
との関係も記録する（段階1の評価と同じ）。相手に過去の自分は混ぜない。

    python -m riichienv.ai.goal --run 学習のフォルダ [--games 10000] [--checkpoint ファイル]

結果は標準出力に出し、RUN/goal.jsonl にも1行足す。
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .checkpoint import load_checkpoint, resolve_device
from .config import AiConfig
from .evaluate import summarize
from .features import Normalizer
from .models import AiModels
from .runner import Actor, Runner, make_game_factory

MODES = {"east": (0.0, 1.0, 0.0), "half": (0.0, 0.0, 1.0)}
Z95 = 1.96  # 95% の信頼区間の係数


def goal_stats(points: list[float]) -> dict:
    """最終的なポイントの平均・標準偏差・95%の信頼区間と、「下の端が0を上回るか」の判定。"""
    p = np.array(points, dtype=np.float64)
    n = len(p)
    mean = float(p.mean())
    std = float(p.std(ddof=1)) if n > 1 else 0.0
    half = Z95 * std / np.sqrt(n) if n > 1 else float("inf")
    low, high = mean - half, mean + half
    return {
        "points_mean": mean,
        "points_std": std,
        "ci95": [float(low), float(high)],
        "lower_above_zero": bool(low > 0),
    }


def run_goal_evaluation(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int | None = None,
    seed_base: int | None = None,
    modes: tuple[str, ...] = ("east", "half"),
    log=print,
) -> dict:
    """東風戦・半荘戦のそれぞれを `games` 局打ち、数字と判定を返す。"""
    games = games if games is not None else cfg.goal_games
    seed_base = seed_base if seed_base is not None else cfg.goal_seed
    models.eval()
    out: dict = {"games": games, "seed_base": seed_base}
    for mode in modes:
        factory = make_game_factory(cfg, normalizer, seed_base, total=games, weights=MODES[mode], keep_turns=False)
        runner = Runner(Actor(models, device, None, greedy=True), min(cfg.n_envs, games), factory)
        start = time.time()
        runner.pump()
        results = [g.result for g in sorted(runner.ended, key=lambda g: g.seed) if g.result is not None]
        entry = goal_stats([r.final_points for r in results])
        entry.update(summarize(results))
        entry["seconds"] = time.time() - start
        out[mode] = entry
        low, high = entry["ci95"]
        log(
            f"  {mode}：最終的なポイント {entry['points_mean']:.3f}（95% [{low:.3f}, {high:.3f}]）"
            f" 下の端が0を上回る：{entry['lower_above_zero']}"
        )
    out["achieved"] = all(out[m]["lower_above_zero"] for m in modes)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（checkpoint.pt がある）")
    parser.add_argument("--checkpoint", help="保存のファイル（省略すると、フォルダの checkpoint.pt）")
    parser.add_argument(
        "--games", type=int, default=None, help="1つの長さあたりの対局の数（省略すると設定の goal_games）"
    )
    parser.add_argument("--seed", type=int, default=None, help="山の seed の始まり（省略すると設定の goal_seed）")
    parser.add_argument("--modes", default="east,half", help="評価する長さ（east, half をコンマで区切る）")
    parser.add_argument("--device", default=None, help="auto / mps / cpu / cuda")
    args = parser.parse_args(argv)
    payload = load_checkpoint(args.checkpoint or os.path.join(args.run, "checkpoint.pt"))
    cfg = AiConfig.from_dict(payload["config"])
    device = resolve_device(args.device or cfg.device)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    models = AiModels(cfg).to(device)
    models.load_state_dict(payload["models"])
    modes = tuple(m for m in args.modes.split(",") if m)
    result = run_goal_evaluation(
        models, cfg, Normalizer.from_dict(payload["normalizer"]), device, args.games, args.seed, modes
    )
    result["updates"] = payload["state"]["updates"]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    with open(os.path.join(args.run, "goal.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
