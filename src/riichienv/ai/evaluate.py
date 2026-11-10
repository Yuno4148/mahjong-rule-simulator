"""評価：決まった山（seed）で、学ぶ側1人と全ツッパの機械3人が打つ。席を回し、最も高いものを選ぶ。

段階1（1局だけの対局）では、1局の素点の増減の平均、和了率、テンパイ率（局の終わりにテンパイして
いた割合）、放銃率、押し度の分布と、押し度と「切った牌の危険度」「リーチ者がいるか」との関係を出す。

    python -m riichienv.ai.evaluate --run 学習のフォルダ [--games 256] [--checkpoint ファイル]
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
from .features import Normalizer
from .game import GameResult
from .models import AiModels
from .runner import Actor, Runner, make_game_factory


def summarize(results: list[GameResult]) -> dict:
    """対局の結果から、評価の数字を作る。"""
    n = len(results)
    deltas = np.array([r.delta for r in results])
    kyokus = [k for r in results for k in (r.kyokus or [(r.win, r.deal_in, r.tenpai, r.riichi, r.calls)])]
    out: dict = {
        "games": n,
        "delta_mean": float(deltas.mean()),
        "delta_stderr": float(deltas.std() / np.sqrt(n)) if n > 1 else 0.0,
        # 率は局ごとに数える（1局だけの対局では、対局ごと）。
        "win_rate": float(np.mean([k[0] for k in kyokus])),
        "tenpai_rate": float(np.mean([k[2] for k in kyokus])),
        "deal_in_rate": float(np.mean([k[1] for k in kyokus])),
        "riichi_rate": float(np.mean([k[3] for k in kyokus])),
        "calls_per_game": float(np.mean([r.calls for r in results])),
    }
    samples = [s for r in results for s in r.samples]
    if samples:
        push = np.array([s[1] for s in samples])
        danger = np.array([s[2] for s in samples])
        riichi = np.array([s[3] for s in samples])
        out["push"] = {
            "n": len(push),
            "mean": float(push.mean()),
            "quantiles": {str(q): float(np.quantile(push, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "histogram": np.histogram(push, bins=10, range=(0.0, 1.0))[0].tolist(),
            # 押し度と、切った牌（鳴きの判断では、鳴いた後に切る牌）の危険度（コンボ数を正規化した値の合計）。
            "corr_with_danger": float(np.corrcoef(push, danger)[0, 1]) if push.std() > 0 and danger.std() > 0 else 0.0,
            "mean_when_opponent_riichi": float(push[riichi].mean()) if riichi.any() else None,
            "mean_when_no_opponent_riichi": float(push[~riichi].mean()) if (~riichi).any() else None,
            "danger_mean_when_opponent_riichi": float(danger[riichi].mean()) if riichi.any() else None,
            "danger_mean_when_no_opponent_riichi": float(danger[~riichi].mean()) if (~riichi).any() else None,
        }
    return out


def run_evaluation(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int | None = None,
    seed_base: int | None = None,
) -> dict:
    """決まった山で `games` 局を打ち、数字を返す。学ぶ側の席は対局ごとに回る。"""
    games = games if games is not None else cfg.eval_games
    seed_base = seed_base if seed_base is not None else cfg.eval_seed
    models.eval()
    runner = Runner(
        Actor(models, device, None, greedy=True),
        min(cfg.n_envs, games),
        make_game_factory(cfg, normalizer, seed_base, total=games),
    )
    start = time.time()
    done = runner.pump()
    results = [g.result for g in sorted(done, key=lambda g: g.seed) if g.result is not None]
    out = summarize(results)
    out["seconds"] = time.time() - start
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（checkpoint.pt がある）")
    parser.add_argument("--checkpoint", help="保存のファイル（省略すると、フォルダの checkpoint.pt）")
    parser.add_argument("--games", type=int, default=None, help="評価の対局の数（省略すると設定の値）")
    parser.add_argument("--seed", type=int, default=None, help="評価の山の seed の始まり")
    parser.add_argument("--device", default=None, help="auto / mps / cpu / cuda")
    args = parser.parse_args(argv)
    payload = load_checkpoint(args.checkpoint or os.path.join(args.run, "checkpoint.pt"))
    cfg = AiConfig.from_dict(payload["config"])
    device = resolve_device(args.device or cfg.device)
    models = AiModels(cfg).to(device)
    models.load_state_dict(payload["models"])
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    result = run_evaluation(models, cfg, Normalizer.from_dict(payload["normalizer"]), device, args.games, args.seed)
    result["updates"] = payload["state"]["updates"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
