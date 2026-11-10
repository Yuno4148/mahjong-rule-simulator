"""学習（段階1：本体の1局だけの対局）。

学ぶ側は1席、残りの3席は全ツッパの機械。席は対局ごとに回る。1つのプロセスで多くの対局を同時に進め、
終わった局のデータが一定の量たまるごとに PPO で更新して、そのデータを捨てる。

    python -m riichienv.ai.normalize --out RUN        # 先に、正規化の値を測る（1回だけ）
    python -m riichienv.ai.train --out RUN [--time-limit 600] [--resume] [--設定の名前 値 ...]

RUN（リポジトリの外のフォルダ）に、次のファイルができる。
- normalization.json：正規化の値　config.json：設定　checkpoint.pt：保存（再開に使う）
- log.jsonl：更新ごとの記録（損失・1秒あたりの判断数と局数など）　eval.jsonl：評価の記録
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from .checkpoint import TrainState, load_checkpoint, resolve_device, restore, save_checkpoint
from .config import AiConfig, add_config_arguments, config_from_args
from .evaluate import run_evaluation
from .features import Normalizer
from .models import AiModels
from .ppo import ppo_update
from .runner import Actor, Runner, make_game_factory


def _append(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _describe(record: dict, games: int) -> str:
    nan = float("nan")
    return (
        f"更新 {record['update']}: 局 {games} 判断 {record.get('decisions', 0)} "
        f"損失 {record.get('loss', nan):.4f} 価値 {record.get('value_loss', nan):.4f} "
        f"エントロピー {record.get('entropy', nan):.3f} 押し度 {record.get('push_mean', nan):.3f} "
        f"素点増減 {record['mean_delta']:.2f} "
        f"[{record['decisions_per_sec']:.0f} 判断/秒 {record['games_per_sec']:.1f} 局/秒]"
    )


def _describe_eval(r: dict) -> str:
    return (
        f"  評価：素点増減 {r['delta_mean']:.3f}±{r['delta_stderr']:.3f} 和了 {r['win_rate']:.3f} "
        f"テンパイ {r['tenpai_rate']:.3f} 放銃 {r['deal_in_rate']:.3f}"
    )


def _setup(cfg: AiConfig, out: str, resume: bool, normalization: str | None, log):
    """フォルダ・正規化の値・モデルなどを用意する。再開なら、保存した状態に戻す。"""
    os.makedirs(out, exist_ok=True)
    norm_path = os.path.join(out, "normalization.json")
    if normalization:
        shutil.copyfile(normalization, norm_path)
    if not os.path.exists(norm_path) and not resume:
        raise SystemExit("正規化の値がない。先に `python -m riichienv.ai.normalize --out RUN` を実行する")

    payload = load_checkpoint(os.path.join(out, "checkpoint.pt")) if resume else None
    normalizer = Normalizer.from_dict(payload["normalizer"]) if payload else Normalizer.load(norm_path)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    models = AiModels(cfg).to(device)
    optimizer = torch.optim.Adam(models.parameters(), lr=cfg.lr)
    generator = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    state = TrainState()
    if payload:
        state = restore(payload, models, optimizer, generator, rng)
        log(f"再開：更新 {state.updates} 回、対局 {state.games} 局から")
    else:
        with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
            f.write(cfg.to_json())
        normalizer.save(norm_path)
    models.eval()
    return normalizer, device, models, optimizer, generator, rng, state


def train(
    cfg: AiConfig,
    out: str,
    resume: bool = False,
    time_limit: float | None = None,
    max_updates: int | None = None,
    normalization: str | None = None,
    log=print,
) -> TrainState:
    """学習を回す。`time_limit`（秒）か `max_updates`（このプロセスでの更新の回数）で止まり、保存する。"""
    ckpt_path = os.path.join(out, "checkpoint.pt")
    normalizer, device, models, optimizer, generator, rng, state = _setup(cfg, out, resume, normalization, log)

    runner = Runner(
        Actor(models, device, generator, greedy=False),
        cfg.n_envs,
        make_game_factory(cfg, normalizer, cfg.seed * 10_000_000, None),
        start_index=state.games_started,
    )
    began = time.time()
    done_updates = 0
    log(f"計算する場所：{device}、対局を同時に {cfg.n_envs} 局")
    while True:
        if (time_limit is not None and time.time() - began >= time_limit) or (
            max_updates is not None and done_updates >= max_updates
        ):
            break
        t0 = time.time()
        before = dict(runner.stats)
        games = runner.pump(decisions_target=cfg.batch_decisions)
        t1 = time.time()
        metrics = ppo_update(models, optimizer, games, cfg, device, rng)
        t2 = time.time()
        state.updates += 1
        done_updates += 1
        state.games += len(games)
        state.decisions += sum(g.n_decisions() for g in games)
        state.games_started = runner.index
        state.elapsed += t2 - t0
        collect = t1 - t0
        n_dec = runner.stats["decisions"] - before["decisions"]
        n_games = runner.stats["games"] - before["games"]
        record = {
            "update": state.updates,
            "games_total": state.games,
            "decisions_total": state.decisions,
            "mean_delta": float(np.mean([g.result.delta for g in games])) if games else 0.0,
            "decisions_per_sec": n_dec / collect,
            "games_per_sec": n_games / collect,
            "collect_sec": collect,
            "update_sec": t2 - t1,
            **metrics,
        }
        _append(os.path.join(out, "log.jsonl"), record)
        log(_describe(record, len(games)))
        if cfg.eval_every and state.updates % cfg.eval_every == 0:
            result = run_evaluation(models, cfg, normalizer, device)
            result["update"] = state.updates
            _append(os.path.join(out, "eval.jsonl"), result)
            log(_describe_eval(result))
        if cfg.save_every and state.updates % cfg.save_every == 0:
            save_checkpoint(ckpt_path, models, optimizer, cfg, normalizer, state, generator, rng)
    save_checkpoint(ckpt_path, models, optimizer, cfg, normalizer, state, generator, rng)
    log(f"保存した：{ckpt_path}（更新 {state.updates} 回）")
    return state


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="結果を置くフォルダ（リポジトリの外）")
    parser.add_argument("--resume", action="store_true", help="保存した続きから再開する")
    parser.add_argument("--time-limit", type=float, default=None, help="この秒数で止めて保存する")
    parser.add_argument("--max-updates", type=int, default=None, help="このプロセスでの更新の回数の上限")
    parser.add_argument(
        "--normalization", default=None, help="正規化の値のファイル（省略すると RUN の normalization.json）"
    )
    parser.add_argument("--config", default=None, help="設定の JSON ファイル")
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    base = None
    if args.resume:
        base = AiConfig.from_dict(load_checkpoint(os.path.join(args.out, "checkpoint.pt"))["config"])
    elif args.config:
        base = AiConfig.load(args.config)
    cfg = config_from_args(args, base)
    train(cfg, args.out, args.resume, args.time_limit, args.max_updates, args.normalization)


if __name__ == "__main__":
    main()
