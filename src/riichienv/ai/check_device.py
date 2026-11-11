"""計算する場所（CPU と GPU）の確かめ。1回のコマンドで3つを確かめて、要点を短く出す。

GPU は、その計算機にあるもの（CUDA があれば CUDA、なければ MPS。memory.gpu_kind）。Mac・Colab・Linux で同じに動く。

    python -m riichienv.ai.check_device --run RUN [--seconds 300] [--games 64] [--設定の名前 値 ...]

確かめること：
(1) 学習率 0 で、epochs 1・更新 2 回を回す。対局中に記録した確率と、更新のときに計算し直した確率が
    一致していれば、approx_kl はほぼ 0、clip_frac は 0 になる（更新の場所と推論の場所の食い違いも見える）。
(2) 同じ重みを、CPU と GPU で評価して比べる（決まった山。1局だけの対局）。
(3) 推論と更新の場所の組み合わせ（cpu/cpu、gpu/gpu、cpu で推論・gpu で更新。gpu は cuda か mps）で、決まった時間ずつ
    回して、1秒あたりの判断数とメモリの使用量を比べる。時間は `--seconds`（各組み合わせ。既定 300 秒）。

重みは RUN/checkpoint.pt（なければ、学んでいない重み）、設定は RUN/config.json を使う。作業用のフォルダは
一時的に作って消す（RUN は書き換えない。結果は RUN/check_device.json に残す）。GPU がない計算機では、
CPU だけで動き、GPU の部分は飛ばす。結果にどの GPU を使ったか（`gpu`）を書く。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict

import numpy as np
import torch

from . import memory
from .checkpoint import load_checkpoint
from .config import AiConfig, add_config_arguments, config_from_args, without_workplace
from .evaluate import play_evaluation
from .features import Normalizer
from .models import AiModels
from .report import read_jsonl
from .train import _weights, train

KL_OK = 1e-3  # (1) approx_kl がこれ未満なら一致とみなす
CLIP_OK = 1e-3  # (1) clip_frac がこれ以下なら 0 とみなす


def combos(gpu: str | None) -> tuple[tuple[str, str], ...]:
    """(推論の場所, 更新の場所) の組み合わせ。GPU がなければ GPU の名前の代わりに "gpu" を入れる（飛ばす表示用）。"""
    g = gpu or "gpu"
    return (("cpu", "cpu"), (g, g), ("cpu", g))


def _prepare(run: str, tmp: str, cfg: AiConfig, with_checkpoint: bool) -> None:
    """作業用のフォルダに、正規化の値（と、必要なら予測のモデルと保存）を置く。"""
    shutil.copyfile(os.path.join(run, "normalization.json"), os.path.join(tmp, "normalization.json"))
    outcome = os.path.join(run, "outcome.pt")
    if _weights(cfg) is not None and os.path.exists(outcome):
        shutil.copyfile(outcome, os.path.join(tmp, "outcome.pt"))
    ckpt = os.path.join(run, "checkpoint.pt")
    if with_checkpoint and os.path.exists(ckpt):
        shutil.copyfile(ckpt, os.path.join(tmp, "checkpoint.pt"))


def _quiet(*_) -> None:
    pass


def check_zero_lr(run: str, cfg: AiConfig, log=print) -> dict:
    """(1) 学習率 0 で、更新 2 回。"""
    c = AiConfig.from_dict(asdict(cfg))
    c.lr, c.epochs, c.target_kl = 0.0, 1, 0.0
    c.eval_every = c.save_every = c.snapshot_every = 0
    c.max_memory_gb = 0.0
    c.batch_decisions = min(c.batch_decisions, 4096)
    with tempfile.TemporaryDirectory(prefix="check_device_") as tmp:
        resumed = os.path.exists(os.path.join(run, "checkpoint.pt"))
        _prepare(run, tmp, c, with_checkpoint=True)
        train(c, tmp, resume=resumed, max_updates=2, log=_quiet)
        rows = [r for r in read_jsonl(os.path.join(tmp, "log.jsonl")) if "event" not in r]
    kl = float(np.mean([r["approx_kl"] for r in rows]))
    clip = float(np.mean([r["clip_frac"] for r in rows]))
    ok = kl < KL_OK and clip <= CLIP_OK
    log(f"(1) 学習率0：approx_kl {kl:.2e}、clip_frac {clip:.4f} → {'一致している' if ok else '食い違いがある'}")
    return {"approx_kl": kl, "clip_frac": clip, "ok": ok}


def _load_models(run: str, cfg: AiConfig) -> tuple[AiModels, Normalizer]:
    ckpt = os.path.join(run, "checkpoint.pt")
    if os.path.exists(ckpt):
        models = AiModels(cfg)
        payload = load_checkpoint(ckpt)
        models.load_state_dict(payload["models"])
        return models.eval(), Normalizer.from_dict(payload["normalizer"])
    torch.manual_seed(cfg.seed)
    return AiModels(cfg).eval(), Normalizer.load(os.path.join(run, "normalization.json"))


def check_evaluation(run: str, cfg: AiConfig, games: int, log=print) -> dict:
    """(2) 同じ重みを、CPU と GPU で評価して比べる。"""
    gpu = memory.gpu_kind()
    if gpu is None:
        log("(2) CPU と GPU の評価の比較：GPU がないので飛ばした")
        return {"skipped": True}
    models, normalizer = _load_models(run, cfg)
    accs = {}
    for name in ("cpu", gpu):
        acc, seconds = play_evaluation(models.to(name), cfg, normalizer, torch.device(name), games, mode="single")
        accs[name] = (acc, seconds)
    cpu, dev = accs["cpu"][0], accs[gpu][0]
    seeds = sorted(cpu.by_seed)
    diff = np.array([cpu.by_seed[s] - dev.by_seed[s] for s in seeds])
    same = float((diff == 0).mean())
    a, b = cpu.summary(), dev.summary()
    stderr = max(a["delta_stderr"], b["delta_stderr"], 1e-9)
    ok = abs(a["delta_mean"] - b["delta_mean"]) <= 3 * stderr
    log(
        f"(2) 評価 {games} 局：素点増減 cpu {a['delta_mean']:.3f} / {gpu} {b['delta_mean']:.3f}"
        f"（±{stderr:.3f}）、和了 {a['win_rate']:.3f} / {b['win_rate']:.3f}、"
        f"結果が同じ対局 {same * 100:.0f}% → {'統計としてほぼ同じ' if ok else '差が大きい'}"
        f"（秒 cpu {accs['cpu'][1]:.0f} / {gpu} {accs[gpu][1]:.0f}）"
    )
    return {
        "games": games,
        "gpu": gpu,
        "cpu": a,
        "gpu_summary": b,
        "same_result_frac": same,
        "ok": ok,
        "seconds": {"cpu": accs["cpu"][1], gpu: accs[gpu][1]},
    }


def check_speed(run: str, cfg: AiConfig, seconds: float, log=print) -> list[dict]:
    """(3) 推論と更新の場所の組み合わせごとに、決まった時間回す。"""
    out: list[dict] = []
    gpu = memory.gpu_kind()
    for infer, update in combos(gpu):
        label = f"{infer}/{update}"
        if gpu is None and "gpu" in (infer, update):
            log(f"(3) {label}：GPU がないので飛ばした")
            out.append({"combo": label, "skipped": True})
            continue
        c = AiConfig.from_dict(asdict(cfg))
        c.device, c.rollout_device = update, infer
        c.eval_every = c.save_every = c.snapshot_every = 0
        c.max_memory_gb = 0.0
        with tempfile.TemporaryDirectory(prefix="check_device_") as tmp:
            _prepare(run, tmp, c, with_checkpoint=False)
            t0 = time.time()
            train(c, tmp, time_limit=seconds, log=_quiet)
            wall = time.time() - t0
            rows = [r for r in read_jsonl(os.path.join(tmp, "log.jsonl")) if "event" not in r]
        collect = sum(r["collect_sec"] for r in rows)
        entry = {
            "combo": label,
            "updates": len(rows),
            "seconds": wall,
            "decisions_per_sec": sum(r["decisions_per_sec"] * r["collect_sec"] for r in rows) / max(collect, 1e-9),
            "update_sec": float(np.mean([r["update_sec"] for r in rows])) if rows else 0.0,
            "rss_gb_max": max((r["rss_gb"] for r in rows), default=0.0),
            "rss_gb_last": rows[-1]["rss_gb"] if rows else 0.0,
            "gpu": gpu if gpu in (infer, update) else None,
            "gpu_reserved_gb_max": max((memory.gpu_reserved_of(r) for r in rows), default=0.0),
        }
        out.append(entry)
        log(
            f"(3) {label}：{entry['decisions_per_sec']:.0f} 判断/秒、更新1回 {entry['update_sec']:.1f} 秒"
            f"（{entry['updates']} 回、{wall:.0f} 秒）、メモリ プロセス {entry['rss_gb_max']:.2f} GB"
            f"（最後 {entry['rss_gb_last']:.2f}）+ GPU {entry['gpu_reserved_gb_max']:.2f} GB"
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（normalization.json がある）")
    parser.add_argument("--seconds", type=float, default=300.0, help="(3) の、組み合わせごとの秒数（既定 300）")
    parser.add_argument("--games", type=int, default=64, help="(2) の評価の対局の数（既定 64）")
    parser.add_argument("--skip", default="", help="飛ばす確かめ（1,2,3 をコンマで区切る）")
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    config_path = os.path.join(args.run, "config.json")
    # 作業場所の設定（device など）は、RUN の保存の値を使わない
    base = without_workplace(AiConfig.load(config_path)) if os.path.exists(config_path) else None
    cfg = config_from_args(args, base)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    skip = {s.strip() for s in args.skip.split(",")}
    gpu = memory.gpu_kind()
    print(f"GPU：{gpu + ' が使える' if gpu else '使えない（GPU の部分は飛ばす）'}")
    result: dict = {"gpu": gpu, "gpu_available": gpu is not None}
    if "1" not in skip:
        result["zero_lr"] = check_zero_lr(args.run, cfg)
    if "2" not in skip:
        result["evaluation"] = check_evaluation(args.run, cfg, args.games)
    if "3" not in skip:
        result["speed"] = check_speed(args.run, cfg, args.seconds)
    with open(os.path.join(args.run, "check_device.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n要点：")
    if "zero_lr" in result:
        z = result["zero_lr"]
        verdict = "OK" if z["ok"] else "要確認"
        print(f"  (1) 学習率0：{verdict}（approx_kl {z['approx_kl']:.1e}、clip_frac {z['clip_frac']:.3f}）")
    if "evaluation" in result:
        e = result["evaluation"]
        verdict = "飛ばした" if e.get("skipped") else "OK" if e["ok"] else "要確認"
        print(f"  (2) cpu と {e.get('gpu', 'gpu')} の評価：{verdict}")
    for s in result.get("speed", []):
        if s.get("skipped"):
            print(f"  (3) {s['combo']}：飛ばした")
        else:
            print(
                f"  (3) {s['combo']}：{s['decisions_per_sec']:.0f} 判断/秒、更新 {s['update_sec']:.1f} 秒、"
                f"メモリ {s['rss_gb_max']:.2f}+{s['gpu_reserved_gb_max']:.2f} GB"
            )
    print(f"詳しい値：{os.path.join(args.run, 'check_device.json')}")


if __name__ == "__main__":
    main()
