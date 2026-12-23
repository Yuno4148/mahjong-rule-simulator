"""ザンルールの対局の進め方（riichienv/zan_ai/play.py）の、時間の内訳を測る。

    python colab/measure_zan.py --run RUN --out OUT.json

測るものは2つ。

1. 対局の進め方の内訳。play.py の対局の進め方そのもの（`_gather`・`_infer`・`_advance`）を、区間ごとの時間を足しながら
   回す。決めた数の卓（`--tables`、既定 1024）を、それぞれ半荘の終わりまで打つ（途中で止めると、局の序盤だけを測る
   ことになり、入力の計算が実際より軽く出る）。GPU があるときは半精度（16ビット）で推論する。手は、学習の対局と
   同じく確率で選ぶ。3席とも同じ重みで打つ。判断の記録（学習のデータ）は残さず、学習の部分は測らない。
2. 入力の計算の中の部分ごとの時間。対局の計測とは別に、少ない数の卓（`--profile_tables`、既定 16）で、Rust 側の
   入力計算（`zan_inputs_profile`）の内訳を測る。

RUN（学習のフォルダ）は、設定（config.json）と重み（state.pt）を読むだけで、何も書かない。重みが無いか読めなければ、
学習前の重みで測り、そのことを結果に書く。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from riichienv.zan_ai import play
from riichienv.zan_ai.config import ZanConfig
from riichienv.zan_ai.model import ZanNet, adapt_state
from riichienv.zan_ai.train import input_dims, pick_device

now = time.perf_counter

# 時間を分けて足す区間（play.py が足す）。
SECTIONS = {
    "inputs": "入力の計算（zan_inputs_batch。本体の側で並列）",
    "collate": "入力をまとめて計算の場所へ送る",
    "forward": "推論",
    "pick": "推論の結果から手を選んで取り出す",
    "step": "卓を進める（zan_step_batch。本体の側で並列）",
    "other": "そのほか（Python の処理）",
}
TIMED = ("inputs", "collate", "forward", "pick", "step")
# 入力の計算の中の部分（本体が、部分ごとの時間を足す。riichienv-core/src/zan_ai/profile.rs）。
INPUT_PARTS = {
    "total": "入力の計算の全体（1件。1つのスレッドで）",
    "danger_now": "いまの局面の危険度",
    "round_players": "局・各者のトークン",
    "discards_melds": "捨て牌・副露のトークン",
    "kinds": "牌の種類のトークン",
    "hand": "自分の手のトークン（手の値を含む）",
    "candidates": "候補を作る",
    "cand_tokens": "候補のトークン（手の値を含む）",
    "hv_total": "手の値（自分の手と、候補ごと）の合計。以下は、その内訳",
    "hv_shanten": "手の値：向聴数と4色の表引き番号",
    "hv_ukeire": "手の値：受け入れ（テンパイのときは待ちも一緒に出す）",
    "hv_waits": "手の値：待ち（受け入れと一緒に出すため 0）",
    "hv_shape": "手の値：フリテン・好形",
    "hv_good_rate": "手の値：好形テンパイ率",
    "hv_wait_values": "手の値：待ちごとの打点（リーチなし・リーチ・オープンリーチ）",
    "hv_ura_tobi_ippatsu": "手の値：裏ドラの見込み・飛び・一発",
}
PROFILE_EVERY = 4  # 入力の計算の中身は、判断の4件に1件で測る
FIXED_TOKENS = 40  # 局1・各者3・牌の種類35・自分の手1


def physical_cores() -> int | None:
    """実際にあるコアの数（1つのコアを2本に見せている分は、1つと数える）。読めなければ None。"""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    cores = set()
    for block in text.split("\n\n"):
        fields = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in block.splitlines() if ":" in line)}
        if "core id" in fields:
            cores.add((fields.get("physical id", "0"), fields["core id"]))
    return len(cores) or None


def memory_gb() -> float | None:
    if not hasattr(os, "sysconf"):
        return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (OSError, ValueError):
        return None


def per_decision(seconds: dict, decisions: int) -> dict:
    return {k: round(v / max(1, decisions) * 1000, 4) for k, v in seconds.items()}


def measure_play(
    net,
    cfg,
    rule,
    dims,
    device,
    n_tables: int,
    workers: int,
    seconds: float,
    half: bool,
) -> dict:
    """対局の進め方の内訳。`n_tables` 卓を、半荘の終わりまで（長くても `seconds` 秒）打つ。"""
    tables = [play.new_table(rule, cfg.game_mode, 12345 + i, [0, 0, 0], False, False) for i in range(n_tables)]
    meter: dict = {}
    inferred = candidates = tokens = inferences = 0
    start, cpu_start = now(), time.process_time()
    while not all(t.done for t in tables) and now() - start < seconds:
        jobs = play._gather(tables, workers, meter)
        for _, _, inp in jobs:
            candidates += inp["n_cands"]
            tokens += FIXED_TOKENS + max(1, inp["n_discards"]) + max(1, inp["n_melds"]) + inp["n_cands"]
        inferred += len(jobs)
        inferences += bool(jobs)
        chosen = play._infer(jobs, [net], dims, device, meter, half)
        play._advance(tables, chosen, workers, meter)
    wall, cpu = now() - start, time.process_time() - cpu_start
    forced = meter.get("forced", 0)
    decisions = inferred + forced
    spent = {k: meter.get(k, 0.0) for k in TIMED}
    spent["other"] = wall - sum(spent.values())
    done = [t for t in tables if t.done]
    return {
        "tables": n_tables,
        "half": half and device.type == "cuda",
        "workers": workers,
        "seconds": round(wall, 1),
        "stopped_by_limit": len(done) < n_tables,
        "finished_hanchan": len(done),
        "decisions": decisions,
        "decisions_per_second": round(decisions / wall, 1),
        "cpu_cores_used": round(cpu / wall, 2),
        "forced_share": round(forced / max(1, decisions), 4),
        "decisions_per_inference": round(inferred / max(1, inferences), 1),
        "candidates_per_inferred_decision": round(candidates / max(1, inferred), 2),
        "tokens_per_inferred_decision": round(tokens / max(1, inferred), 1),
        "ms_per_decision": per_decision(spent, decisions),
        "share": {k: round(v / wall, 4) for k, v in spent.items()},
        "decisions_per_finished_hanchan": round(decisions / len(tables), 1) if len(done) == n_tables else None,
        "kyoku_per_finished_hanchan": round(sum(t.kyoku + 1 for t in done) / len(done), 2) if done else None,
    }


def measure_inputs_profile(
    net,
    cfg,
    rule,
    dims,
    device,
    n_tables: int,
    workers: int,
    half: bool,
) -> dict | None:
    """入力の計算の中の部分ごとの時間を、対局の計測とは別に測る。"""
    if n_tables <= 0:
        return None
    tables = [play.new_table(rule, cfg.game_mode, 98765 + i, [0, 0, 0], False, False) for i in range(n_tables)]
    parts: dict[str, float] = {}
    n_parts = 0
    while not all(t.done for t in tables):
        jobs = play._gather(tables, workers)
        for t, pid, _ in jobs[::PROFILE_EVERY]:
            got = t.env.zan_inputs_profile(t.obs[pid])
            for k in INPUT_PARTS:
                parts[k] = parts.get(k, 0.0) + got[k]
            n_parts += 1
        chosen = play._infer(jobs, [net], dims, device, None, half)
        play._advance(tables, chosen, workers)
    if not n_parts:
        return None
    total = parts.get("total") or 1.0
    return {
        "names": INPUT_PARTS,
        "tables": n_tables,
        "decisions": n_parts,
        "ms_per_decision": per_decision(parts, n_parts),
        "share_of_total": {k: round(v / total, 4) for k, v in parts.items()},
    }


def load(run: Path | None, device: torch.device):
    """設定と重みを読む（読むだけ）。重みが無いか読めなければ、学習前の重みにする。"""
    has_cfg = run is not None and (run / "config.json").exists()
    cfg = ZanConfig.from_json((run / "config.json").read_text()) if has_cfg else ZanConfig()
    rule = play.make_rule(cfg.rule)
    dims = input_dims(rule)

    def fresh() -> ZanNet:
        torch.manual_seed(0)
        return ZanNet(dims, cfg.width, cfg.layers, cfg.heads, cfg.ff).to(device)

    net = fresh()
    weights = "学習前の重み（重みのファイルがない）"
    state = run / "state.pt" if run is not None else None
    if state is not None and state.exists():
        try:
            data = torch.load(state, map_location=device, weights_only=False)
            adapted, _ = adapt_state(data["net"], net)
            net.load_state_dict(adapted)
            weights = f"{state}（更新 {data['update']}）"
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            net = fresh()
            weights = f"学習前の重み（重みが読めなかった：{type(e).__name__}: {e}）"
    net.eval()
    return cfg, rule, dims, net, weights


def write(path: Path | None, result: dict) -> None:
    if path is None:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=None, help="学習のフォルダ（設定と重みを読むだけ）")
    p.add_argument("--out", type=Path, default=None, help="結果を書くファイル（JSON）")
    p.add_argument("--tables", type=int, default=1024, help="同時に進める卓の数（半荘の終わりまで打つ）")
    p.add_argument("--profile_tables", type=int, default=16, help="入力計算の内訳を測る卓の数（0 なら測らない）")
    p.add_argument("--workers", type=int, default=0, help="並列の数（0 なら、使えるコアの全部）")
    p.add_argument("--seconds", type=float, default=900.0, help="対局を進める秒数の上限")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    half = device.type == "cuda"
    cfg, rule, dims, net, weights = load(args.run, device)
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    result = {
        "sections": SECTIONS,
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cpu_count": os.cpu_count(),
            "cpu_usable": usable,
            "cpu_physical": physical_cores(),
            "memory_gb": memory_gb(),
            "torch_threads": torch.get_num_threads(),
            "torch": torch.__version__,
        },
        "weights": weights,
        "model": {"width": cfg.width, "layers": cfg.layers, "heads": cfg.heads, "ff": cfg.ff},
    }
    print(json.dumps({k: result[k] for k in ("environment", "weights", "model")}, ensure_ascii=False), flush=True)

    result["play"] = measure_play(net, cfg, rule, dims, device, args.tables, args.workers, args.seconds, half)
    write(args.out, result)
    print(json.dumps(result["play"], ensure_ascii=False), flush=True)

    profile = measure_inputs_profile(net, cfg, rule, dims, device, args.profile_tables, args.workers, half)
    if profile is not None:
        result["inputs_profile"] = profile
        write(args.out, result)
        print(json.dumps(profile, ensure_ascii=False), flush=True)

    if args.out is not None:
        print(f"結果：{args.out}")


if __name__ == "__main__":
    main()
