"""ザンルールの対局の進め方（riichienv/zan_ai/play.py）の、時間の内訳を測る。

    python colab/measure_zan.py --run RUN --out OUT.json

測るものは2つ。

1. いまの進め方の内訳。play.py の `_gather`・`_infer`・`_act` と同じ順で同じ処理をし、区間ごとの時間を足す。
   学習と同じ数の卓（`--tables`）を、半荘の終わりまで打つ。手は、学習の対局と同じく確率で選ぶ。3席とも同じ重みで打つ。
   判断の記録（学習のデータ）は残さず、学習の部分は測らない。
2. 1回の推論に載せる判断の数ごとの、推論の時間。1 の対局の判断から、局の進み具合に偏りなく抜き取った入力
   （`--sample` 個）を、決めた数（`--batches`）ずつまとめて推論する。同時に進める卓を増やしたときの推論の時間は、
   これで分かる（卓を増やして短い時間だけ打つと、局の序盤だけを測ることになり、入力の計算が実際より軽く出る）。

RUN（学習のフォルダ）は、設定（config.json）と重み（state.pt）を読むだけで、何も書かない。重みが無いか読めなければ、
学習前の重みで測り、そのことを結果に書く。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from riichienv.zan_ai import play
from riichienv.zan_ai.config import ZanConfig
from riichienv.zan_ai.model import KINDS, ZanNet, adapt_state, collate
from riichienv.zan_ai.train import input_dims, pick_device

now = time.perf_counter

# 時間を分けて足す区間。
SECTIONS = {
    "legal": "選べる手を読む",
    "inputs": "入力の計算（zan_inputs）",
    "collate": "入力をまとめて計算の場所へ送る",
    "forward": "推論",
    "pick": "推論の結果から手を選んで取り出す",
    "chips": "チップの合計を読む",
    "step": "卓を進める（step）",
    "after_step": "卓を進めた後の確かめ（局の区切り・終わり）",
    "other": "そのほか（Python の処理）",
    "forward_half": "推論（半精度。GPU のときだけ）",
}
FIXED_TOKENS = 40  # 局1・各者3・牌の種類35・自分の手1


def sync(device: torch.device) -> None:
    """GPU の計算が終わるのを待つ（待たないと、時間が後の区間に付く）。"""
    if device.type == "cuda":
        torch.cuda.synchronize()


class Sample:
    """対局の判断の入力を、どの判断も同じ確率で、決めた数だけ残す。"""

    def __init__(self, size: int):
        self.size = size
        self.items: list[dict] = []
        self.seen = 0
        self.rng = random.Random(0)

    def add(self, inp: dict) -> None:
        self.seen += 1
        if len(self.items) < self.size:
            self.items.append(inp)
            return
        j = self.rng.randrange(self.seen)
        if j < self.size:
            self.items[j] = inp


def gather(tables, clock, count, per_table, sample: Sample) -> list:
    jobs = []
    for i, t in enumerate(tables):
        if t.done:
            continue
        for pid in sorted(t.obs):
            a = now()
            legal = t.obs[pid].legal_actions()
            clock["legal"] += now() - a
            if not legal or play._auto_second(t, pid, legal) is not None:
                continue
            t.pending.pop(pid, None)
            a = now()
            inp = t.env.zan_inputs(t.obs[pid])
            clock["inputs"] += now() - a
            jobs.append((t, pid, inp))
            sample.add(inp)
            per_table[i] += 1
            count["decisions"] += 1
            count["one_candidate"] += inp["n_cands"] == 1
            count["candidates"] += inp["n_cands"]
            count["tokens"] += FIXED_TOKENS + max(1, inp["n_discards"]) + max(1, inp["n_melds"]) + inp["n_cands"]
    return jobs


def infer(items: list[dict], net, dims, device, clock) -> tuple[list, int]:
    """play.py の `_infer` と同じ処理。選んだ結果と、詰め物を含めたトークンの数（1判断あたり）を返す。"""
    a = now()
    batch = collate(items, dims, device)
    sync(device)
    clock["collate"] += now() - a
    a = now()
    with torch.no_grad():
        logits, values = net(batch)
        logp = torch.log_softmax(logits, dim=-1)
    sync(device)
    clock["forward"] += now() - a
    a = now()
    picked = []
    for row, inp in enumerate(items):
        lp = logp[row, : inp["n_cands"]]
        c = int(torch.multinomial(lp.exp(), 1).item())
        picked.append((c, float(lp[c].item()), values[row].tolist()))
    clock["pick"] += now() - a
    return picked, sum(batch[k].shape[1] for k in KINDS)


def act(t, chosen, clock) -> None:
    actions = {}
    for pid in sorted(t.obs):
        a = now()
        legal = t.obs[pid].legal_actions()
        clock["legal"] += now() - a
        if not legal:
            continue
        auto = play._auto_second(t, pid, legal)
        if auto is not None:
            actions[pid] = auto
            t.pending.pop(pid, None)
            continue
        inp, c = chosen[(id(t), pid)]
        _, first, second = inp["candidates"][c]
        actions[pid] = first
        if second is not None:
            t.pending[pid] = second
        a = now()
        play._bonus(t.env)  # 学習の対局は、判断ごとに、この席のチップの合計を読む
        clock["chips"] += now() - a
    if actions:
        a = now()
        t.obs = t.env.step(actions)
        clock["step"] += now() - a
    a = now()
    if t.env.done():
        play._bonus(t.env)
        t.done = True
    else:
        key = play._key(t.env)
        if key != t.kyoku_key:
            t.pending.clear()
            play._bonus(t.env)
            t.kyoku += 1
            t.kyoku_key = key
        if not t.obs:
            t.obs = t.env.get_observations()
    clock["after_step"] += now() - a


def clone_ms(env) -> float:
    """対局の写し（clone）1回の時間（ミリ秒）。"""
    a = now()
    for _ in range(200):
        env.clone()
    return (now() - a) / 200 * 1000


def per_decision(clock: dict, decisions: int) -> dict:
    return {k: round(v / max(1, decisions) * 1000, 4) for k, v in clock.items()}


def measure_play(net, cfg, rule, dims, device, n_tables: int, seconds: float, sample: Sample) -> dict:
    """いまの進め方の内訳。`n_tables` 卓を、半荘の終わりまで（長くても `seconds` 秒）打つ。"""
    tables = [play.new_table(rule, cfg.game_mode, 12345 + i, [0, 0, 0], False, False) for i in range(n_tables)]
    clock = dict.fromkeys(["legal", "inputs", "collate", "forward", "pick", "chips", "step", "after_step"], 0.0)
    count: dict = defaultdict(int)
    per_table = [0] * n_tables
    clones = []
    start = now()
    while not all(t.done for t in tables) and now() - start < seconds:
        jobs = gather(tables, clock, count, per_table, sample)
        chosen = {}
        if jobs:
            picked, padded = infer([j[2] for j in jobs], net, dims, device, clock)
            chosen = {(id(t), pid): (inp, c) for (t, pid, inp), (c, _, _) in zip(jobs, picked)}
            count["inferences"] += 1
            count["padded_tokens"] += len(jobs) * padded
        for t in tables:
            if not t.done:
                act(t, chosen, clock)
        count["loops"] += 1
        if count["loops"] % 50 == 0:  # 写しの時間は、局の進み具合のいろいろな所で測る（上の区間には入れない）
            live = [t for t in tables if not t.done]
            if live:
                pause = now()
                clones.append(clone_ms(live[count["loops"] // 50 % len(live)].env))
                start += now() - pause
    wall = now() - start
    d = max(1, count["decisions"])
    clock["other"] = wall - sum(clock.values())
    done = [i for i, t in enumerate(tables) if t.done]
    return {
        "tables": n_tables,
        "seconds": round(wall, 1),
        "stopped_by_limit": len(done) < n_tables,
        "finished_hanchan": len(done),
        "decisions": count["decisions"],
        "decisions_per_second": round(count["decisions"] / wall, 1),
        "decisions_per_inference": round(d / max(1, count["inferences"]), 1),
        "one_candidate_share": round(count["one_candidate"] / d, 4),
        "candidates_per_decision": round(count["candidates"] / d, 2),
        "tokens_per_decision": round(count["tokens"] / d, 1),
        "padded_tokens_per_decision": round(count["padded_tokens"] / d, 1),
        "ms_per_decision": per_decision(clock, d),
        "share": {k: round(v / wall, 4) for k, v in clock.items()},
        "clone_ms": round(sum(clones) / len(clones), 4) if clones else None,
        "decisions_per_finished_hanchan": round(sum(per_table[i] for i in done) / len(done), 1) if done else None,
        "kyoku_per_finished_hanchan": round(sum(tables[i].kyoku + 1 for i in done) / len(done), 2) if done else None,
    }


def forward_half(items: list[dict], net, dims, device) -> float:
    """半精度での推論の時間（秒）。入力を送る時間は含めない。"""
    batch = collate(items, dims, device)
    sync(device)
    a = now()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        logits, _ = net(batch)
        torch.log_softmax(logits.float(), dim=-1)
    sync(device)
    return now() - a


def measure_batches(sample: Sample, net, dims, device, sizes: list[int], seconds: float) -> list[dict]:
    """1回の推論に載せる判断の数ごとの、推論の時間。抜き取った入力を、その数ずつまとめて推論する。"""
    out = []
    for size in sizes:
        if size > len(sample.items):
            out.append({"decisions_per_inference": size, "error": f"抜き取った入力が {len(sample.items)} 個しかない"})
            continue
        chunks = [sample.items[i : i + size] for i in range(0, len(sample.items) - size + 1, size)]
        clock = dict.fromkeys(["collate", "forward", "pick"], 0.0)
        n = padded = 0
        try:
            infer(chunks[0], net, dims, device, dict(clock))  # 1回目は準備の時間が入るので、数えない
            start = now()
            while now() - start < seconds:
                for chunk in chunks:
                    _, p = infer(chunk, net, dims, device, clock)
                    n += len(chunk)
                    padded += len(chunk) * p
            row = {
                "decisions_per_inference": size,
                "decisions": n,
                "padded_tokens_per_decision": round(padded / n, 1),
                "ms_per_decision": per_decision(clock, n),
            }
            if device.type == "cuda":
                forward_half(chunks[0], net, dims, device)
                half = [forward_half(chunk, net, dims, device) for chunk in chunks]
                row["ms_per_decision"]["forward_half"] = round(sum(half) / (len(chunks) * size) * 1000, 4)
        except RuntimeError as e:  # GPU のメモリが足りないときなど。ほかの数の結果は残す
            row = {"decisions_per_inference": size, "error": f"{type(e).__name__}: {e}"}
            if device.type == "cuda":
                torch.cuda.empty_cache()
        out.append(row)
    return out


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
    p.add_argument("--tables", type=int, default=None, help="同時に進める卓の数（既定は、設定の n_envs）")
    p.add_argument("--seconds", type=float, default=900.0, help="対局を進める秒数の上限")
    p.add_argument("--sample", type=int, default=2048, help="推論の時間を測るために抜き取る入力の数")
    p.add_argument("--batches", default="32,128,512,2048", help="1回の推論に載せる判断の数（コンマ区切り）")
    p.add_argument("--batch_seconds", type=float, default=5.0, help="判断の数1つあたりの、推論をくり返す秒数")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    cfg, rule, dims, net, weights = load(args.run, device)
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    result = {
        "sections": SECTIONS,
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cpu_count": os.cpu_count(),
            "cpu_usable": usable,
            "torch_threads": torch.get_num_threads(),
            "torch": torch.__version__,
        },
        "weights": weights,
        "model": {"width": cfg.width, "layers": cfg.layers, "heads": cfg.heads, "ff": cfg.ff},
    }
    print(json.dumps({k: result[k] for k in ("environment", "weights", "model")}, ensure_ascii=False), flush=True)

    sample = Sample(args.sample)
    result["play"] = measure_play(net, cfg, rule, dims, device, args.tables or cfg.n_envs, args.seconds, sample)
    write(args.out, result)
    print(json.dumps(result["play"], ensure_ascii=False), flush=True)

    sizes = [int(x) for x in args.batches.split(",") if x.strip()]
    result["batches"] = measure_batches(sample, net, dims, device, sizes, args.batch_seconds)
    write(args.out, result)
    for row in result["batches"]:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out is not None:
        print(f"結果：{args.out}")


if __name__ == "__main__":
    main()
