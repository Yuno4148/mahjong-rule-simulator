"""ザンルールの対局の進め方（riichienv/zan_ai/play.py）の、時間の内訳を測る。

    python colab/measure_zan.py --run RUN --out OUT.json

測るものは2つ。

1. 対局の進め方の内訳。play.py の対局の進め方そのもの（`_gather`・`_infer`・`_advance`）を、区間ごとの時間を足しながら
   回す。決めた数の卓（`--tables`）を、それぞれ半荘の終わりまで打つ（途中で止めると、局の序盤だけを測ることになり、
   入力の計算が実際より軽く出る）。手は、学習の対局と同じく確率で選ぶ。3席とも同じ重みで打つ。判断の記録
   （学習のデータ）は残さず、学習の部分は測らない。
2. 1回の推論に載せる判断の数ごとの、推論の時間。1 の対局の判断から、局の進み具合に偏りなく抜き取った入力
   （`--sample` 個）を、決めた数（`--batches`）ずつまとめて推論する。

RUN（学習のフォルダ）は、設定（config.json）と重み（state.pt）を読むだけで、何も書かない。重みが無いか読めなければ、
学習前の重みで測り、そのことを結果に書く。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch

from riichienv.zan_ai import play
from riichienv.zan_ai.config import ZanConfig
from riichienv.zan_ai.model import KINDS, ZanNet, adapt_state, collate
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
    "forward_half": "推論（半精度。GPU のときだけ）",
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
    "hv_shanten": "手の値：向聴数",
    "hv_ukeire": "手の値：受け入れ",
    "hv_waits": "手の値：待ち",
    "hv_shape": "手の値：フリテン・好形",
    "hv_good_rate": "手の値：好形テンパイ率",
    "hv_wait_values": "手の値：待ちごとの打点（リーチなし・リーチ・オープンリーチ）",
    "hv_ura_tobi_ippatsu": "手の値：裏ドラの見込み・飛び・一発",
}
PROFILE_EVERY = 4  # 入力の計算の中身は、判断の4件に1件で測る
# 入力の計算の確かめで数えるもの（本体の `zan_ai::profile::COUNTS` と同じ）。
CHECK_COUNTS = {
    "good_rate_checked": "好形テンパイ率：速くした計算を、確かめ用の計算と比べた数",
    "good_rate_mismatch": "好形テンパイ率：食い違った数",
    "hand_values": "手の値：求めた数",
    "hand_values_reused": "手の値：同じ手の結果を使い回した数",
    "hand_values_reuse_mismatch": "手の値：使い回した値が、計算し直した値と食い違った数",
}
FIXED_TOKENS = 40  # 局1・各者3・牌の種類35・自分の手1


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


def clone_ms(env) -> float:
    """対局の写し（clone）1回の時間（ミリ秒）。"""
    a = now()
    for _ in range(200):
        env.clone()
    return (now() - a) / 200 * 1000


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
    sample: Sample,
    parts: dict | None = None,
    half: bool = False,
) -> dict:
    """対局の進め方の内訳。`n_tables` 卓を、半荘の終わりまで（長くても `seconds` 秒）打つ。
    `parts` を渡すと、入力の計算の中の部分ごとの時間を、判断の何件かに1件で測って足す（対局の時間には入れない）。"""
    tables = [play.new_table(rule, cfg.game_mode, 12345 + i, [0, 0, 0], False, False) for i in range(n_tables)]
    meter: dict = {}
    inferred = candidates = tokens = inferences = loops = 0
    clones = []
    start, cpu_start = now(), time.process_time()
    while not all(t.done for t in tables) and now() - start < seconds:
        jobs = play._gather(tables, workers, meter)
        for _, _, inp in jobs:
            sample.add(inp)
            candidates += inp["n_cands"]
            tokens += FIXED_TOKENS + max(1, inp["n_discards"]) + max(1, inp["n_melds"]) + inp["n_cands"]
        if parts is not None:
            pause, cpu_pause = now(), time.process_time()
            for t, pid, _ in jobs[::PROFILE_EVERY]:
                for k, v in t.env.zan_inputs_profile(t.obs[pid]).items():
                    parts[k] = parts.get(k, 0.0) + v
                parts["decisions"] = parts.get("decisions", 0) + 1
                # 速くした計算（好形テンパイ率、同じ手の値の使い回し）が、もとの計算と同じ値かを、同じ局面で比べる。
                # 時間は、上の1回目の分だけを使う。
                both = t.env.zan_inputs_profile(t.obs[pid], True)
                for key in CHECK_COUNTS:
                    parts[key] = parts.get(key, 0) + both[key]
            start += now() - pause
            cpu_start += time.process_time() - cpu_pause
        inferred += len(jobs)
        inferences += bool(jobs)
        chosen = play._infer(jobs, [net], dims, device, meter, half)
        play._advance(tables, chosen, workers, meter)
        loops += 1
        if loops % 50 == 0:  # 写しの時間は、局の進み具合のいろいろな所で測る（上の区間には入れない）
            live = [t for t in tables if not t.done]
            if live:
                pause, cpu_pause = now(), time.process_time()
                clones.append(clone_ms(live[loops // 50 % len(live)].env))
                start += now() - pause
                cpu_start += time.process_time() - cpu_pause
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
        "clone_ms": round(sum(clones) / len(clones), 4) if clones else None,
        "decisions_per_finished_hanchan": round(decisions / len(tables), 1) if len(done) == n_tables else None,
        "kyoku_per_finished_hanchan": round(sum(t.kyoku + 1 for t in done) / len(done), 2) if done else None,
    }


def infer_once(items: list[dict], net, dims, device, spent: dict, half: bool = False) -> int:
    """入力をまとめて推論し、手を選んで取り出す。区間ごとの時間を足し、計算したトークンの数（長さをそろえるために
    足した、値が0のトークンを含む）を返す。"""

    def tick(key: str, a: float) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        spent[key] = spent.get(key, 0.0) + now() - a

    a = now()
    batch = collate(items, dims, device)
    tick("collate", a)
    a = now()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
        logits, values = net(batch)
    tick("forward_half" if half else "forward", a)
    if not half:
        a = now()
        play.pick(logits, values, torch.zeros(len(items), dtype=torch.bool, device=device))
        tick("pick", a)
    return sum(batch[k].shape[1] for k in KINDS)


def tokens_of(inp: dict) -> int:
    """入力1件の、トークンの数（長さをそろえるために足す分を含めない）。"""
    return FIXED_TOKENS + max(1, inp["n_discards"]) + max(1, inp["n_melds"]) + inp["n_cands"]


def grouping_check(sample: Sample, net, dims, device, size: int = 512) -> dict:
    """同じ判断を、「抜き取った並びのまま `size` 件ずつ」と「トークンの数の順に、対局の処理と同じ組に分けて」の2通りで
    推論し、候補ごとの答え（対数確率）の差の最大値と、選ぶ候補（値の最も高い候補）が変わった判断の数を出す。"""
    items = sample.items
    idx = list(range(len(items)))

    def run(groups: list[list[int]]) -> dict:
        out = {}
        with torch.no_grad():
            for group in groups:
                logits, _ = net(collate([items[i] for i in group], dims, device))
                logp = torch.log_softmax(logits.float(), dim=-1).cpu()
                for row, i in enumerate(group):
                    out[i] = logp[row, : items[i]["n_cands"]]
        return out

    plain = run([idx[i : i + size] for i in range(0, len(idx), size)])
    grouped = run(play._groups(idx, [(None, None, x) for x in items]))
    return {
        "decisions": len(idx),
        "max_difference": max(float((plain[i] - grouped[i]).abs().max()) for i in idx) if idx else 0.0,
        "choice_changed": sum(int(plain[i].argmax() != grouped[i].argmax()) for i in idx),
    }


GROUPS = (1, 2, 4, 8, 16)  # 推論の組の数（1 は、分けない）


def measure_batches(sample: Sample, net, dims, device, sizes: list[int], seconds: float) -> list[dict]:
    """推論の時間。抜き取った入力を、1回に推論が要る判断の数（`sizes`）ずつ取り、それをトークンの数の順に何組かに分けて
    （`GROUPS`。対局の処理と同じ分け方）、組ごとに推論する。1組は 32 件以上にする。"""
    out = []
    for size in sizes:
        for groups in GROUPS:
            if groups > 1 and size // groups < 32:
                continue
            head = {"decisions_per_inference": size, "groups": groups}
            if size > len(sample.items):
                out.append(head | {"error": f"抜き取った入力が {len(sample.items)} 個しかない"})
                continue
            chunks = []
            for i in range(0, len(sample.items) - size + 1, size):
                items = sample.items[i : i + size]
                jobs = [(None, None, x) for x in items]
                chunks += [[items[j] for j in g] for g in play._groups(list(range(size)), jobs, groups, 1)]
            total = sum(len(c) for c in chunks)
            spent: dict = {}
            n = padded = 0
            try:
                infer_once(chunks[0], net, dims, device, {})  # 1回目は準備の時間が入るので、数えない
                start = now()
                while now() - start < seconds:
                    for chunk in chunks:
                        padded += len(chunk) * infer_once(chunk, net, dims, device, spent)
                        n += len(chunk)
                row = head | {
                    "decisions": n,
                    "tokens_per_decision": round(sum(tokens_of(x) for c in chunks for x in c) / total, 1),
                    "padded_tokens_per_decision": round(padded / n, 1),
                    "ms_per_decision": per_decision(spent, n),
                }
                if device.type == "cuda":
                    infer_once(chunks[0], net, dims, device, {}, half=True)
                    half: dict = {}
                    for _ in range(3):
                        for chunk in chunks:
                            infer_once(chunk, net, dims, device, half, half=True)
                    row["ms_per_decision"]["forward_half"] = round(half["forward_half"] / (3 * total) * 1000, 4)
            except RuntimeError as e:  # GPU のメモリが足りないときなど。ほかの数の結果は残す
                row = head | {"error": f"{type(e).__name__}: {e}"}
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
    p.add_argument(
        "--tables", default="32,256,1024", help="同時に進める卓の数（コンマ区切り。それぞれ半荘の終わりまで打つ）"
    )
    p.add_argument(
        "--half_tables", default="256,1024,4096", help="半精度の推論で測る、同時に進める卓の数（コンマ区切り）"
    )
    p.add_argument("--workers", type=int, default=0, help="並列の数（0 なら、使えるコアの全部）")
    p.add_argument("--seconds", type=float, default=900.0, help="卓の数1つあたりの、対局を進める秒数の上限")
    p.add_argument("--sample", type=int, default=2048, help="推論の時間を測るために抜き取る入力の数")
    p.add_argument("--batches", default="32,128,512,2048", help="1回の推論に載せる判断の数（コンマ区切り）")
    p.add_argument("--batch_seconds", type=float, default=3.0, help="判断の数1つあたりの、推論をくり返す秒数")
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
            "cpu_physical": physical_cores(),
            "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "torch_threads": torch.get_num_threads(),
            "torch": torch.__version__,
        },
        "weights": weights,
        "model": {"width": cfg.width, "layers": cfg.layers, "heads": cfg.heads, "ff": cfg.ff},
        "play": [],
    }
    print(json.dumps({k: result[k] for k in ("environment", "weights", "model")}, ensure_ascii=False), flush=True)

    sample = Sample(args.sample)
    parts: dict = {}
    numbers = lambda text: [int(x) for x in text.split(",") if x.strip()]  # noqa: E731
    runs = [(n, False) for n in numbers(args.tables)]
    if device.type == "cuda":  # 半精度の推論は、GPU のときだけ
        runs += [(n, True) for n in numbers(args.half_tables)]
    for i, (n, half) in enumerate(runs):
        # 入力の計算の中身は、最初の卓の数のときだけ測る
        row = measure_play(
            net, cfg, rule, dims, device, n, args.workers, args.seconds, sample, parts if i == 0 else None, half
        )
        result["play"].append(row)
        if i == 0 and parts.get("decisions"):
            n_parts = parts.pop("decisions")
            counts = {key: parts.pop(key, 0) for key in CHECK_COUNTS}
            total = parts.get("total") or 1.0
            result["inputs_profile"] = {
                "names": INPUT_PARTS,
                "decisions": n_parts,
                "check_names": CHECK_COUNTS,
                **counts,
                "ms_per_decision": per_decision(parts, n_parts),
                "share_of_total": {k: round(v / total, 4) for k, v in parts.items()},
            }
            print(json.dumps(result["inputs_profile"], ensure_ascii=False), flush=True)
        write(args.out, result)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    result["grouping_check"] = grouping_check(sample, net, dims, device)
    write(args.out, result)
    print(json.dumps({"grouping_check": result["grouping_check"]}, ensure_ascii=False), flush=True)

    sizes = numbers(args.batches)
    result["batches"] = measure_batches(sample, net, dims, device, sizes, args.batch_seconds)
    write(args.out, result)
    for row in result["batches"]:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out is not None:
        print(f"結果：{args.out}")


if __name__ == "__main__":
    main()
