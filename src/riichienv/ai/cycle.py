"""本番のモデルの学習の循環：最初の対局と読みのモデル → 押し引き・行動の学習 → 読みのモデルの作り直し → …。

学習に入るものは、すべて、このモデル自身が打った対局の結果である（利用者の決定「外部から入れるな」。2026-11-14）。
ほかの打ち手（第1段階のモデル、全ツッパの機械）の牌譜は使わない。全ツッパの機械は、評価の相手にだけ使う。

1. 最初（RUN/brain.pt がないとき）：
   1. まだ何も学んでいない本番のモデル（重みは乱数のまま）が、4席とも同じモデルの卓で、東風戦と半荘戦の牌譜を
      作る（`--boot-east`・`--boot-half` 局。局の分析モデルも、まだ学んでいないものを使う）。
   2. 局の分析モデルを学ばせる（analysis.py）。
   3. 読みのモデル（相手の読み → 手の進行の読み）を学ばせる（reads.py）。押し引き・行動・価値の網は、牌譜を
      打ったときの重みのまま brain.pt に入る。
2. 押し引き・行動・価値の網を学ばせる（learn.py の更新を `--updates` 回）。`cycle_rebuild_every` 回ごとに：
   1. 最新の打ち手で、牌譜を `cycle_record_games` 局作る（確率どおりに選ぶ。4席とも最新の打ち手）。
   2. 局の分析モデル、相手の読みのモデル、手の進行の読みのモデルを、前の重みから続けて作り直す（局の分析モデルは
      新しい記録 `analysis_recent_games` 局、ほかの2つは `reads_recent_games` 局から。前に牌譜から取り出した
      対局の分は残してあり、新しく増えた対局だけをたどる）。
   3. 価値の網だけを、価値の当たり具合が戻るまで学ばせる（上限 `cycle_value_warmup_max` 回）。
3. 学習を始める前（更新0回）と、`learn_eval_every` 回ごとに、評価（学ぶ側1人と全ツッパの機械3人。
   いちばん確率の高いものを選ぶ評価と、確率どおりに選ぶ評価）を RUN/cycle_log.jsonl に書く。

表示：記録の1行（JSON）のほかに、更新ごと・評価ごとに短い1行を出す。評価のたびに、それまでの評価を並べた比べる表を
RUN/report.txt に書く。

    python -m riichienv.ai.cycle --run RUN --updates N [--boot-east E --boot-half H] [設定 --名前 値]

止めたあとは、同じコマンドで続きから回る（learn.pt から）。

`--sync` を付けると、学習のフォルダを置き場（R2 など。sync.py）とそろえる：始める前に取ってきて、更新のたびと
終わったときに上げる。別の端末（Mac と Colab）で、同じ学習を引き継げる。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

from . import analysis as an
from . import learn as ln
from . import memory
from . import play as pl
from . import reads as rd
from . import sync as sy
from .agent import Brain
from .checkpoint import resolve_device
from .config import REC_HALF_OFFSET, AiConfig, add_config_arguments, config_from_args
from .lock import EXIT_LOCKED, LockedError, RunLock, add_lock_argument
from .record import RecordWriter, read_records
from .seating import LATEST

CYCLE_SEED_OFFSET = 200_000_000  # 循環の牌譜の卓の番号の始まり（記録済みの卓を数えるための番号。山は対局ごとの乱数）


def _commit() -> str:
    """このコードの git のコミット（分からなければ空）。"""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(
            ["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def log_line(run: str, row: dict) -> None:
    row = {**row, **memory.usage()}  # macOS は物理フットプリント（footprint_gb）も入る
    print(json.dumps(row, ensure_ascii=False), flush=True)
    print(short_line(row), flush=True)
    with open(os.path.join(run, "cycle_log.jsonl"), "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _num(value, spec: str) -> str:
    """記録にある値は書式どおりに、ない値（前の作りの記録の行など）は「-」にする。"""
    return "-" if value is None else format(value, spec)


def short_line(row: dict) -> str:
    """記録の1行を、人が読む短い1行にする。"""
    stage = row.get("stage")
    if stage == "learn":
        return (
            f"[更新 {row['update']}] 成績 {row.get('learner_payoff', 0):+.1f} "
            f"対前世代 {_num(row.get('vs_gen'), '+.1f')} "
            f"アガリ {row.get('win', 0):.3f} 放銃 {row.get('deal_in', 0):.3f} "
            f"副露 {_num(row.get('call_rate'), '.3f')} "
            f"許容の段 {_num(row.get('tol_mean'), '.1f')} 下限の段 {_num(row.get('floor_mean'), '.1f')} "
            f"エントロピー(決定/行動) {row.get('ent_decide', 0):.2f}/{row.get('ent_action', 0):.2f} "
            f"方策の動いた量 {row.get('kl_end', 0):.4f} 方策の歩 {row.get('policy_steps', 0):.0f} "
            f"許容0の相手に安全でない牌 {row.get('tol0_unsafe', 0):.2f} "
            f"{row.get('seconds', 0):.0f}秒"
        )
    if stage == "eval":
        parts = []
        for mode in ("4p-east", "4p-half", "4p-east/sample", "4p-half/sample"):
            if mode in row:
                e = row[mode]
                parts.append(f"{mode} {e['payoff']:+.1f}±{e['ci95']:.1f}")
        return f"[評価 {row['update']}] " + " / ".join(parts)
    return f"[{stage}] {row.get('seconds', '')}"


REPORT_MODES = ("4p-east", "4p-half", "4p-east/sample", "4p-half/sample")


def write_report(run: str) -> None:
    """それまでの評価を並べた比べる表（RUN/report.txt）。成績の式の平均・95% の幅・順位の分布・アガリ・放銃・
    副露率（1回でも鳴いた局の割合。この項目を足す前の評価は「-」）・放銃の許容の段の平均・高打点の下限の段の平均・許容0を選んだ相手に安全でない牌を切った割合。"""
    rows = []
    with open(os.path.join(run, "cycle_log.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("stage") == "eval":
                rows.append(r)
    lines = []
    for mode in REPORT_MODES:
        lines.append(f"== {mode} ==")
        lines.append(
            "更新   成績    ±95%   1着   2着   3着   4着   アガリ 放銃   副露   許容の段 下限の段 "
            "許容0の相手に安全でない牌"
        )
        for r in rows:
            e = r.get(mode)
            if e is None:
                continue
            rk = e["ranks"]
            lines.append(
                f"{r['update']:>5} {e['payoff']:+7.2f} {e['ci95']:6.2f} "
                f"{rk[0]:.3f} {rk[1]:.3f} {rk[2]:.3f} {rk[3]:.3f} {e['win']:.3f}  {e['deal_in']:.3f}  "
                f"{_num(e.get('call_rate'), '.3f'):>5}  "
                f"{_num(e.get('tol_mean'), '6.2f'):>6}   {_num(e.get('floor_mean'), '6.2f'):>6}   "
                f"{e.get('tol0_unsafe', 0):.3f}"
            )
        lines.append("")
    with open(os.path.join(run, "report.txt"), "w") as f:
        f.write("\n".join(lines))


def _has_eval(run: str, update: int) -> bool:
    """記録に、その更新の番号の評価がもうあるか（再開したときに2回評価しない）。"""
    path = os.path.join(run, "cycle_log.jsonl")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any((r := json.loads(line)).get("stage") == "eval" and r.get("update") == update for line in f)


def run_eval(run: str, tr: ln.Trainer, cfg: AiConfig) -> None:
    t0 = time.time()
    ev = ln.evaluate(tr.brain, tr.analysis, cfg, tr.device, cfg.learn_eval_games)
    log_line(run, {"stage": "eval", "update": tr.updates, "seconds": round(time.time() - t0, 1), **ev})
    write_report(run)


def recorded_tables(folder: str, newest_files: int | None = None) -> set[int]:
    """記録のフォルダにある対局の、卓の番号（記録の `table`。古い記録は `seed`）。`newest_files` を渡すと、
    新しい方からその数のファイルだけを読む。"""
    paths = sorted(glob.glob(os.path.join(folder, "records_*.jsonl.gz")))
    if newest_files is not None:
        paths = paths[-newest_files:]
    return {r.get("table", r["seed"]) for path in paths for r in read_records(path)}


def self_records(run: str, cfg: AiConfig, brain: Brain, analysis, device, modes: list[str], first: bool = False) -> int:
    """このモデル自身で牌譜を作る（4席とも同じ打ち手。確率どおりに選ぶ）。`modes` は対局ごとの長さ。

    山は、対局ごとに、その場で引いた乱数で決める。卓の番号は、記録済みの続きから取る。`first`（最初の牌譜）の
    ときは、`modes` を0番からの並びとして、まだ記録のない番号だけを打つ（途中で切れて押し直しても、
    打ち足しすぎず、打ちかけだった卓も打ち直す）。"""
    folder = os.path.join(run, "records")
    # 作り直しのたびに、全部の牌譜を読まない。いちばん大きい卓の番号は、最後に打った回（`cycle_record_games` 局）
    # の記録にあるので、その回の分を必ず含むだけの、新しい方のファイルを読めば足りる
    tail = -(-cfg.cycle_record_games // cfg.record_games_per_file) + 1
    done = recorded_tables(folder, None if first else tail)
    base = cfg.rec_seed + CYCLE_SEED_OFFSET
    start = max([s - base + 1 for s in done if base <= s < cfg.rec_seed + REC_HALF_OFFSET] + [0])
    todo = [(i, m) for i, m in enumerate(modes)]
    if first:
        todo = [(i, m) for i, m in todo if base + i not in done]
    else:
        todo = [(start + i, m) for i, m in todo]
    kinds = (LATEST,) * 4
    specs = [pl.TableSpec(base + i, mode, i % 4, lambda _k: kinds) for i, mode in todo]
    writer = RecordWriter(folder, cfg.record_games_per_file)
    dms = None if cfg.learn_draw_max_shanten < 0 else cfg.learn_draw_max_shanten
    pl.play(
        specs,
        {LATEST: brain},
        analysis,
        cfg.rule,
        device,
        cfg.n_envs,
        keep=False,
        recorder=writer,
        draw_max_shanten=dms,
    )
    return len(todo)


def bootstrap(run: str, cfg: AiConfig, east: int, half: int) -> None:
    """最初の牌譜（まだ学んでいない、このモデル自身の対局）・局の分析モデル・読みのモデルを作る。"""
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    brain = Brain(cfg.brain_width, cfg.brain_layers).to(device).eval()
    untrained = an.AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers).to(device).eval()
    t0 = time.time()
    self_records(run, cfg, brain, untrained, device, ["4p-east"] * east + ["4p-half"] * half, first=True)
    log_line(run, {"stage": "boot_records", "seconds": round(time.time() - t0, 1), "east": east, "half": half})
    t0 = time.time()
    result = an.build_analysis(run, cfg)
    log_line(
        run,
        {
            "stage": "boot_analysis",
            "seconds": round(time.time() - t0, 1),
            "loss": result.get("loss"),
            "games": result.get("games"),
            "round_rms": result.get("round_rms"),
        },
    )
    t0 = time.time()
    meta = rd.build_data(run, cfg)
    t1 = time.time()
    report = rd.fit_reads(brain, run, cfg, device)
    rd.save_brain(os.path.join(run, "brain.pt"), brain, {"reads": report})
    log_line(
        run,
        {
            "stage": "boot_reads",
            "seconds_data": round(t1 - t0, 1),
            "seconds_fit": round(time.time() - t1, 1),
            "data": meta,
            "loss": {k: v["loss"] for k, v in report.items()},
            "calibration": {k: v.get("calibration") for k, v in report.items()},
            "count": {k: v.get("count") for k, v in report.items()},
        },
    )


def rebuild(tr: ln.Trainer) -> dict:
    """読みのモデル（局の分析・相手の読み・手の進行）を、新しい牌譜で前の重みから作り直し、価値を合わせ直す。"""
    cfg = tr.cfg
    t0 = time.time()
    rng = np.random.default_rng([cfg.rec_seed, tr.updates])
    modes = ["4p-east" if rng.random() < 0.5 else "4p-half" for _ in range(cfg.cycle_record_games)]
    self_records(tr.run, cfg, tr.brain, tr.analysis, tr.device, modes)
    result = an.build_analysis(tr.run, cfg, resume=True, max_games=cfg.analysis_recent_games)
    tr.analysis, _ = an.load_analysis(os.path.join(tr.run, "analysis.pt"), tr.device)
    rd.build_data(tr.run, cfg, max_games=cfg.reads_recent_games, recent=True)
    report = rd.fit_reads(tr.brain, tr.run, cfg, tr.device)
    warm = tr.value_warmup(cfg.cycle_value_warmup_max)
    tr.rebuilt_at = tr.updates
    tr.save()
    return {
        "stage": "rebuild",
        "update": tr.updates,
        "seconds": round(time.time() - t0, 1),
        "games": result.get("games"),
        "analysis_loss": result.get("loss"),
        "round_rms": result.get("round_rms"),
        "reads_loss": {k: v["loss"] for k, v in report.items()},
        "reads_count": {k: v.get("count") for k, v in report.items()},
        "reads_calibration": {k: v.get("calibration") for k, v in report.items()},
        "value_ev": warm,
        "ev_before": tr.last_ev,
    }


def _cycle(args, cfg: AiConfig, lock: RunLock, store) -> None:
    """印を持った後の、学習の本体。"""
    if not os.path.exists(os.path.join(args.run, "brain.pt")):
        bootstrap(args.run, cfg, args.boot_east, args.boot_half)
    tr = ln.Trainer(args.run, cfg, resume=True)
    # 作り直しの途中で切れていたら、先に作り直す
    if (
        tr.updates > 0
        and tr.updates % cfg.cycle_rebuild_every == 0
        and tr.rebuilt_at != tr.updates
        and tr.updates < args.updates
    ):
        log_line(args.run, rebuild(tr))
    if tr.updates == 0 and not _has_eval(args.run, 0):  # 学習を始める前の評価（比べる基準）
        run_eval(args.run, tr, cfg)
    while tr.updates < args.updates:
        row = tr.update()
        lock.touch()
        log_line(args.run, {"stage": "learn", **row})
        if cfg.max_memory_gb > 0 and memory.total_gb(row) > cfg.max_memory_gb:  # 保存は update の中で済んでいる
            raise SystemExit(f"メモリが上限（{cfg.max_memory_gb} GB）を超えた")
        if tr.updates % cfg.learn_eval_every == 0:
            run_eval(args.run, tr, cfg)
        if tr.updates % cfg.cycle_rebuild_every == 0 and tr.updates < args.updates:
            log_line(args.run, rebuild(tr))
        if store is not None:
            sync_push(args.run, store)


def sync_push(run: str, store, final: bool = False) -> None:
    """置き場へ上げる。つながらないなどの失敗では学習を止めない（次の更新でまた上げる）。置き場のほうが変わって
    いたら（別の端末が同じ学習を回している）、止める（終わりのときは、表示だけ）。"""
    try:
        sy.push(run, store)
    except sy.SyncConflictError as e:
        if not final:
            raise SystemExit(str(e)) from e
        print(e, flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"同期（push）に失敗した（学習は続ける）：{e}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--updates", type=int, required=True, help="押し引き・行動の学習の更新の回数（これまでの分を含む合計）"
    )
    parser.add_argument("--boot-east", type=int, default=2000)
    parser.add_argument("--boot-half", type=int, default=2000)
    add_config_arguments(parser)
    add_lock_argument(parser)
    parser.add_argument(
        "--sync",
        action="store_true",
        help="置き場（sync.py の MJ_SYNC_*）と同期する：始める前に取ってきて、更新のたびと終わったときに上げる",
    )
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    os.makedirs(args.run, exist_ok=True)
    store = None
    if args.sync:  # 印（lock.json）も届くので、別の端末で回っていれば下の RunLock で止まる
        store = sy.store_for(args.run)
        sy.pull(args.run, store)
    log_line(
        args.run,
        {
            "stage": "config",
            "commit": _commit(),
            "torch": torch.__version__,
            "mha_fastpath": torch.backends.mha.get_fastpath_enabled(),
            "args": sys.argv[1:] if argv is None else argv,
            **asdict(cfg),
        },
    )
    try:
        with RunLock(args.run, cfg.lock_timeout_min, args.take_over) as lock:
            try:
                _cycle(args, cfg, lock, store)
            finally:
                if store is not None:  # 印を外してから上げる（置き場の印も消える）
                    lock.release()
                    sync_push(args.run, store, final=True)
    except LockedError as e:
        raise SystemExit(f"{e}\n（終了コード {EXIT_LOCKED}）") from e


if __name__ == "__main__":
    main()
