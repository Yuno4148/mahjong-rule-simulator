"""記録のまとめ。RUN の log.jsonl（更新ごと）と eval.jsonl（評価ごと）の最近の値を、短い表にして出す。

    python -m riichienv.ai.report --run RUN [--last 10]

出力は文字だけの短い表で、そのまま貼り付けて報告できる（docs/ai_runbook.md）。目安を外れた値には
`!` で始まる注意の印が付く（表の右端と、最後の「注意」の欄）：

- `!P`：押し度の9割以上が端の1区画にある（更新ごとの記録では、0.05 未満か 0.95 超が9割以上。評価では、
  押し度の分布の両端の区画のどちらかが9割以上）。評価で3回続くと、注意の欄にも出す。
- `!C`：clip_frac が 0.3 を超えている。3回の更新で続くと、注意の欄にも出す。
- `!M`：メモリ（MPS ならプロセス + GPU の確保量、CUDA ならプロセスだけ）が、上限 `max_memory_gb` の8割を超えている。
- `!V`：再開のときの、保存と今のコードの版の違い（log.jsonl の commit_mismatch。注意の欄だけ）。
- `!K`：打ち切りが、重みを1回も動かさないうちに起きている（steps が 0）。3回の更新で続くと、注意の欄にも出す。
"""

from __future__ import annotations

import argparse
import json
import os

from .config import AiConfig

EDGE_FRAC = 0.9  # 押し度の分布の、端の1区画にある割合の目安
CLIP_LIMIT = 0.3
MEMORY_FRAC = 0.8  # 上限のこの割合を超えたら注意
RUN_LENGTH = 3  # 「続く」とみなす回数
MODE_NAMES = {"single": "1局", "east": "東風", "half": "半荘"}


def read_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # 書きかけの行
    return rows


def _num(row: dict, key: str, default: float = float("nan")) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) else default


def memory_total(row: dict) -> float:
    """上限と比べる量（memory.total_gb と同じ）。前の名前（mps_driver_gb）の記録も読める。"""
    gpu = row.get("gpu") or ("mps" if "mps_driver_gb" in row else None)
    reserved = _num(row, "gpu_reserved_gb", _num(row, "mps_driver_gb", 0.0))
    return _num(row, "rss_gb", 0.0) + (reserved if gpu == "mps" else 0.0)


def update_flags(row: dict, max_memory_gb: float) -> list[str]:
    flags = []
    if max(_num(row, "push_low_frac", 0.0), _num(row, "push_high_frac", 0.0)) >= EDGE_FRAC:
        flags.append("!P")
    if _num(row, "final_clip_frac", 0.0) > CLIP_LIMIT:
        flags.append("!C")
    if max_memory_gb > 0 and memory_total(row) > MEMORY_FRAC * max_memory_gb:
        flags.append("!M")
    if row.get("early_stop") and row.get("steps", 1) == 0:
        flags.append("!K")
    return flags


def eval_edge(entry: dict) -> float:
    """評価の押し度の分布で、両端の区画のうち大きい方の割合。押し度の記録がなければ 0。"""
    hist = entry.get("push", {}).get("histogram")
    if not hist or sum(hist) == 0:
        return 0.0
    return max(hist[0], hist[-1]) / sum(hist)


def _ends_with_run(flags_per_row: list[bool], length: int = RUN_LENGTH) -> bool:
    return len(flags_per_row) >= length and all(flags_per_row[-length:])


def _update_table(updates: list[dict], max_mem: float, last: int) -> list[str]:
    recent = updates[-last:]
    lines = [
        "",
        f"[更新ごと] 最近 {len(recent)} 回"
        "（kl・clip は最後に測った値。push の low/high は押し度が 0.05 未満/0.95 超の割合）",
        "upd   score reward   ent     kl  clip stop steps push  low  high  dec/s  upd_s mem_GB flag",
    ]
    for r in recent:
        flags = update_flags(r, max_mem)
        lines.append(
            f"{r['update']:>4} {_num(r, 'mean_score_delta'):>7.2f} {_num(r, 'mean_reward'):>6.3f} "
            f"{_num(r, 'entropy'):>5.2f} {_num(r, 'final_approx_kl'):>6.4f} {_num(r, 'final_clip_frac'):>5.2f} "
            f"{'Y' if r.get('early_stop') else '-':>4} {r.get('steps', 0):>5} "
            f"{_num(r, 'push_mean'):>4.2f} {_num(r, 'push_low_frac'):>4.2f} {_num(r, 'push_high_frac'):>5.2f} "
            f"{_num(r, 'decisions_per_sec'):>6.0f} {_num(r, 'update_sec'):>6.1f} {memory_total(r):>6.2f} "
            f"{' '.join(flags)}"
        )
    if not recent:
        lines.append("（記録がまだない）")
    return lines


def _eval_table(eval_rows: list[dict], last: int) -> list[str]:
    shown = eval_rows[-last:]
    lines = [
        "",
        f"[評価ごと] 最近 {len(shown)} 回"
        "（1局＝素点の増減÷1000、東風・半荘＝最終的なポイント。edge＝押し度が両端の区画に入る割合）",
        "upd  len        score       win tenpai dealin  push  edge   sec flag",
    ]
    for r in shown:
        for mode in ("single", "east", "half"):
            e = r.get(mode)
            if e is None:
                continue
            if mode == "single":
                score = f"{e['delta_mean']:>7.3f}+-{e['delta_stderr']:.3f}"
            else:
                score = f"{e['points_mean']:>7.2f}+-{e['points_stderr']:.2f}"
            edge = eval_edge(e)
            push = e.get("push", {}).get("mean", float("nan"))
            lines.append(
                f"{r['update']:>4} {MODE_NAMES[mode]:<4} {score:>16} {e['win_rate']:>6.3f} {e['tenpai_rate']:>6.3f} "
                f"{e['deal_in_rate']:>6.3f} {push:>5.2f} {edge:>5.2f} {e['seconds']:>5.0f} "
                f"{'!P' if edge >= EDGE_FRAC else ''}"
            )
    if not shown:
        lines.append("（評価の記録がまだない）")
    singles = [r["single"]["delta_mean"] for r in eval_rows if "single" in r]
    if len(singles) >= 2:
        lines.append(f"1局の素点の増減：最初の評価 {singles[0]:.3f} → 最新 {singles[-1]:.3f}（評価 {len(singles)} 回）")
    return lines


def _notes(updates: list[dict], eval_rows: list[dict], events: list[dict], max_mem: float) -> list[str]:
    notes = []
    for r in events:
        if r["event"] == "start":
            continue  # 始めるたびの記録（端末の名前・作業場所の設定）。注意ではない
        if r["event"] == "parked_discarded":
            continue  # 止めるとき、局の区切りで止めていた対局を捨てた数。注意ではない（2026-11-11 追加）
        if r["event"] == "commit_mismatch":
            notes.append(
                f"!V コードの版が保存と違う（更新 {r['update']}）：保存 {r.get('saved_commit')}、今 {r.get('commit')}"
            )
        else:
            notes.append(f"止まった記録（更新 {r['update']}）：{r['event']} {r.get('reason', '')}")
    edge_updates = [max(_num(r, "push_low_frac", 0.0), _num(r, "push_high_frac", 0.0)) >= EDGE_FRAC for r in updates]
    if _ends_with_run(edge_updates):
        notes.append(f"!P 押し度の9割以上が端にある状態が、直近 {RUN_LENGTH} 回の更新で続いている")
    for mode in ("single", "east", "half"):
        flags = [eval_edge(r[mode]) >= EDGE_FRAC for r in eval_rows if mode in r]
        if _ends_with_run(flags):
            notes.append(
                f"!P 評価（{MODE_NAMES[mode]}）で、押し度の9割以上が端の区画にある状態が、"
                f"{RUN_LENGTH} 回の評価で続いている"
            )
    if _ends_with_run([_num(r, "final_clip_frac", 0.0) > CLIP_LIMIT for r in updates]):
        notes.append(f"!C clip_frac が {CLIP_LIMIT} を超える状態が、直近 {RUN_LENGTH} 回の更新で続いている")
    if _ends_with_run([bool(r.get("early_stop")) and r.get("steps", 1) == 0 for r in updates]):
        notes.append(f"!K 打ち切りが毎回1回目（重みを動かす前）に起きている（直近 {RUN_LENGTH} 回）")
    if updates and max_mem > 0 and memory_total(updates[-1]) > MEMORY_FRAC * max_mem:
        percent = int(MEMORY_FRAC * 100)
        notes.append(f"!M メモリ {memory_total(updates[-1]):.2f}GB が、上限 {max_mem}GB の {percent}% を超えている")
    return notes


def build_report(
    log_rows: list[dict], eval_rows: list[dict], config: dict, last: int = 10, run_name: str = "RUN"
) -> str:
    """表の文字列を作る。`config` は設定の辞書（max_memory_gb などを読む。なくてもよい）。"""
    max_mem = float(config.get("max_memory_gb", 0.0))
    updates = [r for r in log_rows if "event" not in r]
    events = [r for r in log_rows if "event" in r]
    lines = [
        f"{run_name}  更新 {updates[-1]['update'] if updates else 0} 回  "
        f"対局 {updates[-1].get('games_total', 0) if updates else 0} 局"
        f"  設定 lr={config.get('lr')} target_kl={config.get('target_kl')} epochs={config.get('epochs')}"
        f" n_envs={config.get('n_envs')} 上限={max_mem}GB"
    ]
    lines += _update_table(updates, max_mem, last)
    lines += _eval_table(eval_rows, last)
    notes = _notes(updates, eval_rows, events, max_mem)
    lines += ["", "[注意] " + ("なし" if not notes else "")]
    lines += [f"  {n}" for n in notes]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（log.jsonl・eval.jsonl がある）")
    parser.add_argument("--last", type=int, default=10, help="表に出す最近の行の数（既定 10）")
    args = parser.parse_args(argv)
    config_path = os.path.join(args.run, "config.json")
    config = AiConfig.load(config_path).__dict__ if os.path.exists(config_path) else {}
    print(
        build_report(
            read_jsonl(os.path.join(args.run, "log.jsonl")),
            read_jsonl(os.path.join(args.run, "eval.jsonl")),
            config,
            args.last,
            os.path.basename(os.path.abspath(args.run)),
        )
    )


if __name__ == "__main__":
    main()
