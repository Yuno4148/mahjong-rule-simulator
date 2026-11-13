"""記録のまとめ。RUN の log.jsonl（更新ごと）と eval.jsonl（評価ごと）から、表を作って出す。

    python -m riichienv.ai.report --run RUN

最初の2つが、学習の途中の評価のたびにも出る「比べる表」（設計メモ版161）。同じ表を RUN/report.txt にも書く：
(a) 評価を1行ずつ並べた表（新しい行が下に増える）、(b) 学習中の値と見張りの値の、10回ずつの平均の表。
日本語と数字が混ざっても列がそろうよう、全角の幅を2として数える（`display_width`）。続けて、注意の欄が出る。

出力は文字だけの表で、そのまま貼り付けて報告できる（docs/ai_runbook.md）。目安を外れた値には
`!` で始まる注意の印が付く（表の右端と、最後の「注意」の欄）：

- `!P`：押し度の9割以上が端の1区画にある（更新ごとの記録では、0.05 未満か 0.95 超が9割以上。評価では、
  押し度の分布の両端の区画のどちらかが9割以上）。評価で3回続くと、注意の欄にも出す。
- `!C`：clip_frac が 0.3 を超えている。3回の更新で続くと、注意の欄にも出す。
- `!M`：メモリ（macOS なら物理フットプリント、ほかは MPS ならプロセス + GPU の確保量、CUDA ならプロセスだけ）が、
  上限 `max_memory_gb` の8割を超えている。
- `!V`：再開のときの、保存と今のコードの版の違い（log.jsonl の commit_mismatch。注意の欄だけ）。
- `!K`：打ち切りが、重みを1回も動かさないうちに起きている（steps が 0）。3回の更新で続くと、注意の欄にも出す。

学習の相手が自分と同じモデルになってからの警報（設計メモ版160。記録と注意の欄に出す。学習は止めない）：

- `!E`：判断の種類（discard・call・riichi・kan・kyushu）のどれかのエントロピーが 0.05 を下回った。
  注意の欄は、直近の更新の平均で見る（更新ごとの記録の `alerts` は、その回の値）。
- `!W`：更新 200 を過ぎても、和了率（1席あたり）が 5% に届かない（直近 10 回の平均）。
- `!D`：更新 200 を過ぎても、流局率が下がらない（直近 10 回の平均が、最初の 10 回の平均以上）。
- `!O`：（段階2）対局の最初の局の予測と実際の最終的なポイントの差の二乗の平均が、予測のモデルを作ったときの
  検証の損失の 1.5 倍を超えた（直近 10 回の平均）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import unicodedata

from .config import AiConfig

EDGE_FRAC = 0.9  # 押し度の分布の、端の1区画にある割合の目安
CLIP_LIMIT = 0.3
MEMORY_FRAC = 0.8  # 上限のこの割合を超えたら注意
RUN_LENGTH = 3  # 「続く」とみなす回数
MODE_NAMES = {"single": "1局", "east": "東風", "half": "半荘"}
ENTROPY_KINDS = (("discard", "打牌"), ("call", "鳴き"), ("riichi", "リーチ"), ("kan", "カン"), ("kyushu", "九種"))
ENTROPY_FLOOR = 0.05  # 判断の種類のエントロピーがこれを下回ったら警報
ALERT_AFTER = 200  # 和了率・流局率の警報は、この更新を過ぎてから
WIN_FLOOR = 0.05  # 1席あたりの和了率の目安
OUTCOME_RATIO = 1.5  # 予測の誤差が、検証の損失のこの倍を超えたら警報
WINDOW = 10  # 「10回ずつの平均」の幅（更新の回数）
REPORT_FILE = "report.txt"  # RUN の中の、比べる表のテキスト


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
    if "footprint_gb" in row:
        return _num(row, "footprint_gb", 0.0)
    gpu = row.get("gpu") or ("mps" if "mps_driver_gb" in row else None)
    reserved = _num(row, "gpu_reserved_gb", _num(row, "mps_driver_gb", 0.0))
    return _num(row, "rss_gb", 0.0) + (reserved if gpu == "mps" else 0.0)


def eval_edge(entry: dict) -> float:
    """評価の押し度の分布で、両端の区画のうち大きい方の割合。押し度の記録がなければ 0。"""
    hist = entry.get("push", {}).get("histogram")
    if not hist or sum(hist) == 0:
        return 0.0
    return max(hist[0], hist[-1]) / sum(hist)


def _ends_with_run(flags_per_row: list[bool], length: int = RUN_LENGTH) -> bool:
    return len(flags_per_row) >= length and all(flags_per_row[-length:])


# ---- 表を作る部品 ----


def display_width(text: str) -> int:
    """表示の幅。全角（W・F）を2、そのほかを1として数える（日本語と数字が混ざっても列をそろえるため）。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in text)


def _pad(text: str, width: int, right: bool = True) -> str:
    gap = max(width - display_width(text), 0)
    return " " * gap + text if right else text + " " * gap


def format_table(groups: list[list[str]], rows: list[list[str]], left: tuple[int, ...] = ()) -> list[str]:
    """表を作る。`groups` は、見出しの組（組の間は " | " で区切る）。`rows` の各行は、全部の列のセル。

    列の幅は、見出しとセルの表示の幅の最大。`left` に入れた列は左そろえ、ほかは右そろえ。
    """
    heads = [h for g in groups for h in g]
    widths = [max([display_width(h)] + [display_width(r[i]) for r in rows]) for i, h in enumerate(heads)]
    sizes = [len(g) for g in groups]

    def line(cells: list[str]) -> str:
        parts, at = [], 0
        for size in sizes:
            part = [_pad(cells[i], widths[i], right=i not in left) for i in range(at, at + size)]
            parts.append(" ".join(part))
            at += size
        return " | ".join(parts).rstrip()

    return [line(heads)] + [line(r) for r in rows]


def _mean(rows: list[dict], key: str) -> float | None:
    """記録の行の、`key` の値の平均（記録がない・数でない行は飛ばす。1つもなければ None）。"""
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not math.isnan(float(r[key]))]
    return sum(vals) / len(vals) if vals else None


def _fmt(value: float | None, spec: str, scale: float = 1.0, unit: str = "") -> str:
    return "-" if value is None else f"{value * scale:{spec}}{unit}"


def _pm(mean: float | None, err: float | None, mean_spec: str, err_spec: str) -> str:
    return "-" if mean is None else f"{mean:{mean_spec}}±{err or 0.0:{err_spec}}"


def eval_compare_table(eval_rows: list[dict]) -> list[str]:
    """(a) これまでの評価を1行ずつ並べた表。新しい行が下に増える。"""
    groups = [
        ["更新"],
        ["1局 素点", "和了", "テンパイ", "放銃", "リーチ", "鳴き"],
        ["確率 素点", "確率 和了"],
        ["東風戦", "半荘戦"],
        ["押しR有", "押しR無", "危険相関"],
    ]
    rows = []
    for r in eval_rows:
        single, east, half = r.get("single") or {}, r.get("east") or {}, r.get("half") or {}
        sample = r.get("single_sample") or {}
        base = single or east or half
        push = single.get("push") or {}
        rows.append(
            [
                str(r.get("update", "-")),
                _pm(single.get("delta_mean"), single.get("delta_stderr"), ".3f", ".3f"),
                _fmt(base.get("win_rate"), ".1f", 100, "%"),
                _fmt(base.get("tenpai_rate"), ".1f", 100, "%"),
                _fmt(base.get("deal_in_rate"), ".1f", 100, "%"),
                _fmt(base.get("riichi_rate"), ".1f", 100, "%"),
                _fmt(base.get("calls_per_game"), ".2f"),
                _pm(sample.get("delta_mean"), sample.get("delta_stderr"), ".3f", ".3f"),
                _fmt(sample.get("win_rate"), ".1f", 100, "%"),
                _pm(east.get("points_mean"), east.get("points_stderr"), ".2f", ".2f"),
                _pm(half.get("points_mean"), half.get("points_stderr"), ".2f", ".2f"),
                _fmt(push.get("mean_when_opponent_riichi"), ".3f"),
                _fmt(push.get("mean_when_no_opponent_riichi"), ".3f"),
                _fmt(push.get("corr_with_danger"), "+.2f"),
            ]
        )
    if not rows:
        return ["（評価の記録がまだない）"]
    return format_table(groups, rows)


def learn_compare_table(updates: list[dict], step: int = WINDOW) -> list[str]:
    """(b) 学習中の値と見張りの値の、`step` 回ずつの平均の表（更新1〜10、11〜20、…）。

    素点は、混ざった卓での最新の席・過去の世代の席の素点の増減÷1000（混ざった卓がない回は、全体の素点の増減）。
    記録にない値（前の名前の記録など）は「-」。エントロピーは、種類ごとの記録がなければ全体の1列だけ出す。
    """
    by_kind = any(f"entropy_{k}" in r for r in updates for k, _ in ENTROPY_KINDS)
    ent_cols = list(ENTROPY_KINDS) if by_kind else [("", "全体")]
    groups = [
        ["更新"],
        ["素点最新", "素点過去"],
        ["kl", "clip", "押し度", "価値EV", "価値EV終"],
        ["打切", "方策歩", "価値歩", "リーチ選", "鳴き選", "nリーチ"],
        [f"E{name}" for _, name in ent_cols],
        ["流局", "和了", "テンパイ", "放銃", "リーチ", "鳴き"],
    ]
    buckets: dict[int, list[dict]] = {}
    for r in updates:
        buckets.setdefault((int(r["update"]) - 1) // step, []).append(r)
    rows = []
    for k, rs in sorted(buckets.items()):
        label = f"{k * step + 1}〜{min(int(rs[-1]['update']), k * step + step)}"
        latest = _mean(rs, "delta_latest")
        if latest is None:
            latest = _mean(rs, "mean_score_delta")
        ents = [_fmt(_mean(rs, f"entropy_{kind}" if kind else "entropy"), ".3f") for kind, _ in ent_cols]
        rows.append(
            [
                label,
                _fmt(latest, ".2f"),
                _fmt(_mean(rs, "delta_gen"), ".2f"),
                _fmt(_mean(rs, "final_approx_kl"), ".4f"),
                _fmt(_mean(rs, "final_clip_frac"), ".2f"),
                _fmt(_mean(rs, "push_mean"), ".3f"),
                _fmt(_mean(rs, "value_ev"), ".2f"),
                _fmt(_mean(rs, "value_ev_final"), ".2f"),
                f"{sum(bool(r.get('early_stop')) for r in rs)}/{len(rs)}",
                _fmt(_mean(rs, "steps"), ".1f"),
                _fmt(_mean(rs, "value_steps"), ".1f"),
                _fmt(_mean(rs, "do_rate_riichi"), ".2f"),
                _fmt(_mean(rs, "call_rate"), ".2f"),
                _fmt(_mean(rs, "n_riichi"), ".0f"),
                *ents,
                _fmt(_mean(rs, "draw_rate"), ".1f", 100, "%"),
                _fmt(_mean(rs, "win_rate"), ".1f", 100, "%"),
                _fmt(_mean(rs, "tenpai_rate"), ".1f", 100, "%"),
                _fmt(_mean(rs, "deal_in_rate"), ".1f", 100, "%"),
                _fmt(_mean(rs, "riichi_rate"), ".1f", 100, "%"),
                _fmt(_mean(rs, "calls_per_seat"), ".2f"),
            ]
        )
    if not rows:
        return ["（更新の記録がまだない）"]
    return format_table(groups, rows)


# ---- 警報（学習の相手が自分と同じモデルになってから） ----


def row_alerts(row: dict, outcome_val: float | None = None) -> list[str]:
    """更新1回の記録から分かる警報。更新ごとの記録の `alerts` に入れる。"""
    alerts = []
    for kind, name in ENTROPY_KINDS:
        value = row.get(f"entropy_{kind}")
        if isinstance(value, (int, float)) and value < ENTROPY_FLOOR:
            alerts.append(f"!E {name}のエントロピーが {ENTROPY_FLOOR} を下回った（{value:.3f}）")
    win = row.get("win_rate")
    if isinstance(win, (int, float)) and row.get("update", 0) > ALERT_AFTER and win < WIN_FLOOR:
        alerts.append(f"!W 和了率が {WIN_FLOOR:.0%} に届かない（{win:.1%}）")
    mse = row.get("outcome_nmse")
    if outcome_val and isinstance(mse, (int, float)) and mse > OUTCOME_RATIO * outcome_val:
        alerts.append(f"!O 予測の誤差 {mse:.3f} が、検証の損失 {outcome_val:.3f} の {OUTCOME_RATIO} 倍を超えた")
    return alerts


def notes(
    updates: list[dict], eval_rows: list[dict], events: list[dict], max_mem: float, outcome_val: float | None = None
) -> list[str]:
    """注意の欄：止まった記録・目安を外れた状態の続き（直近 3 回）・直近 10 回の平均で見る警報。"""
    notes = []
    for r in events:
        if r["event"] == "start":
            continue  # 始めるたびの記録（端末の名前・作業場所の設定）。注意ではない
        if r["event"] == "parked_discarded":
            continue  # 止めるとき、局の区切りで止めていた対局を捨てた数。注意ではない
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
    if not updates:
        return notes
    recent = f"直近 {WINDOW} 回"
    for kind, name in ENTROPY_KINDS:
        value = _mean(updates[-WINDOW:], f"entropy_{kind}")
        if value is not None and value < ENTROPY_FLOOR:
            notes.append(f"!E {name}のエントロピーが {ENTROPY_FLOOR} を下回っている（{recent}の平均 {value:.3f}）")
    if int(updates[-1]["update"]) > ALERT_AFTER:
        win = _mean(updates[-WINDOW:], "win_rate")
        if win is not None and win < WIN_FLOOR:
            notes.append(f"!W 更新 {ALERT_AFTER} を過ぎても、和了率が {WIN_FLOOR:.0%} に届かない（{recent} {win:.1%}）")
        first, last = _mean(updates[:WINDOW], "draw_rate"), _mean(updates[-WINDOW:], "draw_rate")
        if first is not None and last is not None and last >= first:
            notes.append(
                f"!D 更新 {ALERT_AFTER} を過ぎても、流局率が下がらない（最初の {WINDOW} 回 {first:.1%}"
                f" → {recent} {last:.1%}）"
            )
    mse = _mean(updates[-WINDOW:], "outcome_nmse")
    if outcome_val and mse is not None and mse > OUTCOME_RATIO * outcome_val:
        notes.append(
            f"!O 予測の誤差 {mse:.3f}（{recent}）が、検証の損失 {outcome_val:.3f} の {OUTCOME_RATIO} 倍を超えた"
        )
    return notes


def build_tables(
    log_rows: list[dict],
    eval_rows: list[dict],
    config: dict,
    run_name: str = "RUN",
    outcome_val: float | None = None,
) -> str:
    """表の文字列を作る。`config` は設定の辞書（max_memory_gb などを読む。なくてもよい）。

    比べる表（(a) 評価、(b) 学習中の10回ずつの平均）と注意の欄。`outcome_val` は予測のモデルを作ったときの
    検証の損失（段階2の警報に使う。なくてもよい）。
    """
    max_mem = float(config.get("max_memory_gb", 0.0))
    updates = [r for r in log_rows if "event" not in r]
    events = [r for r in log_rows if "event" in r]
    lines = [
        f"{run_name}  更新 {updates[-1]['update'] if updates else 0} 回  "
        f"対局 {updates[-1].get('games_total', 0) if updates else 0} 局"
        f"  設定 lr={config.get('lr')} target_kl={config.get('target_kl')} epochs={config.get('epochs')}"
        f" n_envs={config.get('n_envs')} 上限={max_mem}GB",
        "",
        "評価（全ツッパの機械3人が相手）",
        *eval_compare_table(eval_rows),
        "",
        f"学習中（{WINDOW}回ずつの平均）",
        *learn_compare_table(updates),
    ]
    found = notes(updates, eval_rows, events, max_mem, outcome_val)
    lines += ["", "[注意] " + ("なし" if not found else "")]
    lines += [f"  {n}" for n in found]
    return "\n".join(lines)


def outcome_validation(run: str) -> float | None:
    """RUN/outcome.json（予測のモデルを作ったときの記録）から、最後の検証の損失。なければ None。"""
    try:
        with open(os.path.join(run, "outcome.json"), encoding="utf-8") as f:
            val = json.load(f).get("val_loss") or []
    except (OSError, json.JSONDecodeError):
        return None
    return float(val[-1]) if val else None


def run_tables(run: str) -> str:
    """RUN の記録（log.jsonl・eval.jsonl・config.json・outcome.json）から表を作る。`report` コマンドと学習が使う。"""
    config_path = os.path.join(run, "config.json")
    config = AiConfig.load(config_path).__dict__ if os.path.exists(config_path) else {}
    return build_tables(
        read_jsonl(os.path.join(run, "log.jsonl")),
        read_jsonl(os.path.join(run, "eval.jsonl")),
        config,
        os.path.basename(os.path.abspath(run)),
        outcome_validation(run),
    )


def write_report_file(run: str, text: str) -> str:
    """表を RUN/report.txt に書く（評価のたびに上書き）。一時ファイルに書いてから置き換えるので、書きかけが残らない。

    文字は UTF-8（BOM なし）、拡張子は .txt なので、ドライブでもスマートフォンでも text/plain として開ける。
    """
    path = os.path.join(run, REPORT_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    os.replace(tmp, path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（log.jsonl・eval.jsonl がある）")
    args = parser.parse_args(argv)
    print(run_tables(args.run))


if __name__ == "__main__":
    main()
