"""一人麻雀の学習の進み具合の画面に出す、数字のファイル（JSON）を作る。

画面は、隣の `solo_report.html` の1枚。見た目と描き方は、そちらにだけ書く。画面は、開いたときに、同じ場所の
`data.json` を読んで描く。だから、学習が進んでも、作り直すのは数字のファイルだけ（画面は、置いたまま）。ここには、
見た目を書かない。

画面の役目は、「強くなっているか」を一目で確かめること。強さは、同じ条件で比べて、上回ること。だから、画面は、
材料を並べるのではなく、比べた結果を出す：
- いちばん上に、答え。和了の9行（ドラの出し方 × 狙い）に、いまのモデルの最新の列と、差を2つ：1つ前の列との差と、
  これまでの最高の列との差。差が揺れより大きければ、色を付ける。比べる相手がまだなければ、「—」。
- その下に、報告の表と同じ順のグラフ（和了・空振り・条件のないリーチ・役）。いまのモデルが色、これまでのモデルは
  灰色。これまでの最高の高さに、横線を1本。和了・空振り・条件のないリーチは、それぞれ、9本の縦の目盛りをそろえる
  （行どうしを比べられるように）。
- 絞り込みのボタン（ドラの出し方・狙い）で、選んだ行だけを、表とグラフに残す。
「これまでの最高」の相手は、画面に並べた全部のモデルの、全部の列（測った形の違うモデルも含める）。線は、モデル
ごとに1本で、モデルどうしはつながない。測った形の変わり目には、縦線を引く。

数字は、確かめ（決まった手と山を、でたらめなし・教師なしで打った結果）の、256回のうちの回数。列は、100セットごとの
平均（区切りの途中の100セットは、列にしない。確かめ1回ぶんは、出さない）。セットは、手牌1つぶん。卓の形（副露付き
一人麻雀）では、記録の1巡が4セットぶんなので、セットに直して数える。

並べるモデルは、学習の置き場所の隣の `solo_report.json` に書く（なければ、`--run` の学習だけ）。モデルは、設計
1つぶん（同じ置き場所でも、途中で設計を変えたら、分けて書く）：
  {"models": [{"dir": "solo_100set_v2", "name": "1人麻雀（500セットまで）", "until": 500, "check": "1人麻雀",
               "main": true},
              {"dir": "solo_patterns_on_table", "name": "1人麻雀（500〜1345セット）", "since": 1245,
               "check": "副露付き1人麻雀", "main": true},
              {"dir": "solo_table", "name": "副露付き1人麻雀", "check": "副露付き1人麻雀", "main": true}, …]}
  name＝何の学習か（読んでわかる言い方で書く。いまのモデルの名前は、画面のいちばん上に出る）、since・until＝使う
  セットの範囲（列は since の次のセットから数える）、check＝どの形で測ったか（形の変わり目に、縦線を引く）、
  main＝いまのモデルに続く本筋か（役の表に並べる）。

使い方：
  python -m riichienv.ai.solo_report --run RUN --out data.json   # 数字のファイルを書く（省くと RUN/report.json）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import dataclass

from . import solo

DORAS = (("all", "ドラあり"), ("no_red", "赤なし"), ("none", "ドラなし"))
AIMS = (("3900", "3900以上"), ("7700", "7700以上"), ("haneman", "跳満以上"))
PERIOD = 100  # 平均にする区切り（セット）
TRIALS = 256  # 確かめの、ドラの出し方・狙いごとの試行の数
MENZEN = solo.FORM_NAMES.index("門前清自摸和")


@dataclass
class Column:
    """列1つ：100セットの区切りの終わりのセットと、その間の確かめの平均・ばらつき・回数。"""

    x: int
    mean: float
    var: float
    n: int


@dataclass
class Model:
    """設計1つぶんのモデル：名前、確かめの行（セット、数字）、列を数え始めるセット、どの確かめで測ったか。"""

    label: str
    rows: list[tuple[int, dict]]
    base: int
    check: str
    main: bool
    current: bool = False

    def columns(self, doras: str, aim: str, pick) -> list[Column]:
        """終わった100セットの区切りごとの列。`pick` は、ドラの出し方・狙い1つぶんの数字から値を取る（その頃の
        記録にない数字なら None）。"""
        raw = []
        for x, row in self.rows:
            cell = cells(row).get(doras, {}).get(aim)
            value = None if cell is None else pick(cell)
            if value is not None:
                raw.append((x, value))
        out = []
        for hi in range(self.base + PERIOD, (raw[-1][0] if raw else 0) + 1, PERIOD):
            part = [v for x, v in raw if hi - PERIOD < x <= hi]
            if part:
                out.append(Column(hi, statistics.mean(part), statistics.pvariance(part), len(part)))
        return out


@dataclass
class Board:
    """画面に並べるモデルの全部と、いま回している学習の記録（状態の段に使う）。"""

    models: list[Model]
    rounds: list[dict]
    checks: list[dict]
    base: int
    per: int

    @property
    def current(self) -> Model:
        return next(m for m in self.models if m.current)

    @property
    def now(self) -> int:
        return self.base + (self.rounds[-1]["round"] - self.base) * self.per

    @property
    def span(self) -> tuple[int, int]:
        """横の範囲：いちばん古いモデルの始まりから、いまの区切りの終わりまで。"""
        x1 = self.base + PERIOD * max(1, math.ceil((self.now - self.base) / PERIOD))
        return min(m.base for m in self.models) // PERIOD * PERIOD, x1

    def edges(self) -> list[int]:
        """確かめの変わり目（そこで区切り、線をつながない）。その確かめの、最初の列の少し手前のセット。"""
        firsts = {}
        for m in self.models:
            first = m.base + PERIOD - PERIOD // 4
            firsts[m.check] = min(firsts.get(m.check, first), first)
        return sorted(firsts.values())[1:]


def cells(row: dict) -> dict[str, dict]:
    """確かめの行の、ドラの出し方 → 狙い → 数字。ドラの出し方を分ける前の記録は、ドラありだけ。"""
    if "deal" in row:
        return {"all": row["deal"]}
    return {d: row[d]["deal"] for d, _ in DORAS if d in row}


def read(path: str) -> tuple[list[dict], list[dict], int, int]:
    """学習の置き場所 `path` の記録：学習の回の行、確かめの行（確かめだけを回した行も）、始めたときのセットの数、
    記録の1巡が何セットぶんか。"""
    with open(os.path.join(path, "solo_log.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rounds = [r for r in rows if r["stage"] == "round"]
    checks = [r for r in rows if r["stage"] in ("check", "probe")]
    table = bool(rounds) and rounds[0].get("starts", [""])[0].startswith("卓")
    return rounds, checks, rounds[0]["round"] - 1 if rounds else 0, 4 if table else 1


def load(path: str) -> Board:
    """学習 `path` と、その隣の `solo_report.json` に書いてあるモデル。"""
    folder, name = os.path.split(os.path.abspath(path))
    config = {}
    if os.path.exists(os.path.join(folder, "solo_report.json")):
        with open(os.path.join(folder, "solo_report.json"), encoding="utf-8") as f:
            config = json.load(f)
    listed = list(config.get("models", []))
    if all(item["dir"] != name for item in listed):
        listed.append({"dir": name, "main": True})
    models = []
    for item in listed:
        if not os.path.exists(os.path.join(folder, item["dir"], "solo_log.jsonl")):
            continue
        rounds, checks, base, per = read(os.path.join(folder, item["dir"]))
        since, until = item.get("since", base), item.get("until")
        # セットの順に並べる（確かめだけを、あとから別の網で回して足した記録は、順になっていない）
        rows = sorted(((base + (c["round"] - base) * per, c) for c in checks), key=lambda row: row[0])
        rows = [(x, c) for x, c in rows if x > since and (until is None or x <= until)]
        models.append(Model(item.get("name", item["dir"]), rows, since, item.get("check", ""), bool(item.get("main"))))
        models[-1].current = item["dir"] == name
    rounds, checks, base, per = read(path)
    return Board(models, rounds, checks, base, per)


def compare(board: Board, doras: str, aim: str, pick) -> tuple[Column | None, Column | None, Column | None]:
    """いまのモデルの最新の列と、比べる相手2つ：1つ前の列と、これまでの最高の列（画面に並べた全部のモデルの、
    いまのモデルの最新の列より前の全部の列の中で、いちばん高いもの）。なければ None。"""
    own = board.current.columns(doras, aim, pick)
    if not own:
        return None, None, None
    earlier = [
        c for m in board.models for c in m.columns(doras, aim, pick) if m is not board.current or c.x < own[-1].x
    ]
    return own[-1], own[-2] if len(own) > 1 else None, max(earlier, key=lambda c: c.mean, default=None)


def points(cols: list[Column]) -> list[list[float]]:
    """列を、画面に渡す形（終わりのセット、平均）にする。"""
    return [[c.x, round(c.mean, 3)] for c in cols]


def gap(now: Column, other: Column | None) -> dict | None:
    """差：相手がなければ None。差が揺れ（2つの列の平均の標準誤差の2倍）より大きければ、向き（up・down）を付ける。"""
    if other is None:
        return None
    diff = now.mean - other.mean
    noise = 2 * math.sqrt(now.var / now.n + other.var / other.n)
    return {"diff": round(diff, 3), "way": "flat" if abs(diff) <= noise else "up" if diff > 0 else "down"}


def answer(board: Board) -> list[dict]:
    """いちばん上の答え：和了の9行に、いまのモデルの最新の列と、1つ前の列との差と、これまでの最高の列との差。"""
    out = []
    for d, _ in DORAS:
        for aim, _ in AIMS:
            now, prev, best = compare(board, d, aim, lambda cell: cell["win"] * TRIALS)
            if now is None and not any(m.columns(d, aim, lambda cell: cell["win"]) for m in board.models):
                continue
            row = {"d": d, "a": aim, "now": None, "prev": None, "best": None}
            if now is not None:
                row.update(now=round(now.mean, 3), prev=gap(now, prev), best=gap(now, best))
            out.append(row)
    return out


def graph(board: Board, title: str, key: str) -> dict:
    """和了・空振り・条件のないリーチの形：表の1行（ドラの出し方 × 狙い）が、グラフ1本。行ごとに、モデルごとの列
    （画面の線）と、いまのモデルの最新の列と、これまでの最高の列（全部のモデルの中から。画面の横線）。`peak` は、9本の
    中でいちばん高い数字（画面は、9本の縦の目盛りをこれにそろえる）。"""
    pick = lambda cell: None if key not in cell else cell[key] * TRIALS  # noqa: E731
    rows = []
    for d, _ in DORAS:
        for aim, _ in AIMS:
            lines = [m.columns(d, aim, pick) for m in board.models]
            if any(lines):
                now, _, best = compare(board, d, aim, pick)
                rows.append({"d": d, "a": aim, "lines": [points(cols) for cols in lines]})
                rows[-1]["now"] = None if now is None else round(now.mean, 3)
                rows[-1]["best"] = None if best is None else round(best.mean, 3)
    peak = max((v for row in rows for line in row["lines"] for _, v in line), default=0.0)
    return {"title": title, "peak": peak, "rows": rows}


def forms(board: Board, doras: str, aim: str) -> dict | None:
    """役の表：行＝和了・副露・役の1つずつ。行ごとに、本筋のモデルごとの列（画面の棒。古い順）と、いまのモデルの
    最新の列と、1つ前の列との差。副露は、鳴きのある確かめで測ったモデルだけ。列が1つもなければ None。"""
    main = [m for m in board.models if m.main]
    picks = [("和了", lambda c: c["win"] * TRIALS, False)]
    picks.append(("副露", lambda c: c["win"] * TRIALS - c["forms"][MENZEN] if "forms" in c else None, True))
    picks += [
        (n, (lambda c, i=i: c["forms"][i] if "forms" in c else None), False) for i, n in enumerate(solo.FORM_NAMES)
    ]
    rows = []
    for name, pick, calls_only in picks:
        segs = [[] if calls_only and m.check != board.current.check else m.columns(doras, aim, pick) for m in main]
        if name in ("和了", "副露") or any(c.mean > 0 for seg in segs for c in seg):
            last = segs[-1] if main and main[-1].current else []
            rows.append({"name": name, "segs": [points(seg) for seg in segs]})
            rows[-1]["latest"] = round(last[-1].mean, 3) if last else None
            rows[-1]["diff"] = round(last[-1].mean - last[-2].mean, 3) if len(last) > 1 else None
    if not any(seg for row in rows for seg in row["segs"]):
        return None
    return {"d": doras, "a": aim, "rows": rows}


def state(path: str, board: Board, goal: int) -> list[tuple[str, str, str]]:
    """上の段：項目と、値と、添え書き。数字をいつ出したか、今どこにいるか、あとどれだけかかるか、PC がどれだけ
    使われているか。"""
    last, checks = board.rounds[-1], board.checks
    log = path.rstrip("/") + ".log"
    errors = "—"
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            errors = str(sum(any(w in line for w in ("Traceback", "Error", "Killed", "止める")) for line in f))
    per_round = statistics.mean(r["play_seconds"] + r["fit_seconds"] for r in board.rounds[-5:])
    per_round += statistics.mean(c["play_seconds"] for c in checks[-3:]) / 5
    per_set = per_round / board.per
    idle = time.time() - os.path.getmtime(os.path.join(path, "solo_log.jsonl"))
    moving = "動いている" if idle < per_round * 2 + 120 else f"止まっている（{idle / 60:.0f}分 記録なし）"

    def when(n: int) -> str:
        return time.strftime("%m/%d %H:%M", time.localtime(time.time() + (n - board.now) * per_set)) + " ごろ"

    nxt = board.base + PERIOD * ((board.now - board.base) // PERIOD + 1)
    end = board.base + (goal - board.base) * board.per
    memory = "・".join(f"{v}GB" for v in last["memory_gb"].values())
    free = ""
    try:
        text = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10, check=False).stdout
        free = "空き " + text.strip().splitlines()[-1].split(":")[-1].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    short = max(cell[a]["short"] * TRIALS for c in checks[-5:] for cell in cells(c).values() for a, _ in AIMS)
    spread = checks[-1].get("nets", {}).get("points", {}).get("spread")
    return [
        ("数字の時刻", time.strftime("%m/%d %H:%M"), ""),
        ("いま", f"{board.now}セット", f"{moving}　エラー {errors}件"),
        ("次の区切り", f"{nxt}セット", when(nxt)),
        ("終わり", f"{end}セット", when(end)),
        ("1セット", f"{per_set:.0f}秒", ""),
        ("CPU", f"{os.getloadavg()[0]:.1f}", f"{os.cpu_count()}コア"),
        ("メモリ", free, f"学習 {memory}"),
        ("見張り", f"届かない和了 {short:.0f}回", "" if spread is None else f"値の幅 {spread:.3f}"),
    ]


def data(path: str, goal: int = 2000) -> dict:
    """学習 `path` の、画面に出す数字の全部。`goal` は、学習の `--rounds` と同じ数。"""
    board = load(path)
    tables = [forms(board, d, aim) for d, _ in DORAS for aim, _ in AIMS]
    kinds = (("和了", "win"), ("空振り", "miss"), ("条件のないリーチ", "blind_riichi"))
    return {
        "name": board.current.label,
        "state": state(path, board, goal),
        "doras": DORAS,
        "aims": AIMS,
        "period": PERIOD,
        "span": board.span,
        "edges": board.edges(),
        "models": [{"check": m.check, "main": m.main, "current": m.current} for m in board.models],
        "answer": answer(board),
        "graphs": [graph(board, title, key) for title, key in kinds],
        "forms": [table for table in tables if table],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", help="書き出す数字のファイル（省くと RUN/report.json）")
    parser.add_argument("--goal", type=int, default=2000, help="最後の巡（学習の --rounds と同じ数）")
    args = parser.parse_args(argv)
    path = args.out or os.path.join(args.run, "report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data(args.run, args.goal), f, ensure_ascii=False, separators=(",", ":"))
    print(path)


if __name__ == "__main__":
    main()
