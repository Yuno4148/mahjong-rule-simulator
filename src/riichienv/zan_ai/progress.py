"""ザンルールの対局AIの学習の進み具合の画面に出す、数字のファイル（JSON）を作る。

画面は、隣の `progress.html` の1枚。見た目と描き方は、そちらにだけ書く。画面は、開いたときに、同じ場所の
`data.json` を読んで描く。学習が進んだら、作り直すのは数字のファイルだけ。4人打ちの画面（riichienv.ai.solo_report）
とは別のもの。

画面の役目は、学習がうまく進んでいるかを確かめること。数字が上がっているか、止まっているか、下がっているかを、
説明を読まずに一目でつかめるように、記録にある数字（半荘の数を除く）を、すべて線と点のグラフにする。
- 前の世代とのチップの差（eval.jsonl）：評価1回ごとに、新しい世代の席1つあたりの1半荘のチップ。
- それ以外（log.jsonl）：10更新ごとの平均を、点1つにする。区切りの10更新のどれかにその数字の記録がなければ
  （区切りの途中で終わっている・区切りの途中から記録を始めた）、その区切りは点にしない。

使い方：
  python -m riichienv.zan_ai.progress --run RUN --out data.json   # 省くと RUN/data.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .stats import NAMES, ROUND_NAMES

PERIOD = 10  # 平均にする区切り（更新の数）

# (見出し, 項目, 数字の種類, 縦の目盛りをそろえるか)。種類：rate＝割合（画面では%）、num＝そのままの数。
# そろえる見出しは、中の項目どうしを、同じ目盛りで比べられるようにする（着順・局ごとの数字など）
GROUPS = [
    ("1半荘あたりのチップ", ["chips", "settle_chips"], "num", True),
    (
        "祝儀のチップ（1半荘あたり）",
        ["ippatsu_chips", "ura_chips", "pocchi_chips", "yakuman_chips", "flowers4_chips", "tobi_chips"],
        "num",
        False,
    ),
    ("着順", ["rank1", "rank2", "rank3"], "rate", True),
    ("持ち点とトビ", ["score", "tobi"], "num", False),
    ("局の結果（1局あたり）", ["win", "deal_in", "riichi", "open_riichi", "call"], "rate", False),
    ("流局時のテンパイ率", ["tenpai_declared", "tenpai_actual"], "rate", True),
    ("祝儀の回数（1半荘あたり）", ["ippatsu_n", "ura_n", "pocchi_n", "yakuman_n", "flowers4_n"], "num", False),
    ("局ごとの副露率", [f"call_r{r}" for r in range(len(ROUND_NAMES))], "rate", True),
    ("局ごとのアガリ率", [f"win_r{r}" for r in range(len(ROUND_NAMES))], "rate", True),
    ("方策のばらつき", ["entropy"], "num", False),
]
# 画面での名前。記録の名前（stats.NAMES）のうち、括弧の中が文になっているものは、画面では短くする
PAGE_NAMES = {
    "entropy": "方策のばらつき（エントロピー）",
    "call": "副露率（1局あたり）",
    "yakuman_n": "役満の回数（1半荘あたり）",
}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _latest(rows: list[dict]) -> dict[int, dict]:
    """更新ごとに、最後の行。止めて再開すると、同じ更新が2回記録されることがある（後の行が、再開後のもの）。"""
    return {r["update"]: r for r in rows}


def _columns(by_update: dict[int, dict], key: str) -> list[list[float]]:
    """10更新ごとの点：[区切りの終わりの更新, 平均]。区切りの10更新すべてに記録のあるものだけ。"""
    blocks: dict[int, list[float]] = {}
    for u, r in by_update.items():
        v = r.get(key)
        if v is None or not math.isfinite(v):
            continue
        blocks.setdefault(((u - 1) // PERIOD + 1) * PERIOD, []).append(float(v))
    return [[end, sum(vs) / len(vs)] for end, vs in sorted(blocks.items()) if len(vs) == PERIOD]


def build(run: Path) -> dict:
    by_update = _latest(_read(run / "log.jsonl"))
    evals = _latest(_read(run / "eval.jsonl"))
    groups = []
    for title, keys, kind, shared in GROUPS:
        items = []
        for k in keys:
            items.append({"key": k, "name": PAGE_NAMES.get(k) or NAMES[k], "cols": _columns(by_update, k)})
        groups.append({"title": title, "kind": kind, "shared": shared, "items": items})
    return {
        "name": "ザンルールの対局AI",
        "last_update": max(by_update, default=0),
        "evals": [
            [u, e["chips_per_new_seat"]] for u, e in sorted(evals.items()) if math.isfinite(e["chips_per_new_seat"])
        ],
        "groups": groups,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", help="書き出す数字のファイル（省くと RUN/data.json）")
    args = ap.parse_args(argv)
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "data.json"
    out.write_text(json.dumps(build(run), ensure_ascii=False, allow_nan=False))
    print(f"書いた：{out}")


if __name__ == "__main__":
    main()
