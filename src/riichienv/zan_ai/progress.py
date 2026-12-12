"""ザンルールの対局AIの学習の進み具合の画面に出す、数字のファイル（JSON）を作る。

画面は、隣の `progress.html` の1枚。見た目と描き方は、そちらにだけ書く。画面は、開いたときに、同じ場所の
`data.json` を読んで描く。学習が進んだら、作り直すのは数字のファイルだけ。4人打ちの画面（riichienv.ai.solo_report）
とは別のもの。

画面の役目は、学習がうまく進んでいるかを確かめること。数字が上がっているか、止まっているか、下がっているかを、
説明を読まずに一目でつかめるように、評価の記録（eval.jsonl。前の世代との打ち比べでの、新しい世代の席の成績）を、
線と点のグラフにする。学習の対局の記録（log.jsonl）は、成績には使わない（相手に過去の世代が混ざり、打ち方に確率での
選び方が入るので）。log.jsonl から読むのは、いまの更新の回数だけ。
見出し1つが、グラフ1つ。見出しの中の項目ごとに、線を1本ずつ重ねる（だから、1つの見出しには同じ単位の項目だけを入れる）。
点は、評価1回につき1つ。その数字の記録がない評価（成績を記録する前の評価）は、点にしない。
半荘の数と、役満・華牌4枚のチップは、グラフにしない。

使い方：
  python -m riichienv.zan_ai.progress --run RUN --out data.json   # 省くと RUN/data.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .stats import ROUND_NAMES

# (見出し, [(項目, 画面での名前)], 数字の種類)。見出し1つが、グラフ1つ。項目は、線の色を分けられる6つまで。
# 種類：rate＝割合（画面では%）、num＝そのままの数。
# 画面での名前は、見出しと重ならない短いものにする（項目が1つの見出しでは、名前は画面に出さない）。
# 見出しに「1000半荘あたり」とあるものは、値を1000倍する。
# 役満と華牌4枚のチップは、1回あたりの枚数がルールで決まっていて回数のグラフと同じ形になるので、載せない。
GROUPS = [
    # 合計は、打ち比べの平均チップ（成績を記録する前の評価にもある。成績の chips と同じ値）
    ("1半荘あたりのチップ", [("chips_per_new_seat", "合計"), ("settle_chips", "精算")], "num"),
    (
        "祝儀のチップ（1半荘あたり）",
        [
            ("ippatsu_chips", "一発"),
            ("ura_chips", "裏ドラ"),
            ("pocchi_chips", "白ポッチ"),
            ("tobi_chips", "飛び賞"),
        ],
        "num",
    ),
    ("着順", [("rank1", "1着"), ("rank2", "2着"), ("rank3", "3着")], "rate"),
    ("最終持ち点（1半荘あたり）", [("score", "最終持ち点")], "num"),
    ("トビの回数（1半荘あたり）", [("tobi", "トビの回数")], "num"),
    (
        "局の結果（1局あたり）",
        [
            ("win", "アガリ率"),
            ("deal_in", "放銃率"),
            ("riichi", "リーチ率"),
            ("open_riichi", "オープンリーチ率"),
            ("call", "副露率"),
            ("tenpai", "テンパイ率"),
        ],
        "rate",
    ),
    (
        "祝儀の回数（1半荘あたり）",
        [
            ("ippatsu_n", "一発"),
            ("ura_n", "裏ドラの枚数"),
            ("pocchi_n", "白ポッチ"),
        ],
        "num",
    ),
    ("役満と華牌4枚（1000半荘あたりの回数）", [("yakuman_n", "役満"), ("flowers4_n", "華牌4枚")], "num"),
    ("局ごとの副露率", [(f"call_r{r}", n) for r, n in enumerate(ROUND_NAMES)], "rate"),
    ("局ごとのアガリ率", [(f"win_r{r}", n) for r, n in enumerate(ROUND_NAMES)], "rate"),
]


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _latest(rows: list[dict]) -> dict[int, dict]:
    """更新ごとに、最後の行。止めて再開すると、同じ更新が2回記録されることがある（後の行が、再開後のもの）。"""
    return {r["update"]: r for r in rows}


def _points(evals: dict[int, dict], key: str, scale: float) -> list[list[float]]:
    """評価1回ごとの点：[更新, 値]。その数字の記録がある評価だけ。"""
    out = []
    for u, e in sorted(evals.items()):
        v = e.get(key)
        if v is not None and math.isfinite(v):
            out.append([u, v * scale])
    return out


def build(run: Path) -> dict:
    evals = _latest(_read(run / "eval.jsonl"))
    groups = []
    for title, keys, kind in GROUPS:
        scale = 1000 if "1000半荘あたり" in title else 1
        items = [{"key": k, "name": name, "cols": _points(evals, k, scale)} for k, name in keys]
        groups.append({"title": title, "kind": kind, "items": items})
    return {
        "name": "ザンルールの対局AI",
        "last_update": max([*_latest(_read(run / "log.jsonl")), *evals], default=0),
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
