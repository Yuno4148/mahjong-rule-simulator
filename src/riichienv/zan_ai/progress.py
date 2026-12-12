"""ザンルールの対局AIの学習の進み具合の画面に出す、数字のファイル（JSON）を作る。

画面は、隣の `progress.html` の1枚。見た目と描き方は、そちらにだけ書く。画面は、開いたときに、同じ場所の
`data.json` を読んで描く。学習が進んだら、作り直すのは数字のファイルだけ。4人打ちの画面（riichienv.ai.solo_report）
とは別のもの。

画面の役目は、学習がうまく進んでいるかを確かめること。数字が上がっているか、止まっているか、下がっているかを
一目でつかめるように、記録にある数字（半荘の数を除く）を、すべてグラフにする。
- 前の世代との打ち比べ（eval.jsonl）：評価1回ごとに、新しい世代の席1つあたりの1半荘のチップと、95%信頼区間。
- それ以外（log.jsonl）：10更新ごとの平均を、列1つにする（区切りの途中の更新は、列にしない）。列の揺れは、
  区切りの中の更新ごとの値のばらつきから出す（平均の標準誤差の1.96倍）。1つ前の列との差が、2つの列の揺れを
  合わせたものより大きければ、画面で目立たせる。
- 局ごとの数字（東1局〜南3局）は、記録に出てきた更新からの列だけ。記録が区切りの途中から始まったときは、
  最初の列は、その区切りの中で記録のある更新だけの平均になる。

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
# そろえる見出しは、中の項目どうしを、同じ目盛りで比べられるようにする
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
EXTRA_NAMES = {"entropy": "方策のばらつき（エントロピー。小さいほど、同じ選び方に偏る）"}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _finite(v: float) -> float | None:
    """評価の山が1つだと、信頼区間は出ない（NaN）。JSON に書けるように、None にする。"""
    return v if v is not None and math.isfinite(v) else None


def _columns(rows: list[dict], key: str) -> list[list[float]]:
    """10更新ごとの列：[区切りの終わりの更新, 平均, 揺れ（平均の標準誤差の1.96倍）]。"""
    last = max((r["update"] for r in rows), default=0)
    blocks: dict[int, list[float]] = {}
    for r in rows:
        v = r.get(key)
        if v is None or not math.isfinite(v):
            continue
        end = ((r["update"] - 1) // PERIOD + 1) * PERIOD
        if end <= last:
            blocks.setdefault(end, []).append(float(v))
    out = []
    for end in sorted(blocks):
        vs = blocks[end]
        mean = sum(vs) / len(vs)
        if len(vs) > 1:
            var = sum((v - mean) ** 2 for v in vs) / (len(vs) - 1)
            half = 1.96 * math.sqrt(var / len(vs))
        else:
            half = float("nan")
        out.append([end, mean, half])
    return out


def _change(cols: list[list[float]]) -> dict | None:
    """最新の列と、1つ前の列との差。差が2つの列の揺れを合わせたものより大きいか。"""
    if len(cols) < 2:
        return None
    (_, a, ha), (_, b, hb) = cols[-2], cols[-1]
    noise = math.sqrt(ha**2 + hb**2) if math.isfinite(ha) and math.isfinite(hb) else float("inf")
    return {"diff": b - a, "clear": abs(b - a) > noise}


def build(run: Path) -> dict:
    rows = _read(run / "log.jsonl")
    evals = _read(run / "eval.jsonl")
    last = rows[-1] if rows else {}
    groups = []
    for title, keys, kind, shared in GROUPS:
        items = []
        for k in keys:
            cols = _columns(rows, k)
            items.append(
                {
                    "key": k,
                    "name": NAMES.get(k) or EXTRA_NAMES[k],
                    "cols": [[e, m, h if math.isfinite(h) else None] for e, m, h in cols],
                    "change": _change(cols),
                }
            )
        groups.append({"title": title, "kind": kind, "shared": shared, "items": items})
    return {
        "name": "ザンルールの対局AI",
        "period": PERIOD,
        "last_update": last.get("update", 0),
        "games": last.get("games"),
        "evals": [
            {
                "update": e["update"],
                "against": int("".join(c for c in e["against"] if c.isdigit()) or 0),
                "mean": e["chips_per_new_seat"],
                "low": _finite(e["ci95_low"]),
                "high": _finite(e["ci95_high"]),
            }
            for e in evals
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
