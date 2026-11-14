"""押し引きの決定を、人が読める言葉と点数に直して見せる（学習には使わない）。

押し引きを決めるモデルの出力は、番号である（取りに行くもの 0〜2、相手ごとの放銃の許容の段、高打点の下限の段）。
段の番号は、同じ番号でも、相手が親か子か、局の本場・供託で、点数が違う。ここでは、その場面の「結果ごとの表」
（条件計算機の一覧）の点数に当てて、言葉にする。

- 取りに行くもの：0＝アガリ、1＝テンパイ、2＝失点しないこと。名前は、番号に付けた呼び名である。その番号を
  選んだときに実際にどう打つかは、学習の結果で決まる（確かめは、learn.py の `probe` と、下の表示）。
- 放銃の許容（相手ごと）：段 L は「その相手に、段 L 以上の点数を放銃しない」。0 は「絶対に打たない」、段の数
  以上は「何点でも打ってよい」。
- 高打点の下限：段 f は「アガリは、段 f 以上の点数」。0 は「何点でもよい」。

    python -m riichienv.ai.explain --run RUN [--games 1] [--seed 0] [--greedy] [--max-scenes 200]

RUN の最新の打ち手（brain.pt）どうしで対局を打ち、4席それぞれの判断の場面ごとに、決定と、選んだ行動を1行で出す。
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from . import nets
from . import play as pl
from .analysis import load_analysis
from .checkpoint import resolve_device
from .inputs import N_CAND_KINDS
from .reads import load_brain
from .seating import LATEST

GOAL_NAMES = ("アガリ", "テンパイ", "失点しないこと")
SEAT_NAMES = ("下家", "対面", "上家")
KIND_NAMES = (
    "切る",
    "リーチして切る",
    "暗槓",
    "加槓",
    "九種九牌で流す",
    "見送る",
    "チーして切る",
    "ポンして切る",
    "大明槓",
    "ツモでアガる",
    "ロンでアガる",
)
TILE_NAMES = (
    [f"{n}m" for n in range(1, 10)]
    + [f"{n}p" for n in range(1, 10)]
    + [f"{n}s" for n in range(1, 10)]
    + ["東", "南", "西", "北", "白", "發", "中"]
)


def _rows(groups: np.ndarray, g: int) -> np.ndarray:
    """結果ごとの表のまとまり `g` の、自分の点数の動き（点。段の順）。"""
    n = round(float(groups[g, -1]) * nets.GROUP_ROWS)
    rows = groups[g, :-1].reshape(nets.GROUP_ROWS, nets.ROW_DIM)[:n]
    return np.round(rows[:, 6].astype(np.float64) * 10000).astype(int)


def tolerance_text(groups: np.ndarray, opponent: int, level: int) -> str:
    """相手 `opponent`（1＝下家、2＝対面、3＝上家）への放銃の許容の段 `level` を、言葉にする。"""
    lost = -_rows(groups, opponent * 4 + 0)  # その相手が、自分からロンしたときに、自分が失う点数
    if level <= 0:
        return "絶対に打たない"
    if level >= len(lost):
        return "何点でも打ってよい"
    return f"{lost[level]:,}点以上は打たない"


def floor_text(groups: np.ndarray, level: int) -> str:
    """高打点の下限の段 `level` を、言葉にする（点数は、下家からロンしたときに自分が得る点数）。"""
    gain = _rows(groups, 0 * 4 + 1)
    if level <= 0:
        return "何点でもよい"
    if level >= len(gain):
        return "いちばん高い点数より上（どのアガリも届かない）"
    return f"{gain[level]:,}点以上"


def decision_text(groups: np.ndarray, choice) -> str:
    """押し引きの決定（`agent.Choice`）を、1行の言葉にする。"""
    tol = "、".join(f"{SEAT_NAMES[o - 1]}には{tolerance_text(groups, o, int(choice.tol[o - 1]))}" for o in (1, 2, 3))
    return (
        f"取りに行くもの：{GOAL_NAMES[choice.goal]}／放銃の許容：{tol}／"
        f"高打点の下限：{floor_text(groups, int(choice.floor))}"
    )


def action_text(scene, index: int) -> str:
    """場面 `scene` の候補 `index` を、言葉にする。"""
    cand = scene.cand[index].astype(np.float32)
    kind = int(np.argmax(cand[nets.CAND_KIND : nets.CAND_KIND + N_CAND_KINDS]))
    tiles = cand[nets.CAND_DISCARD : nets.CAND_DISCARD + 34]
    tile = f"（{TILE_NAMES[int(np.argmax(tiles))]}）" if tiles.max() > 0.5 else ""
    return KIND_NAMES[kind] + tile


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--greedy", action="store_true", help="いちばん確率の高いものを選ぶ（既定は確率どおり）")
    parser.add_argument("--max-scenes", type=int, default=200)
    parser.add_argument("--rule", default="tenhou")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    brain = load_brain(os.path.join(args.run, "brain.pt"), device)
    analysis, _ = load_analysis(os.path.join(args.run, "analysis.pt"), device)
    kinds = (LATEST,) * 4
    specs = [
        pl.TableSpec(9_000_000_000_000 + args.seed + i, "4p-east", i % 4, lambda _k: kinds) for i in range(args.games)
    ]
    shown = 0

    def show(seg: pl.Segment) -> None:
        nonlocal shown
        for n, st in enumerate(seg.steps):
            if shown >= args.max_scenes:
                return
            shown += 1
            c = st.choice
            print(
                f"[対局 {seg.seed % 1000} 席 {seg.seat} 場面 {n}] {decision_text(st.groups, c)} → "
                f"{action_text(st.scene, c.action)}（確率 {np.exp(c.logp_action):.2f}）"
            )

    pl.play(
        specs, {LATEST: brain}, analysis, args.rule, device, min(args.games, 8), greedy=args.greedy, on_segment=show
    )


if __name__ == "__main__":
    main()
