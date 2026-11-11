"""学習のデータ集めの見張り（設計メモ版160）：更新に入った `Segment`（局と席ごと）を集計して、log.jsonl の値にする。

PyTorch には依存しない。集計するのは、最新の重みで打った席（学習のデータになった席）だけ。

- `kyokus`：更新に入った局の数。`seats`：記録した席の数（局と席の組。判断の目安の 8,192 個は、この全席の合計で数える）
- `draw_rate`：流局率（局ごと。途中流局を含む）。`zero_rate`：結果が0の局（素点の増減が0）の、席ごとの割合
- `win_rate`・`tenpai_rate`・`deal_in_rate`・`riichi_rate`：1席・1局あたりの率。
  `calls_per_seat`：1席・1局あたりの鳴きの回数
- `delta_latest`・`delta_gen`：混ざった卓（過去の世代の席がある局）での、最新の席・過去の世代の席の
  素点の増減÷1000の平均。
  4席が最新の卓では、素点の増減の平均はほぼ0になり強さの目安にならないので、混ざった卓だけで分けて見る。
  混ざった卓がなければ None
- `outcome_mse`・`outcome_nmse`：（段階2）対局の最初の局の予測と、実際の最終的なポイントの差の二乗の平均（nmse は
  `outcome_scale` の2乗で割った値。予測のモデルを作ったときの検証の損失と比べる）。終わった対局がなければ None
"""

from __future__ import annotations

from collections.abc import Sequence

from .game import Segment

ZERO_EPS = 1e-9


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_segments(segments: Sequence[Segment], outcome_scale: float = 20.0) -> dict:
    """更新に入った `Segment` の集計。空なら、数は 0・率は None。"""
    n = len(segments)
    kyokus: dict[tuple[int, int], bool] = {}  # (対局の山, 局の通し番号) → 流局したか
    for s in segments:
        kyokus[(s.seed, s.kyoku)] = s.drawn
    mixed = [s for s in segments if s.mixed]
    gen = [d for s in mixed for d in s.others]
    errs = [s.outcome_err2 for s in segments if s.outcome_err2 is not None]
    mse = _mean(errs)

    def rate(values: list[float]) -> float | None:
        return _mean(values)

    return {
        "kyokus": len(kyokus),
        "seats": n,
        "draw_rate": rate([float(d) for d in kyokus.values()]),
        "zero_rate": rate([float(abs(s.score_delta) < ZERO_EPS) for s in segments]),
        "win_rate": rate([float(s.win) for s in segments]),
        "tenpai_rate": rate([float(s.tenpai) for s in segments]),
        "deal_in_rate": rate([float(s.deal_in) for s in segments]),
        "riichi_rate": rate([float(s.riichi) for s in segments]),
        "calls_per_seat": rate([float(s.calls) for s in segments]),
        "mixed_seats": len(mixed),
        "gen_seats": len(gen),
        "delta_latest": _mean([s.score_delta for s in mixed]),
        "delta_gen": _mean(gen),
        "outcome_games": len(errs),
        "outcome_mse": mse,
        "outcome_nmse": None if mse is None else mse / outcome_scale**2,
    }
