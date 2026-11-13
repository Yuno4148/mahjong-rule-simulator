"""席の決め方（設計メモ版160）。学習・評価・目標の判定・予測のデータ集めは、どれもこの関数1つで席を決める。

4席それぞれが、次のどれかになる。
- `LATEST`：最新の重みで打つ席（判断は学習のデータになる）
- 世代の番号（int。残した世代の更新の番号）：過去の世代の重みで打つ席（判断は学習のデータにしない）
- `MACHINE`：全ツッパの機械（本体の `zentsuppa_action`）

PyTorch には依存しない。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LATEST = "latest"
MACHINE = "machine"
SeatKind = str | int  # LATEST・MACHINE・世代の番号


@dataclass
class SeatContext:
    """今の更新の番号と、その更新で使う世代の組。学習では、更新の始めに `Trainer` が入れ替える。

    対局は更新をまたぐ（東風戦・半荘戦は局の区切りで止めて次の更新に回す）ので、席は局の始まりのときの値で決める。
    """

    update: int = 0
    gens: tuple[int, ...] = ()


def decide_seats(
    cfg,
    learner: int,
    game_index: int,
    kyoku_no: int,
    update: int = 0,
    gens: tuple[int, ...] = (),
    mixed: bool = True,
) -> tuple[SeatKind, ...]:
    """局の始まりの、4席の決め方（絶対の席の順）。

    - `mixed=False`（評価・目標の判定）：`learner` の席が最新、残りの3席は機械。
    - `mixed=True`（学習・予測のデータ集め）：`learner`（対局の番号を4で割った余りの席）は必ず最新。残りの3席は、
      確率 `cfg.latest_prob` で最新、そうでなければ `gens`（その更新の世代）から一様に選ぶ。`gens` が空なら、
      4席とも最新。

    決まり方は、設定の seed・更新の番号・対局の番号・局の番号だけで決まる（再開しても同じになる）。
    """
    if not mixed:
        return tuple(LATEST if s == learner else MACHINE for s in range(4))
    rng = np.random.default_rng([cfg.seed, update, game_index, kyoku_no])
    kinds: list[SeatKind] = [LATEST] * 4
    for seat in range(4):
        draw = rng.random()
        pick = int(rng.integers(max(len(gens), 1)))  # 席ごとに必ず同じ数だけ引く（世代の有無で引き方が変わらない）
        if seat != learner and gens and draw >= cfg.latest_prob:
            kinds[seat] = gens[pick]
    return tuple(kinds)


def decide_record_seats(cfg, learner: int, game_index: int) -> tuple[SeatKind, ...]:
    """牌譜を作る対局の卓の構成（対局の間は変えない。`rec_seed` と対局の番号だけで決まる）。`learner` は必ず最新。

    確率 `rec_solo_ratio` で、残りの3席は機械。そうでなければ、残りの3席がそれぞれ確率 `rec_machine_prob` で機械。
    """
    rng = np.random.default_rng([cfg.rec_seed, game_index])
    solo = rng.random() < cfg.rec_solo_ratio
    draws = rng.random(4)
    return tuple(LATEST if s == learner or not (solo or draws[s] < cfg.rec_machine_prob) else MACHINE for s in range(4))
