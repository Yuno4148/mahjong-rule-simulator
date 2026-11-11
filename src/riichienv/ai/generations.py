"""過去の世代の重み（設計メモ版160）。学習の相手に、最新の重みと過去の世代の重みを混ぜるための保存と読み込み。

RUN/generations/gen_<更新の番号8桁>.pt に、重みだけを残す（`save_cpu`。どの端末でも読める形）。

- 残すとき：`gen_every` 回の更新ごとに、更新を終えた重みを残す。残すのは、新しい `gens_recent` 個と、それより古い
  もののうち更新の番号が `gen_old_every` の倍数のもの最大 `gens_old` 個（新しい方から）。
- 使うとき：更新の番号 u の更新の始めに、更新の番号が u 未満の世代（残したばかりの世代は次の更新から）から
  `gens_per_update` 個を、一様に（重ならずに）選ぶ。その更新の間は変えない。選び方は、設定の seed と u だけで決まる。
  でたらめな重みの世代0は残さない。
- 再開するとき：保存の更新の番号より新しい世代は消す（続けて回したときと同じ世代だけを使うため）。
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable

import numpy as np
import torch

from .checkpoint import save_cpu
from .models import AiModels

GEN_DIR = "generations"
_NAME = re.compile(r"^gen_(\d{8})\.pt$")
PICK_SALT = 7_919  # 世代を選ぶ乱数を、席の乱数などと分けるための数


def gen_dir(run: str) -> str:
    return os.path.join(run, GEN_DIR)


def gen_path(run: str, update: int) -> str:
    return os.path.join(gen_dir(run), f"gen_{update:08d}.pt")


def list_generations(run: str) -> list[int]:
    """残してある世代の、更新の番号（小さい順）。"""
    folder = gen_dir(run)
    if not os.path.isdir(folder):
        return []
    return sorted(int(m.group(1)) for n in os.listdir(folder) if (m := _NAME.match(n)))


def keep_set(updates: list[int], cfg) -> set[int]:
    """残す世代：新しい `gens_recent` 個と、それより古いもののうち `gen_old_every` の倍数の最大 `gens_old` 個。"""
    ups = sorted(set(updates))
    recent = ups[-cfg.gens_recent :] if cfg.gens_recent > 0 else []
    older = [u for u in ups if u not in set(recent) and cfg.gen_old_every > 0 and u % cfg.gen_old_every == 0]
    old = older[-cfg.gens_old :] if cfg.gens_old > 0 else []
    return set(recent) | set(old)


def save_generation(run: str, models: AiModels, update: int, cfg) -> list[int]:
    """更新 `update` を終えた重みを世代として残し、残す決まりから外れたものを消す。消した世代の番号を返す。"""
    if update <= 0:
        return []  # でたらめな重みの世代0は残さない
    os.makedirs(gen_dir(run), exist_ok=True)
    save_cpu({"models": models.state_dict(), "update": update}, gen_path(run, update))
    have = list_generations(run)
    keep = keep_set(have, cfg)
    removed = [u for u in have if u not in keep]
    for u in removed:
        os.remove(gen_path(run, u))
    return removed


def drop_generations_after(run: str, update: int) -> list[int]:
    """更新の番号が `update` より後の世代を消す（再開のとき、保存より新しい世代を使わないため）。"""
    gone = [u for u in list_generations(run) if u > update]
    for u in gone:
        os.remove(gen_path(run, u))
    return gone


def pick_generations(cfg, update: int, available: list[int]) -> tuple[int, ...]:
    """更新の番号 `update` の更新で使う世代：`available` のうち更新の番号が `update` 未満のものから、一様に選ぶ。"""
    usable = sorted(u for u in available if u < update)
    n = min(cfg.gens_per_update, len(usable))
    if n <= 0:
        return ()
    rng = np.random.default_rng([cfg.seed, update, PICK_SALT])
    return tuple(sorted(usable[i] for i in rng.choice(len(usable), size=n, replace=False)))


class GenerationPool:
    """更新ごとに選んだ世代の重みを、推論の場所に置く。モデルの入れ物は `gens_per_update` 個を使い回す。"""

    def __init__(self, run: str, make_models: Callable[[], AiModels], size: int):
        self.run = run
        self.make_models = make_models
        self.slots: list[tuple[int | None, AiModels]] = [(None, make_models()) for _ in range(max(size, 0))]

    def load(self, chosen: tuple[int, ...]) -> dict[int, AiModels]:
        """選んだ世代（更新の番号）の重みを読み、{更新の番号: モデル} を返す。すでに読んであるものは読み直さない。"""
        have = {gid: models for gid, models in self.slots if gid is not None}
        free = [models for gid, models in self.slots if gid is None or gid not in chosen]
        out: dict[int, AiModels] = {}
        for gid in chosen:
            if gid in have:
                out[gid] = have[gid]
                continue
            models = free.pop()
            payload = torch.load(gen_path(self.run, gid), map_location="cpu", weights_only=False)
            models.load_state_dict(payload["models"])
            models.eval()
            out[gid] = models
        by_model = {id(m): gid for gid, m in out.items()}
        self.slots = [(by_model.get(id(m)), m) for _, m in self.slots]
        return out


def select_generations(
    run: str, cfg, update: int, pool: GenerationPool | None = None, make_models: Callable[[], AiModels] | None = None
) -> tuple[tuple[int, ...], dict[int, AiModels]]:
    """更新 `update` で使う世代を、残してあるものから選び（更新の番号と seed だけで決まる）、重みを読む。

    (選んだ世代の番号, {番号: モデル}) を返す。`pool` がなければ、選んだ数の枠を `make_models` で作る。"""
    chosen = pick_generations(cfg, update, list_generations(run))
    pool = pool or GenerationPool(run, make_models, len(chosen))
    return chosen, pool.load(chosen)
