"""保存と再開。重み・最適化の状態・設定・正規化の値・コードのコミット番号・乱数の種・進んだ回数を、
1つのファイルに保存する。途中で止めても、続きから再開できる（進行中の対局は保存しない）。"""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .config import AiConfig
from .features import Normalizer
from .models import AiModels


@dataclass
class TrainState:
    updates: int = 0  # PPO の更新の回数
    games_started: int = 0  # 始めた対局の数（次の対局の番号）
    games: int = 0  # 学習に使った（終わった）対局の数
    decisions: int = 0  # 学習に使った判断の数
    elapsed: float = 0.0  # 学習にかけた秒数（再開をまたいだ合計）


def resolve_device(name: str) -> torch.device:
    """設定の計算する場所（auto / mps / cpu / cuda）から、実際の場所を決める。"""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def resolve_rollout_device(cfg: AiConfig, device: torch.device | None = None) -> torch.device:
    """対局中の推論の場所。設定が "same" なら、更新の場所（`device`。なければ設定から決める）と同じ。"""
    if cfg.rollout_device in ("same", ""):
        return device if device is not None else resolve_device(cfg.device)
    return resolve_device(cfg.rollout_device)


def code_commit() -> str:
    """このコードのコミット番号（作業ツリーに未コミットの変更があれば末尾に -dirty）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True)
        return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_checkpoint(
    path: str,
    models: AiModels,
    optimizer: torch.optim.Optimizer,
    cfg: AiConfig,
    normalizer: Normalizer,
    state: TrainState,
    generator: torch.Generator,
    rng: np.random.Generator,
) -> None:
    payload = {
        "models": models.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(cfg),
        "normalizer": asdict(normalizer),
        "commit": code_commit(),
        "state": asdict(state),
        "torch_generator": generator.get_state(),
        "numpy_rng": rng.bit_generator.state,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def prune_snapshots(folder: str, keep: int) -> list[str]:
    """番号つきの写し（ckpt_*.pt）のうち、新しい `keep` 個より古いものを消す。消したファイル名を返す。"""
    names = sorted(n for n in os.listdir(folder) if n.startswith("ckpt_") and n.endswith(".pt"))
    old = names[: max(0, len(names) - keep)] if keep > 0 else []
    for name in old:
        os.remove(os.path.join(folder, name))
    return old


def load_checkpoint(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def restore(
    payload: dict,
    models: AiModels,
    optimizer: torch.optim.Optimizer | None,
    generator: torch.Generator | None,
    rng: np.random.Generator | None,
) -> TrainState:
    """保存した内容を、作り直したモデルなどに戻す。None のものは戻さない。"""
    models.load_state_dict(payload["models"])
    if optimizer is not None:
        saved_groups = len(payload["optimizer"]["param_groups"])
        if saved_groups != len(optimizer.param_groups):
            raise SystemExit(
                f"この保存は古い形（最適化の部品が {saved_groups} 組）で、今のコード"
                f"（{len(optimizer.param_groups)} 組："
                "押し度の枝だけ学習率を下げる）では再開できない。まだ本番の学習はしていないので、"
                "古い保存からの再開には対応していない。新しく学習を始める（--resume なしで、別のフォルダに）"
            )
        optimizer.load_state_dict(payload["optimizer"])
    if generator is not None:
        generator.set_state(payload["torch_generator"])
    if rng is not None:
        rng.bit_generator.state = payload["numpy_rng"]
    return TrainState(**payload["state"])
