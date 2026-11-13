"""保存と再開。重み・最適化の状態・設定・正規化の値・コードのコミット番号・乱数の種・進んだ回数を、
1つのファイルに保存する。途中で止めても、続きから再開できる（進行中の対局は保存しない）。

保存は、どの端末でも読める形にする：テンソルはすべて CPU に写してから保存し（`to_cpu`）、読むときは CPU に
読んでから、今の端末の場所（モデル・最適化の部品のある場所）に写す。"""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import memory
from .config import AiConfig, without_workplace
from .features import Normalizer
from .models import AiModels
from .payoff import is_multi, payoff_name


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
        return torch.device(memory.gpu_kind() or "cpu")
    return torch.device(name)


def resolve_rollout_device(cfg: AiConfig, device: torch.device | None = None) -> torch.device:
    """対局中の推論の場所。設定が "same" なら、更新の場所（`device`。なければ設定から決める）と同じ。"""
    if cfg.rollout_device in ("same", ""):
        return device if device is not None else resolve_device(cfg.device)
    return resolve_device(cfg.rollout_device)


def to_cpu(obj):
    """入れ子の dict・list・tuple の中のテンソルを、すべて CPU に写す（保存のときに使う。ほかはそのまま）。"""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def save_cpu(obj, path: str) -> None:
    """テンソルを CPU に写して、一時ファイルに書いてから置き換える（途中で止まっても、前の保存が壊れない）。"""
    tmp = path + ".tmp"
    torch.save(to_cpu(obj), tmp)
    os.replace(tmp, path)


COMMIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_commit.txt")


def archived_commit(path: str = COMMIT_FILE) -> str | None:
    """`git archive` で作ったコード一式に、export-subst（.gitattributes）が書き込んだコミット番号。なければ None。"""
    try:
        with open(path, encoding="ascii") as f:
            text = f.read().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if len(text) == 40 and all(c in "0123456789abcdef" for c in text) else None  # noqa: PLR2004


def code_commit() -> str:
    """このコードのコミット番号。git の作業ツリーなら git から（未コミットの変更があれば末尾に -dirty）。

    git を使えない場所（`git archive` で展開したコード一式。Colab など）では、展開したときに入った
    `_commit.txt`（`.gitattributes` の export-subst）から読む。どちらもだめなら "unknown"。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True)
        return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return archived_commit() or "unknown"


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
        "payoff": payoff_name(cfg.rule)
        if is_multi(cfg.game_mode)
        else None,  # 成績の式の名前と版（1局だけの対局は None）
        "state": asdict(state),
        "torch_generator": generator.get_state(),
        "numpy_rng": rng.bit_generator.state,
    }
    save_cpu(payload, path)


def prune_snapshots(folder: str, keep: int) -> list[str]:
    """番号つきの写し（ckpt_*.pt）のうち、新しい `keep` 個より古いものを消す。消したファイル名を返す。"""
    names = sorted(n for n in os.listdir(folder) if n.startswith("ckpt_") and n.endswith(".pt"))
    old = names[: max(0, len(names) - keep)] if keep > 0 else []
    for name in old:
        os.remove(os.path.join(folder, name))
    return old


def load_checkpoint(path: str) -> dict:
    """保存を読む。テンソルは CPU に読む（今の端末の場所への移しは、`restore` の load_state_dict が行う）。"""
    return torch.load(path, map_location="cpu", weights_only=False)


def build_models(cfg: AiConfig, payload: dict | None, device) -> AiModels:
    """モデルを作って `device` に置く。保存の内容（`payload`）があれば、その重みを読む。"""
    models = AiModels(cfg).to(device)
    if payload:
        models.load_state_dict(payload["models"])
    return models


def load_player(path: str, device_name: str | None = None) -> tuple[AiConfig, AiModels, Normalizer, torch.device, dict]:
    """保存を読み、(設定, 推論の場所に置いた重み, 正規化の値, 推論の場所, 保存の内容) を返す。

    設定は、作業場所の設定（保存の値）を除いたもの。`device_name` がなければ、設定の推論の場所。"""
    payload = load_checkpoint(path)
    cfg = without_workplace(payload["config"])
    device = resolve_device(device_name) if device_name else resolve_rollout_device(cfg)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    return cfg, build_models(cfg, payload, device), Normalizer.from_dict(payload["normalizer"]), device, payload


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
