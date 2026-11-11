"""対局AIのテスト（tests/test_ai_*.py）の共通の準備。各ファイルが `from .conftest import ...` で読み込む。

PyTorch・numpy が入っていない環境でも、ほかのテストの収集は通る（対局AIのテストは、先に importorskip で飛ばす）。
"""

from __future__ import annotations

import json
import os

try:
    import torch

    from riichienv.ai.config import AiConfig
    from riichienv.ai.features import Normalizer
    from riichienv.ai.models import AiModels
    from riichienv.ai.outcome import OutcomeModel, save_outcome
except ImportError:  # PyTorch・numpy が入っていない
    AiConfig = Normalizer = None

# 小さい設定。値がファイルごとに違うところは、`cfg_of(**kw)` の引数で渡す。
SMALL = dict(
    width=32,
    layers=1,
    heads=2,
    ff=64,
    n_envs=8,
    minibatch_turns=64,
    epochs=1,
    batch_decisions=400,
    eval_every=0,
    save_every=1000,
    snapshot_every=0,
    outcome_hidden=16,
    outcome_layers=2,
)
NORM = Normalizer(riichi_sticks=1.0, honba=1.0, score=10000.0) if Normalizer else None


def cfg_of(**kw) -> AiConfig:
    return AiConfig(**{**SMALL, **kw})


def prepare(folder, cfg: AiConfig | None = None, mixed: bool = False) -> str:
    """学習のフォルダに、正規化の値（と、`mixed` なら予測のモデル）を置く。"""
    os.makedirs(folder, exist_ok=True)
    NORM.save(os.path.join(folder, "normalization.json"))
    if mixed:
        torch.manual_seed(0)
        save_outcome(os.path.join(folder, "outcome.pt"), OutcomeModel.from_config(cfg), cfg, NORM)
    return str(folder)


def read_log(folder, name="log.jsonl"):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def small_models(cfg: AiConfig | None = None):
    torch.manual_seed(0)
    return AiModels(cfg or cfg_of())


def seeded_run(folder, cfg: AiConfig, updates: int, mixed: bool = False) -> str:
    """学習を回さずに、更新 `updates` 回まで進んだ保存と、世代 1〜`updates` を置く。"""
    from riichienv.ai import generations, train

    run = prepare(folder, cfg, mixed)
    trainer = train.Trainer(cfg, run, False, None, lambda *_: None)
    trainer.state.updates = updates
    for n in range(1, updates + 1):
        generations.save_generation(run, trainer.models, n, cfg)
    trainer.save()
    return run


def fake_update(monkeypatch, **fields) -> None:
    """`Trainer.update_once` を偽物にする（対局も PPO も打たず、更新を1つ進め、log.jsonl に1行書いて返す）。"""
    from riichienv.ai import train

    def update_once(self, stop):
        self.state.updates += 1
        record = {"update": self.state.updates, "alerts": [], **fields}
        train._append(self.log_path, record)
        self.log(f"更新{self.state.updates}")
        return record

    monkeypatch.setattr(train.Trainer, "update_once", update_once)
