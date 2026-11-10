"""対局AI（第1段階）の設定。値は JSON で保存し、コマンドの引数（--名前 値）で上書きできる。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class AiConfig:
    # --- モデルの大きさ ---
    width: int = 128  # トークンの幅
    layers: int = 3  # Transformer の層の数
    heads: int = 4  # ヘッドの数
    ff: int = 512  # 中間の幅

    # --- 対局 ---
    game_mode: str = "4p-single"  # 段階1は本体の1局だけの対局
    rule: str = "tenhou"
    n_envs: int = 64  # 同時に進める対局の数
    reward_scale: float = 4.0  # 結果（素点の増減÷1000）をこれで割って価値の目標にする（機械4人の1局の標準偏差が約4.3）

    # --- PPO ---
    seed: int = 0
    lr: float = 3e-4
    batch_decisions: int = 8192  # 終わった局から、これだけの判断が集まったら更新する
    epochs: int = 4  # 集めたデータでの更新の回数
    minibatch_turns: int = 512  # 更新1回あたりの手番（押し度を出す単位）の数
    clip: float = 0.2
    vf_coef: float = 0.5  # 価値の損失の重み
    ent_coef: float = 0.01  # 方策のエントロピーの項の重み
    max_grad_norm: float = 0.5
    gamma: float = 1.0
    lam: float = 0.95

    # --- 評価・保存 ---
    eval_every: int = 10  # 何回の更新ごとに評価するか（0なら評価しない）
    eval_games: int = 128  # 評価の対局の数（決まった山、席を回す）
    eval_seed: int = 1_000_000  # 評価の山の seed の始まり
    save_every: int = 10  # 何回の更新ごとに保存するか

    # --- 計算 ---
    device: str = "auto"  # auto / mps / cpu / cuda
    torch_threads: int = 0  # 0なら PyTorch の既定

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AiConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def load(cls, path: str) -> AiConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """設定の各項目を `--名前 値` の引数として足す。指定しなかった項目は None のまま。"""
    for f in fields(AiConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=type(f.default), default=None)


def config_from_args(args: argparse.Namespace, base: AiConfig | None = None) -> AiConfig:
    """`base`（なければ既定値）に、引数で指定された項目を上書きする。"""
    data = asdict(base or AiConfig())
    for f in fields(AiConfig):
        value = getattr(args, f.name, None)
        if value is not None:
            data[f.name] = value
    return AiConfig.from_dict(data)
