"""ザンルールの対局AIの設定。値は JSON で保存し、コマンドの引数（--名前 値）で上書きできる。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields


@dataclass
class ZanConfig:
    # --- モデルの大きさ（四人打ちの今のモデルと同じから始める） ---
    width: int = 128
    layers: int = 3
    heads: int = 4
    ff: int = 512

    # --- 対局（ザンルールは半荘戦だけ） ---
    game_mode: str = "3p-red-half"
    rule: str = "zan"
    n_envs: int = 32  # 同時に進める対局の数
    workers: int = 0  # 入力の計算と卓を進める処理を並列にする数（0 なら、使えるコアの全部）

    # --- 報酬の尺度：価値の目標は、チップをこれで割った値 ---
    bonus_scale: float = 2.0  # 祝儀・飛び賞のチップ
    settle_scale: float = 10.0  # 精算のチップ

    # --- PPO ---
    seed: int = 0
    lr: float = 1e-4
    batch_decisions: int = 8192  # この回に集める、最新の重みの席の判断の数（入力は1判断あたり約65KB）
    epochs: int = 2
    minibatch: int = 1024
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02  # 方策の動いた量がこれを超えたら、その回の更新をやめる（0なら使わない）
    lam: float = 0.95

    # --- 相手（自分と同じモデル。過去の世代を混ぜる） ---
    p_latest: float = 0.5  # 各席が最新の重みになる確率（1卓に1席は必ず最新）
    gen_every: int = 10  # 何回の更新ごとに世代を残すか
    keep_generations: int = 20  # 残す世代の数（新しい方から）

    # --- 評価（前の世代との打ち比べ） ---
    eval_every: int = 10
    eval_walls: int = 64  # 山の数。1つの山を、2つの打ち方 × 3通りの順送りで6半荘打つ
    eval_seed: int = 1_000_000_000_000

    # --- 保存 ---
    save_every: int = 1  # 毎回保存する（途中で止まっても、記録の行と重みの更新の番号がずれない）
    device: str = "auto"  # auto・cpu・cuda・mps

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> ZanConfig:
        data = json.loads(text)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for f in fields(ZanConfig):
        parser.add_argument("--" + f.name, type=type(f.default), default=None)


def apply_arguments(cfg: ZanConfig, args: argparse.Namespace) -> ZanConfig:
    for f in fields(ZanConfig):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg
