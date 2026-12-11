"""保存の道具。保存は、どの端末でも読める形にする：テンソルはすべて CPU に写してから保存する。"""

from __future__ import annotations

import os

import torch

from . import memory


def resolve_device(name: str) -> torch.device:
    """設定の計算する場所（auto / mps / cpu / cuda）から、実際の場所を決める。"""
    if name == "auto":
        return torch.device(memory.gpu_kind() or "cpu")
    return torch.device(name)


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
