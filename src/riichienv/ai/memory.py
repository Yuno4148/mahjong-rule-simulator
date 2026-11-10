"""メモリの見張り。プロセスの使用量（RSS）と、MPS（Mac の GPU）の確保量を測る。

M1 の Mac mini（メモリ8GB）は、OS とメモリを分け合う。何日も回してもメモリが増え続けないように、
更新ごとに測って記録し、上限（設定の `max_memory_gb`）を超えたら保存して止める。
"""

from __future__ import annotations

import os

import torch

try:
    import psutil
except ImportError:  # psutil がなければ、Linux の /proc から読む
    psutil = None

GB = 1024**3


def rss_gb() -> float:
    """このプロセスのメモリの使用量（GB）。"""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / GB
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / GB
    except OSError:
        return 0.0


def mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def mps_memory_gb() -> tuple[float, float]:
    """(MPS で確保しているテンソルの量, ドライバが確保している量) を GB で返す。MPS がなければ (0, 0)。"""
    if not mps_available():
        return 0.0, 0.0
    return torch.mps.current_allocated_memory() / GB, torch.mps.driver_allocated_memory() / GB


def uses_mps(*devices) -> bool:
    return any(torch.device(d).type == "mps" for d in devices)


def empty_mps_cache() -> None:
    if mps_available():
        torch.mps.empty_cache()


def usage(*devices) -> dict:
    """記録に入れる値：`rss_gb` と、MPS を使うときだけ `mps_allocated_gb`・`mps_driver_gb`。"""
    out = {"rss_gb": round(rss_gb(), 4)}
    if uses_mps(*devices):
        allocated, driver = mps_memory_gb()
        out["mps_allocated_gb"] = round(allocated, 4)
        out["mps_driver_gb"] = round(driver, 4)
    return out


def total_gb(info: dict) -> float:
    """上限と比べる量：プロセスのメモリ + MPS の確保量（ドライバが確保している量）。"""
    return info["rss_gb"] + info.get("mps_driver_gb", 0.0)
