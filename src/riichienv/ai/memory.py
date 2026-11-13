"""メモリの見張り。プロセスの使用量（RSS）と、GPU（MPS か CUDA）の確保量を測る。

GPU の種類は、その計算機にあるもの（CUDA があれば "cuda"、なければ MPS があれば "mps"、どちらもなければ None）で、
作業場所（Mac・Colab・Linux）によらず同じ関数で扱う。

- MPS（Mac）は、メモリを OS と分け合う（M1 の Mac mini はメモリ 8GB）。上限（設定の `max_memory_gb`）と比べる量は、
  プロセスのメモリ + GPU の確保量（ドライバが確保している量）。
- CUDA（Colab など）は、GPU のメモリが別にある。上限と比べる量はプロセスのメモリだけ。GPU のメモリは記録だけする。

何日も回してもメモリが増え続けないように、更新ごとに測って記録し、上限を超えたら保存して止める。

記録の名前：`rss_gb`、GPU を使うときだけ `gpu`（"mps"・"cuda"）、`gpu_allocated_gb`（テンソルの確保量）、
`gpu_reserved_gb`（ドライバ・キャッシュが確保している量）。
前の名前（`mps_allocated_gb`・`mps_driver_gb`）の記録も、読むときは同じ意味で扱う。
"""

from __future__ import annotations

import ctypes
import os
import sys

import torch

try:
    import psutil
except ImportError:  # psutil がなければ、Linux の /proc から読む
    psutil = None

GB = 1024**3


def footprint_gb() -> float | None:
    """macOS の物理フットプリント（GB。アクティビティモニタの「メモリ」の値。圧縮した分と GPU の分を含む）。
    macOS 以外か、読めなければ None。"""
    if sys.platform != "darwin":
        return None
    try:
        buf = (ctypes.c_uint64 * 64)()  # rusage_info_v2：uuid（2語）の後、7語目までの次が ri_phys_footprint
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) != 0:
            return None
        return buf[9] / GB
    except OSError:
        return None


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


def gpu_kind() -> str | None:
    """その計算機で使える GPU の種類。CUDA があれば "cuda"、なければ MPS があれば "mps"、どちらもなければ None。"""
    if torch.cuda.is_available():
        return "cuda"
    if mps_available():
        return "mps"
    return None


def gpu_in_use(*devices) -> str | None:
    """渡した場所のうち、GPU（"cuda"・"mps"）を使うものの種類。使わなければ None。"""
    for d in devices:
        kind = torch.device(d).type
        if kind in ("cuda", "mps"):
            return kind
    return None


def gpu_memory_gb(kind: str) -> tuple[float, float]:
    """(確保しているテンソルの量, ドライバ・キャッシュが確保している量) を GB で返す。

    MPS：current_allocated_memory・driver_allocated_memory。CUDA：memory_allocated・memory_reserved。
    その GPU が使えなければ (0, 0)。
    """
    if kind == "mps" and mps_available():
        return torch.mps.current_allocated_memory() / GB, torch.mps.driver_allocated_memory() / GB
    if kind == "cuda" and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / GB, torch.cuda.memory_reserved() / GB
    return 0.0, 0.0


def empty_gpu_cache(kind: str | None) -> None:
    """GPU の使っていない領域をドライバに返す（MPS は torch.mps、CUDA は torch.cuda）。"""
    if kind == "mps" and mps_available():
        torch.mps.empty_cache()
    elif kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def usage(*devices) -> dict:
    """記録に入れる値：`rss_gb` と、GPU を使うときだけ `gpu`・`gpu_allocated_gb`・`gpu_reserved_gb`。"""
    out = {"rss_gb": round(rss_gb(), 4)}
    fp = footprint_gb()
    if fp is not None:
        out["footprint_gb"] = round(fp, 4)
    kind = gpu_in_use(*devices)
    if kind is not None:
        allocated, reserved = gpu_memory_gb(kind)
        out["gpu"] = kind
        out["gpu_allocated_gb"] = round(allocated, 4)
        out["gpu_reserved_gb"] = round(reserved, 4)
    return out


def gpu_reserved_of(info: dict) -> float:
    """記録の GPU の確保量（GB）。前の名前（`mps_driver_gb`）の記録も読む。なければ 0。"""
    value = info.get("gpu_reserved_gb", info.get("mps_driver_gb", 0.0))
    return float(value) if isinstance(value, (int, float)) else 0.0


def gpu_of(info: dict) -> str | None:
    """記録の GPU の種類。前の名前（`mps_driver_gb` だけ）の記録は "mps"。"""
    if info.get("gpu"):
        return info["gpu"]
    return "mps" if "mps_driver_gb" in info else None


def total_gb(info: dict) -> float:
    """上限と比べる量。macOS では物理フットプリント（RSS は圧縮した分を数えないため）。ほかは、MPS：プロセスの
    メモリ + GPU の確保量（OS と分け合うため）。CUDA：プロセスのメモリだけ。"""
    if isinstance(info.get("footprint_gb"), (int, float)):
        return float(info["footprint_gb"])
    rss = info.get("rss_gb", 0.0)
    return rss + (gpu_reserved_of(info) if gpu_of(info) == "mps" else 0.0)
