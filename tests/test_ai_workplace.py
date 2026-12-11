"""端末の切り替え：作業場所の設定の分離（K1）・どの端末でも読める保存（K2）・使用中の印（K3）・コードの版（K4）。"""

import json
import os
from datetime import datetime, timedelta, timezone
from functools import partial

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from riichienv.ai import lock as lock_mod  # noqa: E402
from riichienv.ai.checkpoint import to_cpu  # noqa: E402, F401
from riichienv.ai.config import AiConfig  # noqa: E402, F401
from riichienv.ai.lock import LockedError, RunLock  # noqa: E402

from .conftest import cfg_of as small_cfg  # noqa: E402

cfg_of = partial(small_cfg, batch_decisions=200, save_every=1, snapshot_every=1, max_memory_gb=0.0, device="cpu")
ARCH = ["--width", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--batch-decisions", "200"]
ARCH += ["--epochs", "1", "--minibatch-turns", "64", "--eval-every", "0", "--save-every", "1"]
ARCH += ["--max-memory-gb", "0"]


def quiet(*_):
    pass


def all_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from all_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from all_tensors(v)


# ---- K1. 作業場所の設定 ----


# ---- K2. どの端末でも読める保存 ----


def test_to_cpu_moves_nested_tensors_and_keeps_the_rest():
    obj = {"a": torch.ones(2), "b": [torch.zeros(1), (torch.ones(1), 3)], "c": "x", "d": {"e": None}}
    out = to_cpu(obj)
    assert all(t.device.type == "cpu" for t in all_tensors(out))
    assert out["c"] == "x" and out["b"][1][1] == 3 and out["d"] == {"e": None}


# ---- K3. 使用中の印 ----


def _write_lock(run, host, pid, minutes_ago):
    t = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(lock_mod.lock_path(run), "w", encoding="utf-8") as f:
        json.dump({"host": host, "pid": pid, "started": t, "updated": t}, f)


def test_lock_is_placed_updated_and_removed(tmp_path):
    run = str(tmp_path / "run")
    with RunLock(run, 15.0) as lock:
        data = lock_mod.read_lock(run)
        assert data["host"] == lock_mod.hostname() and data["pid"] == os.getpid()
        assert set(data) == {"host", "pid", "started", "updated"}
        lock.data["updated"] = "2000-01-01T00:00:00Z"
        lock.touch()
        assert lock_mod.read_lock(run)["updated"] != "2000-01-01T00:00:00Z"
    assert lock_mod.read_lock(run) is None


def test_fresh_lock_of_another_host_stops_start_and_old_one_does_not(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    _write_lock(run, "other-pc", 123, minutes_ago=1)
    with pytest.raises(LockedError) as e:
        RunLock(run, 15.0).__enter__()
    assert "other-pc" in str(e.value) and "最後の更新" in str(e.value)
    assert lock_mod.read_lock(run)["host"] == "other-pc"  # 止まったときは印に触らない
    _write_lock(run, "other-pc", 123, minutes_ago=30)  # 古い印は、置き換えて始められる
    lines = []
    with RunLock(run, 15.0, log=lines.append):
        assert lock_mod.read_lock(run)["host"] == lock_mod.hostname()
    assert any("古い" in s for s in lines)
    _write_lock(run, "other-pc", 123, minutes_ago=3)  # 目安の分数は設定で変えられる
    with RunLock(run, 2.0):
        pass


def test_same_host_lock_depends_on_whether_the_process_is_alive(tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    _write_lock(run, lock_mod.hostname(), os.getpid(), minutes_ago=0)  # 生きている（自分）
    with pytest.raises(LockedError):
        RunLock(run, 15.0).__enter__()
    _write_lock(run, lock_mod.hostname(), 2**22 + 12345, minutes_ago=0)  # 落ちた実行の印
    with RunLock(run, 15.0):
        pass


# ---- K4. コードの版の照らし合わせ ----
