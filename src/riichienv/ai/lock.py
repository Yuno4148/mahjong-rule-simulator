"""使用中の印。学習のフォルダ（RUN）を、2か所（2つの端末・2つのプロセス）で同時に書き換えないための印のファイル。

RUN/lock.json に、端末の名前（ホスト名）・プロセスの番号・始めた時刻・最後に更新した時刻を書く。
RUN に学習の状態を書くもの（train・outcome）だけが、始めるときに印を確かめる。evaluate・goal・report・
check_device は、RUN の学習の状態を書き換えないので、印を見ない。

- 印がなければ、印を置いて始める。
- 印があって、別の端末のもので、最後に更新した時刻が新しい（`lock_timeout_min` 分以内）なら、始めずに止まる
  （`LockedError`。コマンドの終了コードは 4）。端末の名前と時刻を表示する。
- 印が古ければ（別の端末のもので、`lock_timeout_min` 分より前）、置き換えて始める。
- 同じ端末の印は、そのプロセスが生きていなければ（前の実行が落ちた）、置き換えて始める。生きていれば止まる。
- `--take-over` を付けると、印があっても外して始める。相手が本当に止まっていると分かっているときだけ使う。
- 学習の間は、更新のたびに最後に更新した時刻を新しくする。終わったとき（止める合図・時間切れ・メモリの上限・
  エラーを含む）は、印を外す。電源が切れるなどで外れなかった印は、時間が過ぎれば古くなる。

時刻は UTC（`2026-11-11T09:30:00Z` の形）。端末どうしの時計のずれは、数分なら問題にならない（既定は15分）。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
from datetime import datetime, timezone

LOCK_NAME = "lock.json"
EXIT_LOCKED = 4  # 使用中の印で止まったときの終了コード


class LockedError(RuntimeError):
    """別の端末（か、別のプロセス）が使っている印があって、始められない。"""


def hostname() -> str:
    return socket.gethostname()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(text: str) -> datetime | None:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def lock_path(run: str) -> str:
    return os.path.join(run, LOCK_NAME)


def read_lock(run: str) -> dict | None:
    """印の中身。なければ None。壊れていれば、古い印として扱う（中身は空の dict）。"""
    try:
        with open(lock_path(run), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        return {}


def _alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def age_minutes(lock: dict, now: datetime | None = None) -> float:
    """最後に更新してからの分数。読めなければ無限大（古い）。"""
    updated = _parse(lock.get("updated", ""))
    return float("inf") if updated is None else ((now or _now()) - updated).total_seconds() / 60


def _write(run: str, data: dict) -> None:
    path = lock_path(run)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class RunLock:
    """`with RunLock(run, timeout_min, take_over):` の間、RUN の使用中の印を持つ。`touch()` で時刻を新しくする。"""

    def __init__(self, run: str, timeout_min: float = 15.0, take_over: bool = False, log=print):
        self.run, self.timeout_min, self.take_over, self.log = run, timeout_min, take_over, log
        self.data: dict = {}

    def __enter__(self) -> RunLock:
        os.makedirs(self.run, exist_ok=True)
        old = read_lock(self.run)
        if old is not None:
            self._check(old)
        now = _fmt(_now())
        self.data = {"host": hostname(), "pid": os.getpid(), "started": now, "updated": now}
        _write(self.run, self.data)
        return self

    def _check(self, old: dict) -> None:
        host, pid, updated = old.get("host", "不明"), old.get("pid"), old.get("updated", "不明")
        age = age_minutes(old)
        if self.take_over:
            self.log(f"使用中の印を外して始める（--take-over）：端末 {host}、最後の更新 {updated}")
            return
        if host == hostname():
            if _alive(pid):
                raise LockedError(
                    f"この端末のプロセス {pid} が、このフォルダを使っている（始めた {old.get('started', '不明')}、"
                    f"最後の更新 {updated}）。同じ学習を2つ同時に回さない。"
                )
            self.log(f"この端末の前の実行の印が残っていた（プロセス {pid} はもうない）。置き換えて始める")
            return
        if age <= self.timeout_min:
            raise LockedError(
                f"別の端末 {host}（プロセス {pid}）が、このフォルダを使っている。始めた {old.get('started', '不明')}、"
                f"最後の更新 {updated}（{age:.1f} 分前。{self.timeout_min:g} 分以内は使用中とみなす）。"
                "相手を止めて、ドライブの同期を待ってから始める。相手が止まっていると分かっているときだけ --take-over"
            )
        age_text = "読めない" if age == float("inf") else f"{age:.0f} 分前"
        self.log(f"別の端末 {host} の印は古い（最後の更新 {updated}、{age_text}）。置き換えて始める")

    def touch(self) -> None:
        """最後に更新した時刻を新しくする。"""
        self.data["updated"] = _fmt(_now())
        with contextlib.suppress(OSError):  # 書けなくても、学習は止めない
            _write(self.run, self.data)

    def release(self) -> None:
        """自分の印なら外す（別の端末が置き換えていたら、触らない）。"""
        cur = read_lock(self.run)
        if cur and cur.get("host") == self.data.get("host") and cur.get("pid") == self.data.get("pid"):
            with contextlib.suppress(OSError):
                os.remove(lock_path(self.run))

    def __exit__(self, *exc) -> None:
        self.release()


def add_lock_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--take-over",
        action="store_true",
        help="使用中の印（lock.json）があっても外して始める。相手が止まっていると分かっているときだけ使う",
    )
