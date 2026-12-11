"""学習の回の置き場。フォルダは、学習ごとに1つに決める（`~/mahjong-runs/solo`・`~/mahjong-runs/discard`）。

- 続きから学ぶときは、同じフォルダのまま続ける（`--resume`）。
- 始め直すとき（`--fresh`）は、前の中身を `~/mahjong-runs/archive/<名前>-<日時>` に移してから、空のフォルダで始める。
  名前に番号を付けたフォルダを増やさない（どれが今のものか分からなくなり、コマンドの引数も毎回変わるため）。
- 学習が画面に出す行は、フォルダの `out.log` にも書く（`keep_output`）。コマンドの側で別のファイルに向けない。
"""

from __future__ import annotations

import os
import shutil
import sys
import time

ROOT = os.path.expanduser("~/mahjong-runs")
SOLO = "solo"  # 手牌価値モデル（solo_learn.py）
DISCARD = "discard"  # 打牌選択モデル（learn.py）
PUSH = "push"  # 押し引きのモデル（push_learn.py）
ARCHIVE = "archive"
OUT = "out.log"


def folder(name: str) -> str:
    """学習 `name` のフォルダ。"""
    return os.path.join(ROOT, name)


def start_over(path: str) -> str | None:
    """フォルダ `path` を空にして始め直す：中身があれば、`ROOT/archive/<名前>-<日時>` に移す。移した先を返す
    （中身がなければ None）。"""
    moved = None
    if os.path.isdir(path) and os.listdir(path):
        moved = os.path.join(
            ROOT, ARCHIVE, f"{os.path.basename(os.path.normpath(path))}-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        os.makedirs(os.path.dirname(moved), exist_ok=True)
        shutil.move(path, moved)
    os.makedirs(path, exist_ok=True)
    return moved


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def keep_output(path: str) -> None:
    """これから画面に出す行（標準出力と標準エラー）を、フォルダ `path` の `out.log` にも足していく。"""
    os.makedirs(path, exist_ok=True)
    # 学習が終わるまで開いておく
    log = open(os.path.join(path, OUT), "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
