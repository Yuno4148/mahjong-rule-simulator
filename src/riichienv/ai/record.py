"""対局の記録と再生。打った対局を、あとで何度でも数え直せる形でファイルに残し、記録から対局を進め直す。

記録（1対局につき1件。dict）：
- `version`：記録の形の版。`payoff`：成績の式の名前と版（1局だけの対局は None）。`engine`：本体の版。
- `seed`・`game_mode`・`rule`：本体の対局を作り直す条件（山は seed だけで決まる）。
- `kyokus`：局ごとの `{"step": 局の最初の歩の番号, "seats": 4席の打ち手}`。打ち手は、`latest`（最新の重み）・
  世代の番号（int）・`machine`（全ツッパの機械）。
- `steps`：本体を1歩進める（`env.step`）たびに渡した行動。`{"席": 行動}`（見送りを含む。4席すべて）。行動は mjai の
  形に、牌の番号（`ids`：牌・鳴きに使う牌）を足したもの。同じ牌が複数あるとき、mjai の形だけでは、どれを切ったか
  （ツモ切りか）が決まらないため。
- `extra`：判断の場面に付ける追加の情報。`{"歩の番号:席": dict}`。
- `final`：終了時の `scores`（4人の点数）・`ranks`（最終順位）・`payoff`（成績）。

観測・入力（トークン）・計算機の出力・本体の記録（`mjai_log`）は残さない。再生で作り直す。

ファイルは `RUN/records/records_<番号6桁>.jsonl.gz`（gzip の jsonl。1行が1対局）。1つのファイルに入れる対局の数は
設定の `record_games_per_file`。対局が終わるたびに1行足す。
"""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import metadata

from riichienv import RiichiEnv

from .payoff import game_length, payoff, payoff_name

VERSION = 1


class ReplayError(RuntimeError):
    """記録と、再生した対局が合わない。"""


def _engine_version() -> str:
    try:
        return metadata.version("riichienv")
    except metadata.PackageNotFoundError:
        return "unknown"


class GameRecorder:
    """対局1つの記録を作る。`Game` が、席の決まり・行動・終わりを順に渡す。"""

    def __init__(self, writer: RecordWriter, seed: int, game_mode: str, rule: str):
        multi = _is_multi(game_mode)
        self.writer = writer
        self.rec: dict = {
            "version": VERSION,
            "payoff": payoff_name(rule) if multi else None,
            "engine": _engine_version(),
            "seed": seed,
            "game_mode": game_mode,
            "rule": rule,
            "kyokus": [],
            "steps": [],
            "extra": {},
        }

    def kyoku(self, kinds) -> None:
        """局の始まりの、4席の打ち手。"""
        self.rec["kyokus"].append({"step": len(self.rec["steps"]), "seats": list(kinds)})

    def step(self, actions: dict, red_fives: bool) -> None:
        """次の `env.step` に渡す、席ごとの行動。"""
        self.rec["steps"].append({str(s): _to_dict(a, red_fives) for s, a in sorted(actions.items())})

    def extra(self, seat: int, info: dict) -> None:
        """次の歩の、その席の判断の場面に、追加の情報を付ける。"""
        self.rec["extra"][f"{len(self.rec['steps'])}:{seat}"] = info

    def finish(self, env, rule: str) -> None:
        """終了時の点数・順位・成績を入れて、ファイルに1行足す。"""
        multi = self.rec["payoff"] is not None
        self.rec["final"] = {
            "scores": list(env.scores()),
            "ranks": [int(r) for r in env.ranks()],
            "payoff": payoff(env, rule, self.rec["game_mode"]) if multi else None,
        }
        self.writer.write(self.rec)


def _to_dict(action, red_fives: bool) -> dict:
    return {**json.loads(action.to_mjai(red_fives)), "ids": [action.tile, *action.consume_tiles]}


def _is_multi(game_mode: str) -> bool:
    try:
        game_length(game_mode)
    except ValueError:
        return False
    return True


class RecordWriter:
    """`folder` の、決まった対局の数ごとのファイルに、記録を1件ずつ足す（メモリに貯めない）。

    フォルダは、最初に書くときに作る。すでにファイルがあれば、最後のファイルの続きから足す。
    """

    def __init__(self, folder: str, games_per_file: int):
        self.folder = folder
        self.games_per_file = max(1, games_per_file)
        self._index = 0
        self._count = 0
        names = sorted(n for n in os.listdir(folder) if n.startswith("records_")) if os.path.isdir(folder) else []
        if names:
            self._index = len(names) - 1
            self._count = sum(1 for _ in read_records(os.path.join(folder, names[-1])))

    def open_game(self, seed: int, game_mode: str, rule: str) -> GameRecorder:
        return GameRecorder(self, seed, game_mode, rule)

    def write(self, record: dict) -> None:
        if self._count >= self.games_per_file:
            self._index += 1
            self._count = 0
        os.makedirs(self.folder, exist_ok=True)
        path = os.path.join(self.folder, f"records_{self._index:06d}.jsonl.gz")
        with gzip.open(path, "ab") as f:
            f.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        self._count += 1


def writer_from(cfg, run: str) -> RecordWriter | None:
    """設定で記録が入のときだけ、`RUN/records/` に書く相手を返す（切なら None）。"""
    return RecordWriter(os.path.join(run, "records"), cfg.record_games_per_file) if cfg.record else None


def read_records(path: str) -> Iterator[dict]:
    """ファイル1つの記録を、順に返す。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


@dataclass
class ReplayStep:
    """再生の1歩：`env.step` に渡す直前の本体（`env.mjai_log` など。全員の牌が入る）・席ごとの観測・渡す行動。"""

    index: int
    env: RiichiEnv
    obs: dict
    actions: dict


def replay(record: dict) -> Iterator[ReplayStep]:
    """記録の条件で本体の対局を作り直し、記録の行動を順に渡して進める。1歩ごとに `ReplayStep` を返す。

    その場面で選べる行動のうち、記録の行動と一致するものを渡す（なければ `ReplayError`）。最後まで進めたら、
    終了時の点数・順位・成績が記録と一致するかを確かめる（合わなければ `ReplayError`）。
    """
    env = RiichiEnv(game_mode=record["game_mode"], seed=record["seed"], rule=record["rule"])
    obs = env.reset()
    red = env.rule.aka_dora
    for i, step in enumerate(record["steps"]):
        if env.done():
            raise ReplayError(f"{i} 歩目：対局はもう終わっている")
        actions = {}
        for seat, want in step.items():
            o = obs.get(int(seat))
            found = [a for a in (o.legal_actions() if o else []) if _to_dict(a, red) == want]
            if not found:
                raise ReplayError(f"{i} 歩目：席 {seat} に、記録の行動 {want} と一致する行動がない")
            actions[int(seat)] = found[0]
        yield ReplayStep(i, env, obs, actions)
        obs = env.step(actions)
    final = record["final"]
    multi = final["payoff"] is not None
    got = {
        "scores": list(env.scores()),
        "ranks": [int(r) for r in env.ranks()],
        "payoff": payoff(env, record["rule"], record["game_mode"]) if multi else None,
    }
    if not env.done() or got != final:
        raise ReplayError(f"終了時の点数・順位・成績が記録と合わない：記録 {final}、再生 {got}")


def write_mjai_log(record: dict, path: str) -> None:
    """記録1件を再生して、本体の記録（`mjai_log`）を jsonl のファイルに書く（人が牌譜を読むため）。"""
    env = None
    for step in replay(record):
        env = step.env
    if env is None:
        raise ReplayError("行動が1つもない記録")
    with open(path, "w", encoding="utf-8") as f:
        for event in env.mjai_log:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
