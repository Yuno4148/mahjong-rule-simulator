"""牌譜を作るコマンド：保存した重みと全ツッパの機械を席に座らせ、東風戦・半荘戦を最後まで打たせて、対局ごとに記録
（`record.py`）を `RUN/records/` に残す（学習のデータは作らない）。

卓の構成は `seating.decide_record_seats`（設定 `rec_solo_ratio`・`rec_machine_prob`）。機械でない席は、保存した重みで、
確率どおりに選んで打つ。山は設定 `rec_seed` から：東風戦は `rec_seed + 番号`、半荘戦は `rec_seed + 5×10^8 + 番号`。
記録にある対局は打たず、足りない番号だけを打つ（止めたあと、同じ引数で呼べば続きから打つ）。

    python -m riichienv.ai.make_records --run RUN --east 2000 --half 2000 [--checkpoint ファイル] [--設定の名前 値 ...]
"""

from __future__ import annotations

import argparse
import glob
import os

import torch

from .checkpoint import load_player
from .config import REC_HALF_OFFSET, AiConfig, add_config_arguments, config_from_args
from .features import Normalizer
from .lock import EXIT_LOCKED, LockedError, RunLock, add_lock_argument
from .models import AiModels
from .record import RecordWriter, read_records
from .runner import Actor, Runner, make_game_factory
from .seating import decide_record_seats


def recorded_seeds(folder: str) -> set[int]:
    """記録のフォルダにある対局の seed。"""
    return {
        r["seed"] for path in sorted(glob.glob(os.path.join(folder, "records_*.jsonl.gz"))) for r in read_records(path)
    }


def _play_mode(models, cfg, normalizer, device, writer, mode: str, base: int, todo: list[int]) -> None:
    """長さ `mode` の、番号 `todo` の対局を打つ（`seed = base + 番号`）。"""

    def seating_of(i: int):
        kinds = decide_record_seats(cfg, i % 4, i)
        return lambda _kyoku: kinds

    factory = make_game_factory(
        cfg,
        normalizer,
        base,
        weights=(0.0, 1.0, 0.0) if mode == "east" else (0.0, 0.0, 1.0),
        keep_turns=False,
        keep_samples=False,
        recorder=writer,
        seating_of=seating_of,
    )
    actor = Actor(models, device, torch.Generator().manual_seed(base + todo[0]), greedy=False)
    Runner(actor, min(cfg.n_envs, len(todo)), lambda k: factory(todo[k]) if k < len(todo) else None).pump()


def make_records(
    models: AiModels, cfg: AiConfig, normalizer: Normalizer, device, run: str, east: int, half: int, log=print
) -> dict[str, int]:
    """東風戦 `east` 局・半荘戦 `half` 局のうち、まだ記録にないものを打つ。長さごとに、打った数を返す。"""
    folder = os.path.join(run, "records")
    done = recorded_seeds(folder)
    writer = RecordWriter(folder, cfg.record_games_per_file)
    models.eval()
    played: dict[str, int] = {}
    for mode, total, base in (("east", east, cfg.rec_seed), ("half", half, cfg.rec_seed + REC_HALF_OFFSET)):
        todo = [i for i in range(total) if base + i not in done]
        played[mode] = len(todo)
        if todo:
            _play_mode(models, cfg, normalizer, device, writer, mode, base, todo)
    return played


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（記録を RUN/records/ に書く）")
    parser.add_argument("--checkpoint", help="保存のファイル（省略すると、フォルダの checkpoint.pt）")
    parser.add_argument("--east", type=int, default=0, help="東風戦の対局の数")
    parser.add_argument("--half", type=int, default=0, help="半荘戦の対局の数")
    parser.add_argument("--device", default=None, help="推論の場所（auto / mps / cpu / cuda。省略すると設定のとおり）")
    add_config_arguments(parser)
    add_lock_argument(parser)
    args = parser.parse_args(argv)
    cfg, models, normalizer, device, payload = load_player(
        args.checkpoint or os.path.join(args.run, "checkpoint.pt"), args.device
    )
    cfg = config_from_args(args, cfg)
    try:
        with RunLock(args.run, cfg.lock_timeout_min, args.take_over):
            played = make_records(models, cfg, normalizer, device, args.run, args.east, args.half)
    except LockedError as e:
        raise SystemExit(f"{e}\n（終了コード {EXIT_LOCKED}）") from e
    print(f"打った対局：{played}（打った重み：更新 {payload['state']['updates']} 回）")


if __name__ == "__main__":
    main()
