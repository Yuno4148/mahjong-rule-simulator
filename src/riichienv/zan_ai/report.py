"""記録のまとめ（日本語の名前で、数字だけ）。

python -m riichienv.zan_ai.report --run RUN
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .stats import table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="ザンルールの対局AIの記録のまとめ")
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    run = Path(args.run)
    rows = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines() if x.strip()]
    if rows:
        n = rows[-1].get("iteration", rows[-1].get("update"))
        print(f"更新の回数\t{n}")
    ev_path = run / "eval.jsonl"
    if ev_path.exists():
        evs = [json.loads(x) for x in ev_path.read_text().splitlines() if x.strip()]
        print("前の世代との打ち比べ（新しい世代の席1つあたりの1半荘のチップ、95%信頼区間）")
        for e in evs[-10:]:
            print(
                f"更新 {e['update']}\t相手 {e['against']}\t山 {e['walls']}\t"
                f"{e['chips_per_new_seat']:.3f}\t[{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]"
            )
        stats = table(evs[-1]) if evs else ""  # 成績は、評価（打ち比べ）の記録で見る
        if stats:
            print(f"更新 {evs[-1]['update']} の打ち比べでの、新しい世代の席の成績")
            print(stats)


if __name__ == "__main__":
    main()
