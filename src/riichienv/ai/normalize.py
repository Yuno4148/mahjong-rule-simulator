"""供託・本場・持ち点の正規化の値を、全ツッパの機械4人どうしの対局から測る。

天鳳の東風戦と半荘戦（設定で変えられる）を、機械4人で何回か打たせ、手番ごとに、供託の数・本場の数・
各者の持ち点（開始点との差）を集める。割る値は、集めた値の標準偏差とする（供託・本場は0が多い偏った
分布で、持ち点は開始点との差で0を中心にしているので、平均は引かず、標準偏差で割るだけにする）。
測った値は JSON のファイルに保存し、学習の重みと一緒に保存される。

    python -m riichienv.ai.normalize --out 保存先のフォルダ [--games 300] [--rule tenhou]
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from riichienv import RiichiEnv

from .features import Normalizer

MODES = ("4p-east", "4p-half")


def _summary(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p99": float(np.percentile(values, 99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def measure(rule: str = "tenhou", games: int = 300, seed: int = 0, modes: tuple[str, ...] = MODES) -> Normalizer:
    """各対局の長さについて `games` 回ずつ、機械4人で打たせて測る。"""
    sticks: list[int] = []
    honba: list[int] = []
    scores: list[int] = []
    decisions = 0
    for mode in modes:
        for g in range(games):
            env = RiichiEnv(game_mode=mode, seed=seed + g, rule=rule, skip_mjai_logging=True)
            start = env.rule.starting_score
            obs = env.reset()
            while not env.done():
                actions = {}
                for pid, o in obs.items():
                    if not o.legal_actions():
                        continue
                    actions[pid] = env.zentsuppa_action(o)
                if actions:
                    # 手番ごとに1回、全員分の持ち点を集める（観測の持ち点は全員分）。
                    o = obs[next(iter(actions))]
                    sticks.append(o.riichi_sticks)
                    honba.append(o.honba)
                    scores.extend(s - start for s in o.scores)
                    decisions += 1
                obs = env.step(actions)
    stats = {
        "rule": rule,
        "modes": list(modes),
        "games_per_mode": games,
        "decisions": decisions,
        "riichi_sticks": _summary(np.array(sticks)),
        "honba": _summary(np.array(honba)),
        "score": _summary(np.array(scores)),
    }

    def scale(name: str) -> float:
        std = stats[name]["std"]
        return std if std > 1e-6 else 1.0

    return Normalizer(riichi_sticks=scale("riichi_sticks"), honba=scale("honba"), score=scale("score"), stats=stats)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="保存先のフォルダ（normalization.json を書く）")
    parser.add_argument("--games", type=int, default=300, help="対局の長さごとの対局の数")
    parser.add_argument("--rule", default="tenhou")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    normalizer = measure(args.rule, args.games, args.seed)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "normalization.json")
    normalizer.save(path)
    print(normalizer.to_json())
    print(f"保存した：{path}")


if __name__ == "__main__":
    main()
