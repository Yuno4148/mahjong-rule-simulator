"""何切るの確かめ：手牌を1つ渡して、候補ごとの、速度の評価と打点の評価（狙い3つ）の値を並べる。

使い方：
  python -m riichienv.ai.solo_check --run RUN --hand 234m456p2378s55z6m --dora 1z
  python -m riichienv.ai.solo_check --run RUN --hand ... --dora 1z --dealer

`--hand` は、手牌13枚と、ツモった牌1枚（最後の1枚）を、続けて書く（m＝萬子、p＝筒子、s＝索子、z＝字牌、0＝赤5）。
`--dora` は、ドラ表示牌。`--dealer` を付けると親、付けなければ子（南家）で、どちらも第1ツモの場面として評価する。
`RUN/solo.pt`（solo_learn.py が残した網）を読む。
"""

from __future__ import annotations

import argparse
import os

import torch

from riichienv import parse_hand, parse_tile

from . import solo
from .inputs import ANKAN, RIICHI, scene_of
from .solo import tile_name
from .solo_nets import SoloBrain

LABELS = ("速度", "3900以上", "7700以上", "跳満以上")


def scene_for(hand14: list[int], dora: int, dealer: bool):
    """手牌13枚＋ツモ牌（`hand14` の最後）を持った、第1ツモの場面。対局・観測・席を返す。"""
    hand, drawn = tuple(hand14[:13]), hand14[13]
    me = 0 if dealer else 1
    start = solo.Start(me=me, hand=hand, dora=dora)
    for seed in range(20_000):
        env, obs = solo.deal(start, seed)
        if dealer:
            if env.drawn_tile == drawn:  # 親の第1ツモは決められないので、その牌をツモる山を探す
                return env, obs[me], me
            continue
        wall = list(env.wall)
        if drawn in wall and wall.index(drawn) != solo.DORA_INDEX:  # 次にツモる牌（山の末尾）と入れ替える
            i = wall.index(drawn)
            wall[i], wall[-1] = wall[-1], wall[i]
            env.wall = wall
            obs = env.step({pid: solo._dummy(env, o.legal_actions()) for pid, o in obs.items()})
            return env, obs[me], me
    raise SystemExit("その手牌とツモ牌の場面を作れなかった")


def table(brain: SoloBrain, env, obs, device) -> list[dict]:
    """候補ごとの、行動の名前と、狙い4つの評価の値。"""
    scene, info = scene_of(env, obs)
    red = env.rule.aka_dora
    values = [brain.values([scene], [aim], device)[0] for aim in range(len(solo.AIMS))]
    rows = []
    for i, kind in enumerate(info["kinds"]):
        if int(kind) not in solo.CHOICES:
            continue
        first = info["first"][i]
        if int(kind) == RIICHI:
            name = f"リーチして {tile_name(info['second'][i], red)}"
        elif int(kind) == ANKAN:
            name = f"暗槓 {tile_name(first.consume_tiles[0], red)}"
        else:
            name = tile_name(first.tile, red) + ("（ツモ切り）" if first.tile == env.drawn_tile else "")
        rows.append({"name": name, "values": [float(v[i]) for v in values]})
    return rows


def load(run: str, device) -> SoloBrain:
    d = torch.load(os.path.join(run, "solo.pt"), map_location=device, weights_only=False)
    brain = SoloBrain(d["cfg"]["width"], d["cfg"]["layers"]).to(device)
    brain.load_state_dict(d["brain"])
    brain.eval()
    return brain


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--hand", required=True, help="手牌13枚＋ツモ牌1枚")
    parser.add_argument("--dora", required=True, help="ドラ表示牌")
    parser.add_argument("--dealer", action="store_true")
    args = parser.parse_args(argv)
    tiles, melds = parse_hand(args.hand)
    if melds or len(tiles) != 14:
        raise SystemExit("--hand は、鳴いていない14枚（手牌13枚＋ツモ牌）で書く")
    dora = next(t for t in range(parse_tile(args.dora) // 4 * 4, parse_tile(args.dora) // 4 * 4 + 4) if t not in tiles)
    device = torch.device("cpu")
    env, obs, _ = scene_for(tiles, dora, args.dealer)
    rows = table(load(args.run, device), env, obs, device)
    print(f"{'候補':<16}" + "".join(f"{x:>10}" for x in LABELS))
    for r in sorted(rows, key=lambda r: -r["values"][0]):
        print(f"{r['name']:<16}" + "".join(f"{v:>10.3f}" for v in r["values"]))


if __name__ == "__main__":
    main()
