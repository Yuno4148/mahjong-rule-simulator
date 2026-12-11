"""一人麻雀の評価モデルの学習（設計書9章「本番のモデルの再設計・第2版」）。

評価モデル自身が、一人麻雀（solo.py）を試行錯誤で打つ。見込みの高い候補を選びつつ、ときどき別の候補も試し
（`explore` の割合で、選べる候補からでたらめに選ぶ）、結果の値で、選んだ候補の見込みを直す。

1巡（`round`）の流れ：
1. 出発点を `hands` 個決める：配牌、偏らせた手、途中の巡目の手（前の巡までの試行の途中で通った場面を、取って
   おいたもの）。実戦の牌譜は、使わない。
2. 出発点ごとに、山 `walls` 通り × 狙い4つ（速度、3900以上、7700以上、跳満以上）× ドラの出し方3通り（表ドラも赤も
   あり、赤なし、ドラなし。`doras`）を打つ。狙いどうし・ドラの出し方どうしで、同じ手牌・同じ山を使う（ドラがある
   だけで条件が緩むことが、結果の差として入る）。途中の巡目の手は、写した対局のドラの出し方のまま打つ。
   打点の狙いでは、これに、教師の回を `teach` 個まで足す：その山のツモを全部見て逆算したゴール（solo_goal.py）の
   牌を残して打つ。試行錯誤だけでは見つけにくい、手を壊して役を重ねる手順を、壊したあとの進行ごと経験させるため。
   ドラのある局では、半分を、ドラを使うゴールにする。教師の回には、でたらめな選択を入れない。数字は、分けて残す。
   教師の回は、評価モデルが自分で打つ回に混ぜて、一緒に打って学ばせる（`teach_first`。先にまとめて学ばせると、
   打点の網の候補どうしの値の差が、1巡で約500分の1に縮んだ。2026-11-19）。
3. 試行の中の、自分の判断の場面それぞれに、その試行の結果の値を正解として付け、選んだ候補のロジットを学ばせる
   （速度の狙いの場面は速度評価モデル、打点の狙いの場面は打点評価モデル）。同じ場面に、その試行の和了の役・ドラの
   印と、最終形の印（手牌の牌の枚数と、和了牌。和了れなかった試行は、どれも0）も正解として付け、選んだ候補の
   印を学ばせる。
試行は `chunk` 個ずつ並べて打ち、判断をまとめて網に通す。打ち終えた `chunk` の場面は、学ばせたら捨てる。

副露付き一人麻雀（`--table 1`）：出発点を、4席の手牌を決めた卓にして、4席とも評価モデルが打つ（solo.py の
`table_steps`）。ほかの席の捨て牌を鳴ける（ロンは、ない）。だれかが和了っても、ほかの席は続ける。鳴きがあると、
山は、本物の決まりのままずれる（ずらさないのは、教師のみの卓だけ）。1つの卓の4席は、それぞれ1つの試行として、同じように学ばせる（出発点1つで、
4つの手牌ぶん）。教師の回は、4席とも教師の卓にする（教師は、鳴ける牌が出た時点で最終形を作り直して、鳴くか
どうかを決める。solo_goal.py の `Teacher`）。狙いに届く最終形が1つもない席は、教師として打てないので、学ばせない。
途中の巡目の手は、使わない。学習の卓は、`south_share` の割合で南場にする（残りは東場）。
確かめは、決まった2卓（solo.py の `CHECK_TABLES`。東場の卓と南場の卓）を、山だけ `check_walls` 通りに変えて打つ。
数字は、卓と席ごとにも分けて残す（記録の `seats`）。

進み具合の画面は、学習の中では上げない。学習とは別に動かしている上げ役（publish.py の `--watch`）が、学習の
フォルダの記録を見て上げる。画面に出す最後の巡は、RUN/goal.json（`--rounds`。始めるたびに書く）から読む。

使い方（RUN は、渡さなければ ~/mahjong-runs/solo。runs.py）：
  python -m riichienv.ai.solo_learn --rounds 100 --fresh         # 始め直す（前の中身は ~/mahjong-runs/archive へ）
  python -m riichienv.ai.solo_learn --rounds 100 --resume        # 続きから
  python -m riichienv.ai.solo_learn --rounds 3200 --resume --reset-odds points  # 打点評価モデルの確率の出力だけ
                                                                 # 初めの値に戻して、続きから（1回だけ付ける）
  python -m riichienv.ai.solo_learn --run RUN --replay 1              # 残してある網で、1巡目の配牌と山を打ち直す
  python -m riichienv.ai.solo_learn --run RUN --check-only --net RUN/solo_0500.pt  # 残してある網で、確かめだけ

1セット（同じ手牌1つ × 山256 × 狙い4つ）ずつ回すときは、`--hands 1` を付ける（1巡＝1セットになる）。
`--resume`・`--replay` のときも、`--hands` などの設定は、始めたときと同じものを付ける。

`RUN/solo.pt` に網と回数を、`RUN/solo_log.jsonl` に巡ごとの数字を残す。`keep_every` 巡ごとと、`keep_range` の
巡では、網を `RUN/solo_巡.pt` にも残す。確かめのたびに、網ごとの中の様子（solo_nets.py の `probe`）も記録する。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial

import numpy as np
import torch

from . import publish, runs, solo, solo_goal
from .inputs import PASS, Scene
from .solo_nets import SoloBrain, probe, to_unit, widen

bce = torch.nn.functional.binary_cross_entropy_with_logits

WALL_BASE = 5 * 10**12  # 学習の山の番号の始まり（ほかの用途の番号と重ならない）
CHECK_BASE = 6 * 10**12  # 確かめの山の番号の始まり
RSS_UNIT = 1 if sys.platform == "darwin" else 1 / 1024  # ru_maxrss は、macOS ではバイト、Linux ではキロバイト
CLASS_NAMES = ("3900未満", "3900以上", "7700以上", "跳満", "倍満以上")
PROBE_SCENES = 256  # 確かめのとき、網の中を測るのに使う、網ごとの判断の場面の数
KINDS = (("deal", "配牌"), ("mid", "途中"), ("skew", "偏り"), ("teach", "教師"))  # 数字を分ける試行の種類と、その名前
DORA_NAMES = {"all": "あり", "no_red": "赤なし", "none": "なし"}


@dataclass
class SoloConfig:
    hands: int = 16  # 1巡の出発点の数
    walls: int = 256  # 出発点1つあたりの山の数
    chunk: int = 256  # 同時に打つ試行の数
    explore: float = 0.1  # でたらめに選ぶ割合
    lr: float = 3e-4
    batch: int = 512
    width: int = 128
    layers: int = 3
    seed: int = 0
    threads: int = 0  # 対局を進める並列の数（0は CPU の数）
    check_hands: int = 8  # 確かめに使う出発点の数（副露付き一人麻雀では使わない。卓は `solo.CHECK_TABLES`）
    check_walls: int = 32
    check_every: int = 5  # 何巡ごとに確かめるか
    mid_share: float = 0.5  # 出発点を、途中の巡目の手にする確率（たまっていれば）
    mid_keep: float = 0.02  # 試行のうち、途中の場面を写して取っておく割合
    mid_pool: int = 2000  # 取っておく途中の場面の数の上限
    skew_share: float = 0.125  # 出発点を、偏らせた手（染め手・対子手・ドラ・役牌・九種のどれか）にする確率
    doras: str = ",".join(solo.DORAS)  # 同じ手・同じ山を打つ、ドラの出し方（`solo.DORAS` から。コンマで区切る）
    # 出発点1つ・ドラの出し方1つ・打点の狙い1つあたりの、足す教師の回の数の上限（ゴールのある山が足りなければ、
    # ある数だけ）
    teach: int = 32
    # 0なら、教師の回を、評価モデルが自分で打つ回に混ぜて、一緒に打って学ばせる。1なら、巡のはじめにまとめて打って、
    # 先に学ばせる（2026-11-19まで。打点の網の候補どうしの値の差が、1巡で約500分の1に縮み、のちに選び方が壊れた）
    teach_first: int = 0
    # 1なら、学ばせるまとまりごとに、学ばせた直後の打点の網の中を測る（記録は chunk_probes。測る場面は、その巡の
    # 最初のまとまりの、打点の場面に固定する。学ばせる前にも1回測る）。崩れが、巡の中のどこで起きるかを見るため
    probe_chunks: int = 0
    # 確かめで、打点の網の候補の値の幅（solo_nets.py の `probe` の spread）がこれを下回ったら、網を solo_巡.pt にも
    # 残して、学習を止める（0なら見張らない）。0.005 は、崩れる前の500巡の網（0.050）の10分の1
    watch: float = 0.005
    keep_every: int = 25  # 何巡ごとに、網を別の名前（solo_巡.pt）でも残すか（0なら残さない）
    keep_range: str = ""  # 毎巡、網を別の名前でも残す巡の範囲（例 "501-615"。空なら、ない）
    # 1なら、副露付き一人麻雀：出発点を卓（4席の手牌）にして、4席とも打ち手にする。`hands` は卓の数、`chunk` は
    # 同時に打つ席の数（卓は、その4分の1）になる。確かめは、決まった2卓（`solo.CHECK_TABLES`）を打つ
    table: int = 0
    # 副露付き一人麻雀で、学習の卓を南場にする割合（残りは東場）。確かめの卓（`solo.CHECK_TABLES`）に南場があるので、
    # 南場でも学ばせるときに使う
    south_share: float = 0.0


@dataclass
class Spec:
    """試行1つ：出発点、山の番号、狙い、試行の種類（出発点の種類。教師の回は teach）、途中の場面を写す判断の番号
    （写さないなら None）、教師の回の手引き（教師の回でなければ None）。出発点が卓なら、4席ぶんの試行になり、
    教師の回の手引きは、席ごとに持つ（`guides`）。"""

    start: solo.Start
    wall_seed: int
    aim: int
    kind: str = "deal"
    keep_at: int | None = None
    guide: solo_goal.Guide | None = None
    guides: tuple[solo_goal.Guide, ...] | None = None
    seat: int | None = None  # 卓の試行を席ごとに開いたとき（`seat_trials`）の、席


def run_many(specs: list[Spec], pick, threads: int = 0) -> list:
    """試行 `specs` を並べて最後まで打つ。`pick(asks)` は、判断の場面の並びを受け取り、選ぶ候補の番号の並びを返す。

    `specs` と同じ並びで、結果を返す：出発点が卓なら4席ぶんの `Trial` の並び、そうでなければ `Trial` 1つ。
    対局を進めること（本体の計算）は、`threads` 本で並列に行う。"""
    out: list = [None] * len(specs)

    def begin(spec: Spec):
        env, obs = solo.deal(spec.start, spec.wall_seed)
        need = solo.AIM_CLASS[spec.aim]
        if spec.start.table is not None:
            narrows = spec.guides and {s: solo_goal.Teacher(need, g) for s, g in enumerate(spec.guides)}
            steps = solo.table_steps(env, obs, (0, 1, 2, 3), spec.aim, narrows, calls=True, hold=bool(narrows))
            return advance((steps, None))
        narrow = spec.guide and partial(solo_goal.narrow, spec.guide, need)
        return advance((solo.play_steps(env, obs, spec.start.me, spec.aim, spec.keep_at, narrow), None))

    def advance(item):
        steps, choice = item
        try:
            return steps, (next(steps) if choice is None else steps.send(choice)), None
        except StopIteration as done:
            return steps, None, done.value

    with ThreadPoolExecutor(max_workers=threads or os.cpu_count() or 1) as pool:
        live = list(zip(range(len(specs)), pool.map(begin, specs)))
        while live:
            waiting = []
            for i, (steps, ask, trial) in live:
                if ask is None:
                    out[i] = trial
                else:
                    waiting.append((i, steps, ask))
            if not waiting:
                break
            choices = pick([ask for _, _, ask in waiting])
            moved = pool.map(advance, [(steps, c) for (_, steps, _), c in zip(waiting, choices)])
            live = list(zip([i for i, _, _ in waiting], moved))
    return out  # type: ignore[return-value]


def seat_trials(specs: list[Spec], results: list) -> tuple[list[Spec], list[solo.Trial]]:
    """`run_many` の結果を、席ごとの（試行の中身、結果）に開く。卓の4席は、それぞれ1つの試行になる。

    偏らせた手の卓は、偏らせた席だけが「偏り」で、ほかの3席は「配牌」。教師の卓では、狙いに届く最終形が1つもない
    席は、教師として打てていないので、入れない。"""
    flat: list[Spec] = []
    trials: list[solo.Trial] = []
    for spec, result in zip(specs, results):
        if spec.start.table is None:
            flat.append(spec)
            trials.append(result)
            continue
        need = solo.AIM_CLASS[spec.aim]
        for seat, trial in enumerate(result):
            if spec.guides and not (spec.guides[seat].klass >= need).any():
                continue
            plain = spec.kind == "skew" and seat != spec.start.me
            flat.append(replace(spec, seat=seat, kind="deal" if plain else spec.kind))
            trials.append(trial)
    return flat, trials


def at_random(scene: Scene, allowed: list[int], rng: random.Random) -> int:
    """選べる候補から、でたらめに1つ選ぶ。鳴ける場面では、先に、鳴くか見送るかを半々で決め、鳴くときだけ、
    鳴き方と切る牌をでたらめに選ぶ（候補は「鳴いて、この牌を切る」が10個ほどで、見送りは1個。そのまま同じ確率で
    選ぶと、ほぼ必ず鳴くことになり、門前で打てる手が、学習の材料から減る）。"""
    stay = [i for i in allowed if scene.cand_kinds[i] == PASS]
    calls = [i for i in allowed if scene.cand_kinds[i] != PASS]
    if stay and calls:
        return stay[0] if rng.random() < 0.5 else rng.choice(calls)
    return rng.choice(allowed)


def picker(brain: SoloBrain, device, explore: float, rng: random.Random):
    """評価の値がいちばん高い候補を選ぶ。`explore` の割合で、選べる候補からでたらめに選ぶ（教師の回を除く。
    選び方は `at_random`）。"""

    def pick(asks):
        values = brain.values([s for s, _, _ in asks], [c["aim"] for _, _, c in asks], device)
        out = []
        for (scene, allowed, ctx), v in zip(asks, values):
            if rng.random() < explore and not ctx["guided"]:
                out.append(at_random(scene, allowed, rng))
            else:
                out.append(max(allowed, key=lambda i: v[i]))
        return out

    return pick


def specs_of(starts: list[solo.Start], walls: int, base: int, doras: tuple[str, ...] = ("all",)) -> list[Spec]:
    """出発点ごとに、ドラの出し方 `doras` × 山 `walls` 通り × 狙い4つ。狙いどうし・ドラの出し方どうしで、同じ山の
    番号を使う。途中の巡目の出発点は、写した対局のドラの出し方の1通りだけ。"""
    out = []
    for h, start in enumerate(starts):
        for one in [start] if start.scene is not None else [replace(start, doras=d) for d in doras]:
            for k in range(walls):
                out += [Spec(one, base + h * 100_000 + k, aim, start.kind) for aim in range(len(solo.AIMS))]
    return out


def summarize(specs: list[Spec], trials: list[solo.Trial]) -> dict:
    """ドラの出し方ごと・試行の種類（出発点の種類。教師の回は、別にまとめる）ごと・狙いごとのスタッツ。
    割合は、どれも試行の数で割ったもの。卓の試行は、席ごとに開いたもの（`seat_trials`）を渡す。

    win＝狙いどおりの和了、miss＝届く形のテンパイで流局（空振り）、short＝届かない和了を選んだ（制約を破った）、
    tenpai＝最後のツモの前にテンパイ（和了・short を含む）、riichi＝リーチ、
    blind_riichi＝条件のないリーチ（打点の狙いでは、打った時点で、制約を破って終わる）、
    ankan＝暗槓の回数の平均、called＝1つでも鳴いた試行、calls＝鳴いて作った面子の数の平均、
    value＝結果の値の平均、decisions＝判断の数の平均、
    classes＝和了ったときの区分ごとの回数（3900未満、3900以上、7700以上、跳満、倍満以上）、
    win_draws_left＝和了ったときに残っていた自分のツモの数の平均（和了がなければ None）、
    forms＝和了ったときの形の印（役の1つずつと、ドラの枚数）ごとの回数（`solo.FORM_NAMES` の順）。"""
    out: dict = {}
    pairs = [(solo.doras_of(s.start), s, t) for s, t in zip(specs, trials)]
    for doras in solo.DORAS:
        part = [(s, t) for d, s, t in pairs if d == doras]
        if part:
            out[doras] = _by_kind(part)
    return out


def by_seat(specs: list[Spec], trials: list[solo.Trial]) -> dict:
    """名前のある卓（確かめの卓）の数字を、ドラの出し方ごと・卓と席ごと（「東場・東」など）・狙いごとに分ける。
    名前のある卓がなければ、空。中身は、`summarize` の狙い1つぶんと同じ。"""
    out: dict = {}
    for spec, trial in zip(specs, trials):
        if spec.start.name and spec.seat is not None:
            key = f"{spec.start.name}・{solo.SEAT_NAMES[spec.seat]}"
            out.setdefault(solo.doras_of(spec.start), {}).setdefault(key, {}).setdefault(spec.aim, []).append(trial)
    return {
        doras: {key: {solo.AIMS[aim]: _stats(ts) for aim, ts in sorted(aims.items())} for key, aims in seats.items()}
        for doras, seats in out.items()
    }


def _by_kind(pairs: list[tuple[Spec, solo.Trial]]) -> dict:
    """`summarize` の、ドラの出し方1つぶん。"""
    out: dict = {}
    for kind, _ in KINDS:
        if not any(s.kind == kind for s, _ in pairs):
            continue
        out[kind] = {}
        for aim, name in enumerate(solo.AIMS):
            out[kind][name] = _stats([t for s, t in pairs if s.aim == aim and s.kind == kind])
    return out


def _stats(ts: list[solo.Trial]) -> dict:
    """試行 `ts` のスタッツ（`summarize` の、狙い1つぶん）。"""
    wins = [t for t in ts if t.won]
    n = max(len(ts), 1)
    return {
        "trials": len(ts),
        "win": len(wins) / n,
        "miss": sum(t.miss for t in ts) / n,
        "short": sum(t.short for t in ts) / n,
        "tenpai": sum(t.tenpai for t in ts) / n,
        "riichi": sum(t.riichi for t in ts) / n,
        "blind_riichi": sum(t.blind_riichi for t in ts) / n,
        "ankan": sum(t.ankans for t in ts) / n,
        "called": sum(t.calls > 0 for t in ts) / n,
        "calls": sum(t.calls for t in ts) / n,
        "value": sum(t.value for t in ts) / n,
        "decisions": sum(t.n_decisions for t in ts) / n,
        "classes": [sum(t.klass == k for t in wins) for k in range(len(CLASS_NAMES))],
        "win_draws_left": sum(t.draws_left for t in wins) / len(wins) if wins else None,
        "forms": [sum(i in t.forms for t in wins) for i in range(len(solo.FORM_NAMES))],
    }


class Trainer:
    def __init__(self, cfg: SoloConfig, device, log=print):
        self.cfg, self.device, self.log = cfg, device, log
        torch.manual_seed(cfg.seed)
        self.brain = SoloBrain(cfg.width, cfg.layers).to(device)
        self.opt = torch.optim.Adam(self.brain.parameters(), lr=cfg.lr)
        self.rounds = 0
        self.doras = tuple(cfg.doras.split(","))
        if not self.doras or any(d not in solo.DORAS for d in self.doras):
            raise SystemExit(f"doras は、{'・'.join(solo.DORAS)} から選ぶ（コンマで区切る）")
        self.rng = random.Random(cfg.seed)
        self.pool: list[solo.Start] = []  # 途中の巡目の場面の出発点（試行の途中から取ったもの。保存はしない）

    # ---- 保存と読み込み
    def save(self, run: str) -> None:
        os.makedirs(run, exist_ok=True)
        tmp = os.path.join(run, "solo.pt.tmp")
        torch.save(
            {
                "brain": self.brain.state_dict(),
                "opt": self.opt.state_dict(),
                "rounds": self.rounds,
                "cfg": asdict(self.cfg),
            },
            tmp,
        )
        os.replace(tmp, os.path.join(run, "solo.pt"))

    def keep(self, run: str) -> None:
        """今の巡の網を、`keep_every`・`keep_range` に当たれば、別の名前（solo_巡.pt）でも残す（崩れたときに、手前に
        戻れるように）。`save` のあとに呼ぶ。"""
        n, cfg = self.rounds, self.cfg
        low, _, high = cfg.keep_range.partition("-")
        if (cfg.keep_every and n % cfg.keep_every == 0) or (low and int(low) <= n <= int(high)):
            shutil.copyfile(os.path.join(run, "solo.pt"), os.path.join(run, f"solo_{n:04d}.pt"))

    def load(self, run: str, net: str | None = None) -> None:
        """`run` の solo.pt（`net` を渡せば、そのファイル）から、網と回数を読む。

        入力を足す前の網（候補の入力の列が少ない）は、0の列を足して読む。Adam の状態も、同じ形に0で広げる。"""
        d = torch.load(net or os.path.join(run, "solo.pt"), map_location=self.device, weights_only=False)
        # 和了の印の出力がなかった頃の網：ほかの重みはそのまま使い、足した出力は新しく学ぶ。Adam の状態は、重みの
        # 並びの番号で持っていて、並びが今と違うので、読まない（広げもしない）
        missing = [k for k in self.brain.state_dict() if k not in d["brain"]]
        if not all(".form." in k or ".shape." in k or ".odds." in k for k in missing):
            raise SystemExit(f"残してある網の形が、今の網と合わない：{missing}")
        if widen(d["brain"], self.brain.state_dict()) and not missing:
            for i, p in enumerate(self.brain.parameters()):
                state = d["opt"]["state"].get(i, {})
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in state and state[key].shape != p.shape:
                        pad = state[key].new_zeros(p.shape[0], p.shape[1] - state[key].shape[1])
                        state[key] = torch.cat([state[key], pad], 1)
        self.brain.load_state_dict(d["brain"], strict=False)
        if not missing:
            self.opt.load_state_dict(d["opt"])
        self.rounds = d["rounds"]
        self.rng = random.Random(self.cfg.seed * 1_000_003 + self.rounds)

    def reset_odds(self, name: str) -> None:
        """網 `name`（speed・points）の確率の出力の重みを初めの値に戻す（Adam の状態も消す）。ほかの重みは、
        そのまま。"""
        layer = getattr(self.brain, name).odds
        layer.reset_parameters()
        for p in layer.parameters():
            self.opt.state.pop(p, None)

    # ---- 学ぶ
    def fit(self, specs: list[Spec], trials: list[solo.Trial]) -> dict[str, float]:
        """試行の判断の場面に、結果の値と、和了の役・ドラの印と、最終形の印と、確率の出力の正解を付け、選んだ候補の
        ロジットを学ばせる。

        確率の出力の正解：狙いを満たして和了したら1、それ以外は0（`win`）。流局したときにテンパイしていたら1、
        していなければ0（`tenpai`。速度評価モデルだけ。流局で終わった試行だけを学ばせる）。確率の出力は、評価モデルが
        自分で打った回の場面だけから学ばせる（教師の回は、山の並びを見て最終形を選ぶので、ほぼ必ず和了し、ほとんど
        鳴かない。そこから学ぶと、鳴かずに打つ手の和了の確率を高く見すぎる）。

        損失は、値の損失と、2種類の印の損失（それぞれ、印ごとの平均）と、確率の出力の損失の和。網ごとの、それぞれの損失の平均を返す。
        打点の網の値の損失は、教師の回の場面（`points_teach`）と、評価モデルが自分で打った場面（`points_own`）に
        分けたものも返す。網ごとの、勾配の大きさ（縮める前。`_grad` は平均、`_grad_max` は最大）も返す。"""
        rows: dict[bool, list[tuple[Scene, int, int, float, solo.Trial, bool]]] = {True: [], False: []}
        for spec, t in zip(specs, trials):
            for d in t.decisions:
                rows[spec.aim == 0].append(
                    (d.scene, d.chosen, spec.aim, to_unit(t.value, spec.aim), t, spec.kind == "teach")
                )
        losses = {}
        self.brain.train()
        for speed, name in ((True, "speed"), (False, "points")):
            items = rows[speed]
            self.rng.shuffle(items)
            totals, n = [0.0, 0.0, 0.0, 0.0, 0.0], 0
            by_kind = {True: [0.0, 0], False: [0.0, 0]}  # 教師の回の場面か → 値の損失の和、場面の数
            grads: list[float] = []
            for at in range(0, len(items), self.cfg.batch):
                mb = items[at : at + self.cfg.batch]
                logits, forms, shapes, odds = self.brain.outputs([r[0] for r in mb], [r[2] for r in mb], self.device)
                rows_at = torch.arange(len(mb), device=self.device)
                chosen = torch.tensor([r[1] for r in mb], device=self.device)
                target = torch.tensor([r[3] for r in mb], dtype=torch.float32, device=self.device)
                each = bce(logits[rows_at, chosen], target, reduction="none")
                for r, loss in zip(mb, each.detach().float().cpu().tolist()):
                    by_kind[r[5]][0] += loss
                    by_kind[r[5]][1] += 1
                parts = [
                    each.mean(),
                    bce(forms[rows_at, chosen].float(), self._marks([r[4].forms for r in mb], forms.shape[-1])),
                    bce(shapes[rows_at, chosen].float(), self._marks([r[4].shape for r in mb], shapes.shape[-1])),
                    *self._odds_losses(
                        odds[rows_at, chosen].float(), [r[4] for r in mb], [not r[5] for r in mb], speed
                    ),
                ]
                self.opt.zero_grad(set_to_none=True)
                sum(parts).backward()
                grads.append(float(torch.nn.utils.clip_grad_norm_(self.brain.parameters(), 1.0)))
                self.opt.step()
                for i, part in enumerate(parts):
                    totals[i] += float(part.detach()) * len(mb)
                n += len(mb)
            for key, total in zip((name, f"{name}_form", f"{name}_shape", f"{name}_win", f"{name}_tenpai"), totals):
                losses[key] = total / max(n, 1)
            if not speed or not any(r[4].drawn for r in items):
                # 流局したときのテンパイの確率は、速度評価モデルだけが、流局で終わった試行から学ぶ
                del losses[f"{name}_tenpai"]
            if not speed:
                for teach, key in ((True, "points_teach"), (False, "points_own")):
                    if by_kind[teach][1]:  # 教師の回は、まとめて先に学ばせるので、ないまとまりもある
                        losses[key] = by_kind[teach][0] / by_kind[teach][1]
            losses[f"{name}_grad"] = float(np.mean(grads)) if grads else 0.0
            losses[f"{name}_grad_max"] = max(grads, default=0.0)
        self.brain.eval()
        return losses

    def _odds_losses(
        self, odds: torch.Tensor, trials: list[solo.Trial], own: list[bool], speed: bool
    ) -> list[torch.Tensor]:
        """確率の出力（選んだ候補の、`odds`（行の数, ODDS））の損失：狙いを満たして和了する確率と、流局したときに
        テンパイしている確率（速度評価モデルだけ。流局で終わった試行だけ）。どちらも、評価モデルが自分で打った回の
        場面（`own`）だけ。"""
        mine = torch.tensor([float(o) for o in own], device=self.device)
        won = torch.tensor([float(t.won) for t in trials], device=self.device)
        win = (bce(odds[:, 0], won, reduction="none") * mine).sum() / mine.sum().clamp_min(1.0)
        drawn = torch.tensor([float(speed and t.drawn and o) for t, o in zip(trials, own)], device=self.device)
        tenpai = torch.tensor([float(t.drawn_tenpai) for t in trials], device=self.device)
        each = bce(odds[:, 1], tenpai, reduction="none")
        return [win, (each * drawn).sum() / drawn.sum().clamp_min(1.0)]

    def _marks(self, marks: list[tuple[int, ...]], size: int) -> torch.Tensor:
        """印の番号の並び（行ごと）を、0・1の正解（行の数, `size`）にする。"""
        target = torch.zeros(len(marks), size, device=self.device)
        for i, m in enumerate(marks):
            target[i, list(m)] = 1.0
        return target

    def _base(self, round_no: int) -> int:
        """巡 `round_no`（0始まり）の、山の番号の始まり。"""
        return WALL_BASE + (self.cfg.seed * 10_000 + round_no) * 10**7

    def _deals(self, round_no: int, n: int) -> list[solo.Start]:
        """巡 `round_no` の、配牌の出発点 `n` 個（巡の番号だけで決まる）。席は、親から北家まで順に回す。
        副露付き一人麻雀では、卓（4席の手牌）を `n` 個。"""
        if self.cfg.table:
            return [solo.table_of(self._base(round_no) + h, self._wind(round_no, h)) for h in range(n)]
        return [solo.start_of(self._base(round_no) + h, me=(round_no + h) % 4) for h in range(n)]

    def _wind(self, round_no: int, h: int) -> solo.Start | None:
        """巡 `round_no` の `h` 番目の卓の場風を、`south_share` の割合で南場にする（巡と番号だけで決まる）。南場なら、
        場風だけを指定した出発点を返す（`solo.table_of` の `base`）。東場なら None。"""
        south = random.Random(self._base(round_no) + h + 3).random() < self.cfg.south_share
        return solo.Start(round_wind=1) if south else None

    def _teach(self, specs: list[Spec], round_no: int) -> list[Spec]:
        """試行 `specs` に足す、教師の回（打点の狙いだけ。種類は teach で、`Spec.guide` に手引きを持つ）。

        出発点（ドラの出し方ごと）に、その山ぜんぶの最終形を数え上げ（山ごとに1回。狙いどうしで使い回す）、狙い
        ごとに、狙いに届く最終形のある山を `teach` 個まで選ぶ。教師の回は、毎巡、条件を満たすパターンがいちばん
        多く残る牌を切る（solo_goal.py）。途中の巡目の出発点には、足さない。"""
        rng = random.Random(self._base(round_no) + 2)
        groups: dict[int, list[Spec]] = {}
        for spec in specs:
            if spec.start.scene is None:
                groups.setdefault(id(spec.start), []).append(spec)
        out = []
        for group in groups.values():
            start = group[0].start
            walls = sorted({s.wall_seed for s in group})
            if start.table is not None:  # 教師のみの卓：どれかの席に、狙いに届く最終形がある山から選ぶ
                tables = {w: tuple(solo_goal.table_guides(start, w)) for w in walls}
                for aim in range(1, len(solo.AIMS)):
                    need = solo.AIM_CLASS[aim]
                    good = [w for w, gs in tables.items() if any((g.klass >= need).any() for g in gs)]
                    rng.shuffle(good)
                    out += [Spec(start, w, aim, "teach", guides=tables[w]) for w in good[: self.cfg.teach]]
                continue
            found = {w: solo_goal.guide(start, w) for w in walls}
            for aim in range(1, len(solo.AIMS)):
                need = solo.AIM_CLASS[aim]
                picked = solo_goal.teachers(found, need, self.cfg.teach, rng)
                out += [Spec(start, wall, aim, "teach", guide=guide) for wall, guide in picked]
        return out

    def _play(
        self,
        specs: list[Spec],
        explore: float,
        rng: random.Random,
        learn: bool,
        first: int = 0,
        sample: dict[bool, list[tuple[Scene, int]]] | None = None,
    ) -> dict:
        """試行 `specs` を `chunk` 個ずつ打つ。`learn` なら、打ち終えた `chunk` ごとに学ばせる。

        はじめの `first` 個は、ひとまとめで先に打って、先に学ばせる（教師の回。そのあとで、同じ手・同じ山を、
        評価モデルが自分で打つ）。
        学ばせた場面は捨てる（メモリに貯めない）。途中の場面を写した試行は、あとの巡の出発点として取っておく。
        `sample` を渡すと、打った判断の場面と狙いを、網ごとに `PROBE_SCENES` 個まで入れる（網の中を測るため）。
        打つ時間・学ぶ時間・損失と、ドラの出し方ごと・試行の種類ごと・狙いごとの数字を返す。"""
        cfg = self.cfg
        self.brain.eval()
        pick = picker(self.brain, self.device, explore, rng)
        done: list[solo.Trial] = []
        losses: dict[str, list[float]] = {}
        fixed: list[tuple[Scene, int]] = []  # まとまりごとに網の中を測る場面（probe_chunks）
        probes: list[dict] = []
        play_s = fit_s = 0.0
        size = max(1, cfg.chunk // 4) if cfg.table else cfg.chunk  # 卓は、1つで4席ぶん
        cuts = [0] * bool(first) + list(range(first, len(specs), size))
        seen: list[Spec] = []  # 打ち終えた試行（卓は、席ごとに開いたもの）
        for at, end in zip(cuts, [*cuts[1:], len(specs)]):
            t0 = time.perf_counter()
            part, trials = seat_trials(specs[at:end], run_many(specs[at:end], pick, cfg.threads))
            t1 = time.perf_counter()
            if sample is not None:
                for spec, t in zip(part, trials):
                    got = sample.setdefault(spec.aim == 0, [])
                    got += [(d.scene, spec.aim) for d in t.decisions][: PROBE_SCENES - len(got)]
            if learn:
                if cfg.probe_chunks and not fixed:
                    fixed += [(d.scene, s.aim) for s, t in zip(part, trials) if s.aim for d in t.decisions]
                    fixed[:] = fixed[:PROBE_SCENES]
                    probes.append({"teach": None, **self._probe_points(fixed)})
                for k, v in self.fit(part, trials).items():
                    losses.setdefault(k, []).append(v)
                if cfg.probe_chunks and fixed:
                    probes.append({"teach": all(s.kind == "teach" for s in part), **self._probe_points(fixed)})
            play_s += t1 - t0
            fit_s += time.perf_counter() - t1
            for spec, t in zip(part, trials):
                t.decisions = []
                if t.midpoint is not None:
                    self._keep(solo.Start(me=spec.start.me, scene=t.midpoint, kind="mid"))
                    t.midpoint = None
            done += trials
            seen += part
            memory = _memory_gb(self.device)  # MPS の量は、空ける前に測る（最後の chunk のもの）
            if self.device.type == "mps":
                torch.mps.empty_cache()
        shown = self.doras[0]  # 出発点は、ドラの出し方が違うだけのものを、1つにまとめて見せる
        starts = {id(s.start): s.start for s in specs if s.start.scene is not None or s.start.doras == shown}
        row = {
            "play_seconds": round(play_s, 1),
            "memory_gb": memory,
            "starts": [solo.describe(st) for st in starts.values()],
            **summarize(seen, done),
        }
        seats = by_seat(seen, done)
        if seats:
            row["seats"] = seats
        if learn:
            row["fit_seconds"] = round(fit_s, 1)
            row["loss"] = {k: float(max(v) if k.endswith("_max") else np.mean(v)) for k, v in losses.items()}
            if probes:
                row["chunk_probes"] = probes
        return row

    def round(self) -> dict:
        """1巡：出発点を決め、試行を打ち、学ぶ。巡の数字を返す。"""
        cfg = self.cfg
        starts: list[solo.Start] = []
        for h in range(cfg.hands):  # 出発点ごとに、種類をくじで決める（出発点が1つの巡でも、たまに偏らせた手が来る）
            r = self.rng.random()
            if r < cfg.skew_share:
                skewed = solo.skewed_start(self.rng, me=(self.rounds + h) % 4)
                if cfg.table and self._wind(self.rounds, h):
                    skewed = replace(skewed, round_wind=1)
                # 卓では、1席だけを偏らせた手にして、ほかの3席は、その巡の山の番号で配られた手にする
                starts.append(solo.table_of(self._base(self.rounds) + h, skewed) if cfg.table else skewed)
            elif self.pool and r < cfg.skew_share + cfg.mid_share:
                starts.append(self.rng.choice(self.pool))
        starts += self._deals(self.rounds, cfg.hands - len(starts))
        specs = specs_of(starts, cfg.walls, self._base(self.rounds) + 10**6, self.doras)
        for spec in specs:  # 一部の試行で、途中の判断の場面を写して、あとの巡の出発点にする（教師の回からは取らない）
            if not cfg.table and self.rng.random() < cfg.mid_keep:
                spec.keep_at = self.rng.randint(1, 12)
        self.rng.shuffle(specs)
        # 教師は未来のツモを知っているので、値が高めに学ばれるが、自分で打って届かなければ、その結果で直される
        taught = self._teach(specs, self.rounds) if cfg.teach else []
        if cfg.teach_first:
            row = self._play(taught + specs, cfg.explore, self.rng, learn=True, first=len(taught))
        else:
            mixed = taught + specs
            self.rng.shuffle(mixed)
            row = self._play(mixed, cfg.explore, self.rng, learn=True)
        self.rounds += 1
        return {"stage": "round", "round": self.rounds, **row}

    def _keep(self, start: solo.Start) -> None:
        """途中の場面の出発点を、取っておく。上限を超えたら、でたらめに選んだ古いものと入れ替える。"""
        if len(self.pool) < self.cfg.mid_pool:
            self.pool.append(start)
        else:
            self.pool[self.rng.randrange(len(self.pool))] = start

    def _probe_points(self, scenes: list[tuple[Scene, int]]) -> dict:
        return probe(self.brain.points, [s for s, _ in scenes], [a for _, a in scenes], self.device)

    def check(self) -> dict:
        """決まった出発点と山で、でたらめを入れず、学ばせずに打って、ドラの出し方ごと・狙いごとの数字を出す
        （巡ごとに比べられる）。教師の回は、入れない。"""
        cfg = self.cfg
        if cfg.table:  # 卓は、決まった2卓（`solo.CHECK_TABLES`）。山だけを `check_walls` 通りに変える
            starts = list(solo.CHECK_TABLES)
        else:
            starts = [solo.start_of(CHECK_BASE + h, me=h % 4) for h in range(cfg.check_hands)]
        specs = specs_of(starts, cfg.check_walls, CHECK_BASE + 10**6, self.doras)
        sample: dict[bool, list[tuple[Scene, int]]] = {}
        row = self._play(specs, 0.0, random.Random(0), learn=False, sample=sample)
        nets = {}
        for speed, name in ((True, "speed"), (False, "points")):
            got = sample.get(speed, [])
            if got:
                net = self.brain.speed if speed else self.brain.points
                nets[name] = probe(net, [g[0] for g in got], [g[1] for g in got], self.device)
        return {"stage": "check", "round": self.rounds, **row, "nets": nets}

    def replay(self, round_no: int) -> dict:
        """巡 `round_no`（1始まり）の配牌と山を、今の網で、でたらめを入れず、学ばせずに打ち直す。

        その巡の出発点がすべて配牌のとき（`mid_share`・`skew_share` が効かない設定）に、同じ手牌・同じ山になる。
        教師の回は、入れない。"""
        cfg = self.cfg
        deals = self._deals(round_no - 1, cfg.hands)
        specs = specs_of(deals, cfg.walls, self._base(round_no - 1) + 10**6, self.doras)
        row = self._play(specs, 0.0, random.Random(0), learn=False)
        return {"stage": "replay", "round": self.rounds, "of": round_no, **row}


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _memory_gb(device: torch.device) -> dict[str, float]:
    """使ったメモリ（GB）：本体（始めてからの最大）と、MPS が確保している量（MPS のときだけ）。"""
    out = {"process_max": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_UNIT / 1e9, 2)}
    if device.type == "mps":
        out["mps"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    return out


def _line(row: dict) -> str:
    """記録の1行を、読める形にする：見出しの行、出発点（8個まで）、ドラの出し方ごと・試行の種類ごと・狙いごとのスタッツ。"""
    head = f"[{row['stage']} {row['round']}]" + (f" {row['of']}巡目の打ち直し" if "of" in row else "")
    head += f" 打つ {row['play_seconds']}秒"
    head += " メモリ " + "/".join(f"{k} {v}GB" for k, v in row["memory_gb"].items())
    if "loss" in row:
        head += f" 学ぶ {row['fit_seconds']}秒 損失 {row['loss']['speed']:.4f}/{row['loss']['points']:.4f}"
        if "points_own" in row["loss"]:
            head += f"（打点 自分 {row['loss']['points_own']:.4f}"
            head += f" 教師 {row['loss']['points_teach']:.4f}）" if "points_teach" in row["loss"] else "）"
    if "net" in row:
        head += f" 網 {row['net']}"
    lines = [head]
    for name, n in row.get("nets", {}).items():
        layer = " ".join(
            f"層{i} 注意{d['attn']:.2f} 全結合{d['ff']:.2f} 位置の違い{d['spread']:.4f} 共通{d['common']:.2f}"
            for i, d in enumerate(n["layers"])
        )
        lines.append(f"  網 {name} 候補の値の幅 {n['spread']:.4f} ずれ {n['head_bias']:+.3f} {layer}")
    if len(row["starts"]) <= 8:
        lines += [f"  {s}" for s in row["starts"]]
    for doras, kind, label in [(d, k, n) for d in solo.DORAS if d in row for k, n in KINDS if k in row[d]]:
        for name in solo.AIMS:
            r = row[doras][kind][name]
            if not r["trials"]:  # 教師の回は、速度の狙いにはない
                continue
            left = "—" if r["win_draws_left"] is None else f"{r['win_draws_left']:.1f}"
            forms = [f"{n.replace(' ', '')}{c}" for n, c in zip(solo.FORM_NAMES, r["forms"]) if c]
            lines.append(
                f"  ドラ{DORA_NAMES[doras]} {label} {name:8s} 和了 {r['win']:.3f} 空振り {r['miss']:.3f}"
                f" 届かない和了 {r['short']:.3f} テンパイ {r['tenpai']:.3f}"
                f" リーチ {r['riichi']:.3f}（条件なし {r['blind_riichi']:.3f}）"
                f" 暗槓 {r['ankan']:.3f} 鳴いた {r.get('called', 0):.3f} 値 {r['value']:.4f}"
                f" 和了時の残りツモ {left} 区分 {'/'.join(str(c) for c in r['classes'])}"
                f" 役 {' '.join(forms) or '—'}"
            )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run", default=runs.folder(runs.SOLO), help="学習のフォルダ（渡さなければ ~/mahjong-runs/solo）"
    )
    parser.add_argument("--rounds", type=int, default=0, help="巡の数（合計がこの数になるまで）")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="前の中身を ~/mahjong-runs/archive に移して、始め直す")
    parser.add_argument(
        "--reset-odds",
        choices=("speed", "points"),
        help="続きから学ぶときに、その網の確率の出力の重みだけを初めの値に戻す（1回だけ付ける）",
    )
    parser.add_argument("--replay", type=int, help="残してある網で、この巡の配牌と山を打ち直すだけ（学ばせない）")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--net", help="RUN/solo.pt の代わりに読む網のファイル（--check-only と使う）")
    parser.add_argument(
        "--check-only", action="store_true", help="残してある網で、確かめだけをする（学ばせない。記録は probe）"
    )
    for name, value in asdict(SoloConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    cfg = SoloConfig(**{k: getattr(args, k) for k in asdict(SoloConfig())})
    if args.fresh and (args.resume or args.replay or args.check_only):
        raise SystemExit("--fresh は、--resume・--replay・--check-only と一緒に使えない")
    if args.fresh:
        runs.start_over(args.run)
    trainer = Trainer(cfg, _device(args.device), log=lambda m: print(m, flush=True))
    path = os.path.join(args.run, "solo.pt")
    if args.resume or args.replay or args.check_only:
        trainer.load(args.run, args.net)
    elif os.path.exists(path):
        raise SystemExit(f"{path} がすでにある。続きから回すなら --resume、始め直すなら --fresh を付ける")
    if args.reset_odds:
        if not args.resume:
            raise SystemExit("--reset-odds は、--resume と一緒に使う")
        trainer.reset_odds(args.reset_odds)
    runs.keep_output(args.run)
    log_path = os.path.join(args.run, "solo_log.jsonl")

    def write(row: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(_line(row), flush=True)

    if args.replay:
        write(trainer.replay(args.replay))
        return
    if args.check_only:
        # 網の名前は、学習の置き場所の名前も付けて残す（別の学習の網を、同じ条件で並べて比べるとき、見分けるため）
        folder, name = os.path.split(os.path.abspath(args.net or path))
        write({**trainer.check(), "stage": "probe", "net": f"{os.path.basename(folder)}/{name}"})
        return

    publish.write_goal(args.run, args.rounds)
    if trainer.rounds == 0:
        write(trainer.check())
    while trainer.rounds < args.rounds:
        write(trainer.round())
        trainer.save(args.run)
        trainer.keep(args.run)
        if trainer.rounds % cfg.check_every == 0:
            row = trainer.check()
            write(row)
            spread = row["nets"].get("points", {}).get("spread")
            if cfg.watch and spread is not None and spread < cfg.watch:
                shutil.copyfile(path, os.path.join(args.run, f"solo_{trainer.rounds:04d}.pt"))
                print(f"打点の網の候補の値の幅が {spread:.2e}（{cfg.watch} 未満）になったので、止める", flush=True)
                break


if __name__ == "__main__":
    main()
