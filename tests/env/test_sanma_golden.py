"""いまの三人打ちの動きが、保存した記録と1文字も違わないことを確かめる（docs/sanma_zan_design.md 6章）。

三人打ちのルールの項目化（`SanmaRule`）で、今までの設定（天鳳・雀魂のプリセット）での動きを変えていないことの
確かめである。記録は tests/env/data/sanma_golden.json（作り方は tests/env/sanma_golden.py）。いまの動きを
変えるつもりがないのに、この試験が落ちたら、変更の方が間違っている。

この試験は、組み込み済みの本体（`_riichienv` の共有ライブラリ）で動く。Rust のソースを変えたのに組み込み直して
いないと、変更を確かめないまま通ってしまうので、ソースの方が新しければ落とす。
"""

import json
import os
from pathlib import Path

from riichienv import _riichienv

from . import sanma_golden as golden

ROOT = Path(__file__).resolve().parents[2]


def test_the_installed_engine_is_built_from_the_current_source():
    built = os.path.getmtime(_riichienv.__file__)
    sources = [
        p
        for d in ("riichienv-core", "riichienv-python")
        for pattern in ("src/**/*.rs", "src/data/*", "Cargo.toml")
        for p in (ROOT / d).glob(pattern)
    ] + [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    newest = max(sources, key=os.path.getmtime)
    assert os.path.getmtime(newest) <= built, (
        f"{newest} が、組み込み済みの本体より新しい（maturin develop で組み込み直す）"
    )


def test_three_player_play_matches_the_recorded_behaviour(tmp_path):
    with open(golden.PATH) as f:
        want = json.load(f)
    assert len(want) == len(golden.MODES) * len(golden.RULES) * len(golden.POLICIES) * golden.SEEDS
    wins = 0
    for mode, rule, policy, seed in golden.all_games(golden.SEEDS):
        game = golden.play(mode, rule, policy, seed)
        log = game.pop("log")
        k = golden.key(mode, rule, policy, seed)
        got = json.loads(json.dumps(game))
        if got != want[k]:
            dump = tmp_path / "log.json"
            dump.write_text(json.dumps(log, ensure_ascii=False, indent=0))
            raise AssertionError(f"{k}：記録と違う（この対局の本体の記録：{dump}）\n記録：{want[k]}\nいま：{got}")
        wins += len(game["wins"])
    assert wins > 500  # アガリ（役と点数の動き）が、十分な数、記録に入っている
