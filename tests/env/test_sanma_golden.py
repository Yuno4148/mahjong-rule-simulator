"""いまの三人打ちの動きが、保存した記録と1文字も違わないことを確かめる（docs/sanma_zan_design.md 6章）。

三人打ちのルールの項目化（`SanmaRule`）で、今までの設定（天鳳・雀魂のプリセット）での動きを変えていないことの
確かめである。記録は tests/env/data/sanma_golden.json（作り方は tests/env/sanma_golden.py）。いまの動きを
変えるつもりがないのに、この試験が落ちたら、変更の方が間違っている。
"""

import json

from . import sanma_golden as golden


def test_three_player_play_matches_the_recorded_behaviour():
    with open(golden.PATH) as f:
        want = json.load(f)
    assert len(want) == len(golden.MODES) * len(golden.RULES) * len(golden.POLICIES) * golden.SEEDS
    wins = 0
    for mode, rule, policy, seed in golden.all_games(golden.SEEDS):
        game = golden.play(mode, rule, policy, seed)
        del game["log"]
        k = golden.key(mode, rule, policy, seed)
        assert json.loads(json.dumps(game)) == want[k], k
        wins += len(game["wins"])
    assert wins > 500  # アガリ（役と点数の動き）が、十分な数、記録に入っている
