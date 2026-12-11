"""四人打ちの対局AIの入力が、保存した記録と1つも違わないことを確かめる（docs/sanma_zan_ai_design.md 6.3）。

記録は tests/env/data/ai_golden.json（作り方は tests/env/ai_golden.py）。組み込み済みの本体がソースより古いときの
確かめは、tests/env/test_sanma_golden.py が行う。
"""

import json

import pytest

from . import ai_golden as golden


@pytest.mark.parametrize(("mode", "rule", "seed"), list(golden.all_games()))
def test_four_player_ai_inputs_match_the_record(mode, rule, seed):
    with open(golden.PATH) as f:
        want = json.load(f)
    got = golden.play(mode, rule, seed)
    assert got == want[golden.key(mode, rule, seed)]
