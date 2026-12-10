"""三人打ちの設定 `SanmaRule`（docs/sanma_zan_design.md 3章）を Python から使う。"""

import pytest

from riichienv import GameRule, KanDora, SanmaRule, WallKind, YakuTable


def test_presets_and_game_rule():
    zan = SanmaRule.preset("zan")
    assert SanmaRule.preset_names() == ["zan"]
    assert zan.starting_score == 50000 and zan.wall == WallKind.Zan
    # 流しの扱いは、いまの本体の流し満貫と同じ（利用者の指示「ほかのルールに準拠で一旦」）
    assert zan.nagashi_dealer_renchan is False and zan.nagashi_honba_increases is True
    assert zan.nagashi_takes_sticks is False and zan.nagashi_tenpai_payments is False
    assert zan.nagashi_adds_honba is False
    assert zan.chip_end_third[7] is None  # ルール表の空欄
    now = SanmaRule.from_game_rule(GameRule.preset("mjsoul"))
    assert now.wall == WallKind.Current and now.is_kokushi_musou_13machi_double
    with pytest.raises(ValueError):
        SanmaRule.preset("tenhou")


def test_construct_with_values_or_names_and_round_trip_json():
    a = SanmaRule(preset="zan", starting_score=40000, bust="BelowZero", nagashi_takes_sticks=True)
    assert a.starting_score == 40000 and a.wall == WallKind.Zan and a.nagashi_takes_sticks is True
    # いまの進行（役の表が Current）は新しい項目を読まないので、変えた値は受け付けない（設計書 3.3）。
    with pytest.raises(ValueError):
        SanmaRule(starting_score=40000)
    with pytest.raises(ValueError):
        SanmaRule(preset="zan", west_round=True)  # ザンルールの進行が読まない項目
    assert SanmaRule(kuikae_forbidden=False).kuikae_forbidden is False
    assert SanmaRule.from_json(a.to_json()) == a
    assert SanmaRule.from_json(SanmaRule.preset("zan").to_json()) == SanmaRule.preset("zan")


def test_wrong_values_are_rejected():
    with pytest.raises(TypeError):
        SanmaRule(no_such_field=1)
    with pytest.raises(TypeError):
        SanmaRule(kan_dora_timing=KanDora.Immediate)  # 四人打ちの設定の列挙
    with pytest.raises(TypeError):
        SanmaRule(wall=YakuTable.Zan)  # 別の項目の列挙
    with pytest.raises(ValueError):
        SanmaRule(wall="NoSuchWall")
    with pytest.raises(ValueError):
        SanmaRule(shiro_pocchi=True)  # 赤が全部でないのに白ポッチ（決まりのない組み合わせ）
