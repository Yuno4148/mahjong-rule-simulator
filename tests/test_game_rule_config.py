import json

import pytest

from riichienv import GameRule, KanDora, MultipleRon, Renhou, RiichiEnv, RiichiWithoutDraw

PRESETS = ["renmei", "saikouisen", "kyoukai", "wrc", "tenhou", "mjsoul"]


def test_preset_names():
    assert GameRule.preset_names() == PRESETS


@pytest.mark.parametrize("name", PRESETS)
def test_preset_matches_default_constructor(name):
    assert GameRule.preset(name) == getattr(GameRule, f"default_{name}")()


def test_unknown_preset():
    with pytest.raises(ValueError, match="unknown rule preset"):
        GameRule.preset("nonexistent")


@pytest.mark.parametrize("name", PRESETS)
def test_json_round_trip(name, tmp_path):
    rule = GameRule.preset(name)
    assert GameRule.from_json(rule.to_json()) == rule

    path = tmp_path / f"{name}.json"
    rule.save(path)
    assert GameRule.load(path) == rule
    assert json.loads(path.read_text())["starting_score"] == rule.starting_score


def test_partial_json_uses_tenhou_values():
    rule = GameRule.from_json('{"ura_dora": false}')
    assert not rule.ura_dora
    rule.ura_dora = True
    assert rule == GameRule.default_tenhou()


def test_invalid_json():
    with pytest.raises(ValueError, match="invalid GameRule"):
        GameRule.from_json('{"double_wind_pair_fu": "four"}')
    with pytest.raises(ValueError, match="unknown field"):
        GameRule.from_json('{"sanchaho_is_draw": false}')
    with pytest.raises(ValueError, match="noten_penalty"):
        GameRule(noten_penalty=1000)


def test_env_rejects_unsplittable_rule():
    rule = GameRule.default_tenhou()
    rule.honba_points = 1000
    with pytest.raises(ValueError, match="honba_points"):
        RiichiEnv(seed=1, rule=rule)


def test_kwargs_override_tenhou_values():
    rule = GameRule(
        starting_score=30000,
        multiple_ron=MultipleRon.Atamahane,
        kan_dora="Immediate",
        floating_uma=[[0, 0, 0, 0], [12, -1, -3, -8], [8, 4, -4, -8], [8, 3, 1, -12], [0, 0, 0, 0]],
    )
    assert rule.starting_score == 30000
    assert rule.multiple_ron == MultipleRon.Atamahane
    assert rule.kan_dora == KanDora.Immediate
    assert rule.floating_uma[1] == [12, -1, -3, -8]
    assert rule.riichi_without_draw == RiichiWithoutDraw.Forbidden
    assert GameRule() == GameRule.default_tenhou()


def test_unknown_kwarg():
    with pytest.raises(TypeError, match="no field 'sanchaho'"):
        GameRule(sanchaho=True)


def test_custom_rule_from_preset(tmp_path):
    rule = GameRule.preset("renmei")
    rule.ura_dora = True
    rule.uma = [20, 10, -10, -20]
    rule.floating_uma = None
    path = tmp_path / "custom.json"
    rule.save(path)
    loaded = GameRule.load(path)
    assert loaded.ura_dora
    assert loaded.uma == [20, 10, -10, -20]
    assert loaded.floating_uma is None
    assert not loaded.aka_dora


def test_renhou_setting():
    assert GameRule.default_wrc().renhou == Renhou.Mangan
    assert GameRule.default_tenhou().renhou == Renhou.Disabled
    assert GameRule(renhou=Renhou.Baiman).renhou == Renhou.Baiman
    assert GameRule(renhou="Yakuman").renhou == Renhou.Yakuman
