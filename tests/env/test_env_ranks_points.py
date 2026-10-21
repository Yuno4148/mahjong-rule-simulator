import pytest

from riichienv import GameRule, RiichiEnv


class TestRiichiEnvRanksPoints:
    def test_ranks_distinct(self):
        env = RiichiEnv(seed=42)
        env.reset(scores=[30000, 20000, 40000, 10000])
        # P2: 40000 (1st)
        # P0: 30000 (2nd)
        # P1: 20000 (3rd)
        # P3: 10000 (4th)
        assert env.ranks() == [2, 3, 1, 4]

    def test_ranks_ties(self):
        env = RiichiEnv(seed=42)
        env.reset(oya=0, scores=[25000, 25000, 25000, 25000])
        assert env.ranks() == [1, 2, 3, 4]

        env.reset(oya=1, scores=[25000, 25000, 25000, 25000])
        assert env.ranks() == [1, 2, 3, 4]

        env.reset(oya=0, scores=[30000, 30000, 20000, 20000])
        # P0 and P1 tie for 1st/2nd. P0 (index 0) wins tie.
        # P2 and P3 tie for 3rd/4th. P2 (index 2) wins tie.
        assert env.ranks() == [1, 2, 3, 4]

    def test_ranks_ties_shared_when_rule_splits(self):
        env = RiichiEnv(seed=42, rule="wrc")
        env.reset(oya=0, scores=[30000, 30000, 20000, 20000])
        assert env.ranks() == [1, 1, 3, 3]

    def test_points_tenhou_has_no_rank_points(self):
        # Tenhou preset: return score 30000, no rank points.
        env = RiichiEnv(seed=42)
        env.reset(oya=0, scores=[35000, 25000, 25000, 15000])
        assert env.points() == [5.0, -5.0, -5.0, -15.0]

    @pytest.mark.parametrize(
        ("preset", "expected"),
        [
            ("saikouisen", [40.0, 10.0, -20.0, -50.0]),
            ("kyoukai", [60.0, 10.0, -20.0, -50.0]),
            ("wrc", [25.0, 5.0, -15.0, -35.0]),
            # Renmei: two players float (40000 and 30000): +8 / +4 / -4 / -8.
            ("renmei", [18.0, 4.0, -14.0, -28.0]),
        ],
    )
    def test_points_follow_rule(self, preset, expected):
        env = RiichiEnv(seed=42, rule=preset)
        env.reset(oya=0, scores=[40000, 30000, 20000, 10000])
        assert env.points() == expected

    def test_points_tie_split(self):
        env = RiichiEnv(seed=42, rule="saikouisen")
        env.reset(oya=0, scores=[40000, 30000, 30000, 20000])
        # 2nd and 3rd split (+10 - 10) / 2 = 0.
        assert env.points() == [40.0, 0.0, 0.0, -40.0]

    def test_points_custom_uma(self):
        rule = GameRule(uma=[50, 10, -10, -50], return_score=25000)
        env = RiichiEnv(seed=42, rule=rule)
        env.reset(oya=0, scores=[35000, 25000, 25000, 15000])
        assert env.points() == [60.0, 10.0, -10.0, -60.0]

    def test_points_takes_no_rule_name(self):
        env = RiichiEnv(seed=42)
        env.reset()
        with pytest.raises(TypeError):
            env.points("basic")
