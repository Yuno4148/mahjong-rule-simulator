"""成績の式（payoff.py）と、対局の記録・再生（record.py）のテスト。PyTorch が入っていないときは飛ばす。"""

import copy
import json

import pytest

torch = pytest.importorskip("torch")

from riichienv import RiichiEnv  # noqa: E402
from riichienv.ai import record as rec_mod  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402, F401
from riichienv.ai.payoff import TENHOU_TABLE, payoff, payoff_name  # noqa: E402

# ---- 成績の式 ----


class FakeEnv:
    def __init__(self, ranks):
        self._ranks = ranks

    def ranks(self):
        return self._ranks

    def points(self):
        raise AssertionError("天鳳は素点を数えない")


def test_tenhou_payoff_matches_hand_counted_examples():
    assert payoff(FakeEnv([2, 1, 4, 3]), "tenhou", "4p-east") == [30, 60, -120, 0]
    assert payoff(FakeEnv([3, 4, 1, 2]), "tenhou", "4p-half") == [0, -180, 90, 45]
    for length, total in (("east", -30), ("half", -45)):
        assert sum(TENHOU_TABLE[length]) == total
        assert sum(payoff(FakeEnv([4, 2, 1, 3]), "tenhou", f"4p-{length}")) == total
    # 場風ではなく対局の長さで引く（東風戦が南入しても東風戦の表）
    assert payoff(FakeEnv([1, 2, 3, 4]), "tenhou", "4p-east")[3] == -120


def test_tenhou_tie_goes_to_the_seat_closest_to_the_first_dealer():
    for oya in (0, 1, 3):
        env = RiichiEnv(seed=42, rule="tenhou")
        env.reset(oya=oya, scores=[30000, 30000, 20000, 20000])
        assert payoff(env, "tenhou", "4p-half") == [90, 45, 0, -180]
        assert payoff(env, "tenhou", "4p-half") == [TENHOU_TABLE["half"][r - 1] for r in env.ranks()]


@pytest.mark.parametrize("rule", ["renmei", "saikouisen", "kyoukai", "wrc"])
def test_pro_rules_return_the_core_points(rule):
    env = RiichiEnv(game_mode="4p-half", seed=1, rule=rule)
    env.reset(scores=[30000, 20000, 40000, 10000])
    assert payoff(env, rule, "4p-half") == [float(p) for p in env.points()]
    assert payoff_name(rule) == "core-points/1" and payoff_name("tenhou") == "tenhou-dan10-houou/1"


def test_mjsoul_and_single_game_raise():
    env = RiichiEnv(game_mode="4p-half", seed=1, rule="tenhou")
    with pytest.raises(ValueError):
        payoff(env, "mjsoul", "4p-half")
    with pytest.raises(ValueError):
        payoff_name("mjsoul")
    with pytest.raises(ValueError):
        payoff(env, "tenhou", "4p-single")


# ---- 記録と再生 ----


class SpyEnv:
    """本体を包み、歩の番号と、入力（トークン）を作るたびの (歩, 席, 中身) を控える。"""

    spies: list = []

    def __init__(self, *a, **k):
        self.env, self.n, self.tokens = RiichiEnv(*a, **k), 0, []
        SpyEnv.spies.append(self)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, actions):
        self.n += 1
        return self.env.step(actions)

    def ai_tokens(self, obs):
        out = self.env.ai_tokens(obs)
        self.tokens.append((self.n, obs.player_id, {k: v for k, v in out.items() if isinstance(v, bytes)}))
        return out


class Capture(rec_mod.RecordWriter):
    def __init__(self, *a):
        super().__init__(*a)
        self.records = []

    def write(self, record):
        self.records.append(copy.deepcopy(record))
        super().write(record)


def check_hidden_tiles(log):
    """全員の配牌と、すべてのツモ牌（嶺上牌を含む）が、伏せ字なしで入っている。"""
    rinshan, pending = 0, None
    for e in log:
        if e["type"] == "start_kyoku":
            assert len(e["tehais"]) == 4 and all(len(h) == 13 and "?" not in h for h in e["tehais"])
        elif e["type"] == "tsumo":
            assert e["pai"] != "?"
            if pending is not None:
                assert e["actor"] == pending
                rinshan, pending = rinshan + 1, None
        elif e["type"] in ("ankan", "kakan", "daiminkan"):
            pending = e["actor"]
        elif e["type"] in ("dahai", "hora", "end_kyoku"):
            pending = None
    return rinshan


# ---- GUI の「牌譜を見る」に出す ----


def play_recorded(folder, seed=7, mode="4p-single", rule="tenhou"):
    """本体だけで、各席がいつも最初の合法な行動を選ぶ対局を打ち、記録を残す（席1が最新の重みの席という印を付ける）。
    終わった本体を返す。"""
    writer = rec_mod.RecordWriter(str(folder), 10)
    env = RiichiEnv(game_mode=mode, seed=seed, rule=rule)
    obs = env.reset()
    game = writer.open_game(seed, mode, rule)
    game.kyoku(["machine", rec_mod.LATEST, "machine", "machine"])
    while not env.done():
        actions = {s: o.legal_actions()[0] for s, o in obs.items()}
        game.step(actions, env.rule.aka_dora)
        obs = env.step(actions)
    game.finish(env, rule)
    return env


def test_gui_logs_carry_the_whole_log_and_the_latest_seat_result(tmp_path):
    """記録は、GUI の一覧の1件（game_store.ts の SavedGame の形）になる。牌譜は本体の牌譜そのもので、手前の席は
    最新の重みの席、順位とポイントはその席の本体の値。一覧のファイルには、記録の順に並ぶ。"""
    env = play_recorded(tmp_path / "records")
    path = next((tmp_path / "records").iterdir())
    out = tmp_path / rec_mod.GUI_LOGS
    assert rec_mod.write_gui_logs([str(path)], str(out)) == 1
    [game] = json.loads(out.read_text(encoding="utf-8"))
    keys = {"started", "ruleName", "rule", "mode", "seat", "seed", "log", "done", "rank", "points"}
    assert set(game) == keys
    assert [json.loads(line) for line in game["log"]] == env.mjai_log
    assert game["seat"] == 1 and game["rank"] == env.ranks()[1] and game["points"] == pytest.approx(env.points()[1])
    assert game["ruleName"] == "天鳳" and game["mode"] == "4p-single" and game["done"] is True
    assert json.loads(game["rule"]) == json.loads(rec_mod.GameRule.preset("tenhou").to_json())
    assert game["started"].endswith("Z")
