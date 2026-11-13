"""成績の式（payoff.py）と、対局の記録・再生（record.py）のテスト。PyTorch が入っていないときは飛ばす。"""

import copy
import json
import os

import pytest

torch = pytest.importorskip("torch")

from riichienv import RiichiEnv  # noqa: E402
from riichienv.ai import game as ai_game  # noqa: E402
from riichienv.ai import record as rec_mod  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.game import Game  # noqa: E402
from riichienv.ai.models import AiModels  # noqa: E402
from riichienv.ai.payoff import TENHOU_TABLE, payoff, payoff_name  # noqa: E402
from riichienv.ai.runner import Actor, Runner  # noqa: E402
from riichienv.ai.seating import LATEST, MACHINE  # noqa: E402

from .conftest import NORM, cfg_of  # noqa: E402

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


def seating(kyoku_no):
    # 学ぶ側（席0）は常に最新。最新・過去の世代・全ツッパの機械を、局ごとに入れ替える。
    return [(LATEST, 7, MACHINE, LATEST), (LATEST, MACHINE, LATEST, 7), (LATEST, LATEST, 7, MACHINE)][kyoku_no % 3]


def play_recorded(tmp_path, monkeypatch, mode, seeds):
    monkeypatch.setattr(ai_game, "RiichiEnv", SpyEnv)
    SpyEnv.spies = []
    torch.manual_seed(0)
    cfg = cfg_of()
    latest, other = AiModels(cfg), AiModels(cfg).eval()
    writer = Capture(str(tmp_path / "records"), 2)
    for seed in seeds:
        game = Game(seed, 0, NORM, mode, "tenhou", seating=seating, keep_turns=False, recorder=writer)
        actor = Actor(latest, "cpu", torch.Generator().manual_seed(seed), False, gens={7: other})  # 確率どおりに選ぶ
        Runner(actor, 1, lambda i, g=game: g if i == 0 else None).pump()
    return writer, SpyEnv.spies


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


@pytest.mark.parametrize("mode,seeds", [("4p-east", (1, 2, 3)), ("4p-half", (4, 5))])
def test_replay_rebuilds_the_same_observations_log_and_result(tmp_path, monkeypatch, mode, seeds):
    writer, spies = play_recorded(tmp_path, monkeypatch, mode, seeds)
    assert len(writer.records) == len(spies) == len(seeds)
    compared = rinshan = 0
    for record, spy in zip(writer.records, spies, strict=True):
        assert record["payoff"] == "tenhou-dan10-houou/1" and record["version"] == rec_mod.VERSION
        assert all(k["seats"][0] == LATEST for k in record["kyokus"])
        assert not ({"tokens", "obs", "mjai_log"} & set(record))
        replayed, last = {}, None
        for step in rec_mod.replay(record):
            last = step.env
            for seat, o in step.obs.items():
                if seat in step.actions:
                    tokens = last.ai_tokens(o)
                    replayed[(step.index, seat)] = {k: v for k, v in tokens.items() if isinstance(v, bytes)}
        # 対局のときに作った入力は、再生した観測から作った入力と、すべての判断の場面で一致する。
        # （局の始まりに、動かない席の観測から作った入力は、再生にはない。局の数だけ）
        seen = [(n, s, t) for n, s, t in spy.tokens if (n, s) in replayed]
        assert len(spy.tokens) - len(seen) <= len(record["kyokus"])
        assert all(t == replayed[(n, s)] for n, s, t in seen)
        compared += len(seen)
        assert last.mjai_log == spy.env.mjai_log
        assert record["final"]["scores"] == list(spy.env.scores()) and record["final"]["ranks"] == spy.env.ranks()
        assert record["final"]["payoff"] == payoff(spy.env, "tenhou", mode)
        rinshan += check_hidden_tiles(last.mjai_log)
    assert compared > 300 and rinshan > 0


def test_changed_action_or_result_stops_the_replay(tmp_path, monkeypatch):
    writer, _ = play_recorded(tmp_path, monkeypatch, "4p-east", (1,))
    record = writer.records[0]
    assert sum(1 for _ in rec_mod.replay(record)) == len(record["steps"])
    bad = copy.deepcopy(record)
    want = next(a for step in bad["steps"] for a in step.values() if a["type"] == "dahai")
    want["pai"] = "?"
    with pytest.raises(rec_mod.ReplayError):
        list(rec_mod.replay(bad))
    bad = copy.deepcopy(record)
    bad["final"]["scores"][0] += 100
    with pytest.raises(rec_mod.ReplayError):
        list(rec_mod.replay(bad))
    bad = copy.deepcopy(record)
    del bad["steps"][-1]
    with pytest.raises(rec_mod.ReplayError):
        list(rec_mod.replay(bad))


def test_records_roundtrip_through_files_and_export_mjai(tmp_path, monkeypatch):
    writer, spies = play_recorded(tmp_path, monkeypatch, "4p-east", (1, 2, 3))
    folder = tmp_path / "records"
    names = sorted(os.listdir(folder))
    assert names == ["records_000000.jsonl.gz", "records_000001.jsonl.gz"]  # 1つのファイルに2対局
    read = [r for n in names for r in rec_mod.read_records(str(folder / n))]
    assert read == writer.records
    again = rec_mod.RecordWriter(str(folder), 2)  # 作り直すと、最後のファイルの続きから足す
    again.write(read[0])
    assert sorted(os.listdir(folder)) == names
    assert len(list(rec_mod.read_records(str(folder / names[-1])))) == 2
    out = tmp_path / "game.jsonl"
    rec_mod.write_mjai_log(read[0], str(out))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x) for x in lines] == spies[0].env.mjai_log


def test_default_config_writes_no_record_and_keeps_the_result(tmp_path):
    cfg = AiConfig()
    assert cfg.record is False and rec_mod.writer_from(cfg, str(tmp_path)) is None
    assert rec_mod.writer_from(cfg_of(record=True), str(tmp_path)).folder == str(tmp_path / "records")
    results = []
    for recorder in (None, rec_mod.RecordWriter(str(tmp_path / "records"), 5)):
        torch.manual_seed(0)
        game = Game(3, 0, NORM, "4p-east", "tenhou", seating=seating, keep_turns=False, recorder=recorder)
        actor = Actor(AiModels(cfg_of()), "cpu", torch.Generator().manual_seed(0), False, gens={7: AiModels(cfg_of())})
        Runner(actor, 1, lambda i, g=game: g if i == 0 else None).pump()
        results.append((game.result.delta, game.result.final_points, game.result.rank, game.result.kyokus))
    assert results[0] == results[1]
    assert os.listdir(tmp_path / "records") == ["records_000000.jsonl.gz"]
