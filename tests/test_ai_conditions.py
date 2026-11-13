"""The condition calculator and the round progress, against the engine's own rounds."""

import json
import time

import numpy as np
import pytest

from riichienv import GameRule, RiichiEnv
from riichienv import _riichienv as core

COLS = {}


def decode(d):
    """The int32 table of `ai_conditions` as an array, with the column names kept in COLS."""
    COLS.update({name: i for i, name in enumerate(d["columns"])})
    return np.frombuffer(d["table"], dtype="<i4").reshape(d["rows"], len(d["columns"]))


def cols(table, prefix):
    return table[:, [COLS[f"{prefix}{i}"] for i in range(4)]]


def conditions(scores, oya=0, wind=0, honba=0, sticks=0, mode=2, preset="tenhou"):
    rule = GameRule.preset(preset)
    return core.ai_conditions(scores, oya, wind, honba, sticks, mode, rule), rule


def test_table_shape_and_groups():
    d, _ = conditions([25000] * 4)
    table = decode(d)
    assert d["rows"] == 368 and table.shape == (368, 34)
    groups = np.frombuffer(d["groups"], dtype="<i4").reshape(17, 2)
    assert groups[:, 1].sum() == 368 and groups[16].tolist() == [352, 16]
    # Ron of a non-dealer from a non-dealer (seat 1 from seat 2): 22 payments, 1,000 first.
    start, n = groups[1 * 4 + 2]
    assert n == 22 and table[start, COLS["delta1"]] == 1000 and table[start + n - 1, COLS["delta1"]] == 64000
    assert [d["draw_group"], d["current_ranks"]] == [16, [1, 2, 3, 4]]
    assert np.frombuffer(d["views"][0]["ranks"], dtype="<i4").shape == (368,)


def test_fit_and_entry_with_current_values():
    d, rule = conditions([25000] * 4)
    args = ([25000] * 4, 0, 0, 0, 0, 2, rule)
    start = np.frombuffer(d["groups"], dtype="<i4").reshape(17, 2)[1 * 4 + 2][0]
    assert core.ai_condition_fit(*args, 1, 2, 2, 60) == start + 9
    assert core.ai_condition_fit(*args, 1, 2, 1, 20) is None
    env = RiichiEnv(game_mode="4p-half", seed=1)
    env.reset()
    now = env.ai_conditions_now()
    same = core.ai_conditions(env.scores(), env.oya, env.round_wind, env.honba, env.riichi_sticks, 2, env.rule)
    assert now["table"] == same["table"] and now["views"][0]["gaps"] == same["views"][0]["gaps"]
    three = RiichiEnv(game_mode="3p-red-half", seed=1)
    three.reset()
    with pytest.raises(ValueError):
        three.ai_conditions_now()


def test_round_progress_of_an_observation():
    env = RiichiEnv(game_mode="4p-half", seed=1)
    obs = env.reset()
    for o in obs.values():
        p = core.ai_round_progress(o)
        assert sum(p["remaining_draws"]) == p["wall_remaining"]
        assert p["haitei_seat"] == (o.current_player + p["wall_remaining"]) % 4
        assert p["ippatsu"] == [False] * 4


def one_call_time():
    d, rule = conditions([25000] * 4)
    t = time.perf_counter()
    core.ai_conditions([25000] * 4, 0, 0, 0, 0, 2, rule)
    return time.perf_counter() - t


def test_one_call_is_fast():
    assert one_call_time() < 0.5


WINDS = {"E": 0, "S": 1, "W": 2, "N": 3}


class Round:
    def __init__(self, ev):
        self.scores, self.oya, self.honba = ev["scores"], ev["oya"], ev["honba"]
        self.wind, self.sticks, self.events = WINDS[ev["bakaze"]], ev["kyotaku"], []


def check_round(env, mode, r):
    """The row of the table (rebuilt with the riichi sticks paid) that the real result falls on."""
    riichi = [e["actor"] for e in r.events if e["type"] == "reach_accepted"]
    horas = [e for e in r.events if e["type"] == "hora"]
    draws = [e for e in r.events if e["type"] == "ryukyoku"]
    if len(horas) > 1 or (draws and draws[0]["reason"] != "exhaustive_draw"):
        return "skipped"
    if horas:
        h = horas[0]
        payers = sum(1 for x in h["deltas"] if x < 0)
        if payers != (3 if h["actor"] == h["target"] else 1):
            return "skipped"
        group, deltas = h["actor"] * 4 + h["target"], h["deltas"]
    else:
        group, deltas = 16, draws[0]["deltas"]
    scores = [s - 1000 * riichi.count(i) for i, s in enumerate(r.scores)]
    d = core.ai_conditions(scores, r.oya, r.wind, r.honba, r.sticks + len(riichi), mode, env.rule)
    table = decode(d)
    start, n = np.frombuffer(d["groups"], dtype="<i4").reshape(17, 2)[group]
    rows = table[start : start + n]
    rows = rows[(cols(rows, "delta") == deltas).all(axis=1)]
    assert len(rows), (group, deltas)
    if env.done():
        want = [e for e in rows if e[COLS["game_end"]] == 1 and cols(e[None], "end_score")[0].tolist() == env.scores()]
    else:
        nxt = [env.round_wind, env.oya, env.honba, env.riichi_sticks]
        want = [
            e
            for e in rows
            if e[COLS["game_end"]] == 0
            and e[[COLS[k] for k in ("next_round_wind", "next_oya", "next_honba", "next_sticks")]].tolist() == nxt
            and cols(e[None], "score")[0].tolist() == env.scores()
        ]
    assert want, (group, deltas, env.scores())
    return "compared"


def play(preset, mode_name, mode, seed):
    env = RiichiEnv(game_mode=mode_name, seed=seed, rule=preset)
    obs = env.reset()
    seen, current, result = 0, None, {"compared": 0, "skipped": 0}
    for _ in range(50000):
        log = env.mjai_log
        for raw in log[seen:]:
            e = json.loads(raw) if isinstance(raw, str) else raw
            if e["type"] in ("start_kyoku", "end_game") and current is not None:
                result[check_round(env, mode, current)] += 1
                current = None
            if e["type"] == "start_kyoku":
                current = Round(e)
            elif current is not None:
                current.events.append(e)
        seen = len(log)
        if env.done():
            break
        actions = {pid: env.zentsuppa_action(o) for pid, o in obs.items() if o.legal_actions()}
        obs = env.step(actions)
    assert env.done()
    return result


@pytest.mark.parametrize(
    ("preset", "mode_name", "mode"),
    [("tenhou", "4p-half", 2), ("tenhou", "4p-east", 1), ("mjsoul", "4p-half", 2), ("renmei", "4p-east", 1)],
)
def test_rows_match_the_engine(preset, mode_name, mode):
    total = {"compared": 0, "skipped": 0}
    for seed in (1, 2):
        for k, v in play(preset, mode_name, mode, seed).items():
            total[k] += v
    assert total["compared"] >= 10
