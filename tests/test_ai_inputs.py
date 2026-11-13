"""本番のモデルの入力（本体の `ai_inputs` と、inputs.py）の確かめ。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riichienv import ActionType, RiichiEnv  # noqa: E402
from riichienv import _riichienv as core  # noqa: E402
from riichienv.ai import inputs as ip  # noqa: E402

WINS = {ActionType.TSUMO, ActionType.RON}


def _key(a):
    return (int(a.action_type), a.tile, tuple(sorted(a.consume_tiles)))


def _play(seed: int, mode: str, pick, check):
    """候補を `pick(scene, info)` で選んで最後まで打つ。判断の場面ごとに `check(env, obs, scene, info)`。"""
    env = RiichiEnv(game_mode=mode, seed=seed, rule="tenhou")
    obs = env.reset()
    pending: dict[int, int] = {}
    steps = 0
    while not env.done() and steps < 5000:
        steps += 1
        actions = {}
        for pid in sorted(obs):
            o = obs[pid]
            legal = o.legal_actions()
            if not legal:
                continue
            win = next((a for a in legal if a.action_type in WINS), None)
            if win is not None:
                actions[pid] = win
                continue
            if pid in pending and any(a.action_type == ActionType.DISCARD for a in legal):
                tile = pending.pop(pid)
                actions[pid] = next(a for a in legal if a.action_type == ActionType.DISCARD and a.tile == tile)
                continue
            pending.pop(pid, None)
            if len(legal) == 1:
                actions[pid] = legal[0]
                continue
            scene, info = ip.scene_of(env, o)
            check(env, o, scene, info)
            i = pick(scene, info)
            first, second = info["first"][i], info["second"][i]
            if second is not None:
                pending[pid] = second
            keys = {_key(a): a for a in legal}
            actions[pid] = keys[_key(first)]
        obs = env.step(actions)
    assert env.done()
    return env


def test_layout_groups_cover_tokens():
    for kind in ip.KINDS:
        at = 0
        for _, s, n in ip.LAYOUT[kind]["groups"]:
            assert s == at
            at += n
        assert at == ip.DIMS[kind]


@pytest.mark.parametrize("mode", ["4p-east", "4p-half"])
def test_candidates_are_legal_and_playable(mode):
    rng = np.random.default_rng(0)
    seen = {"scenes": 0, "riichi": 0, "calls": 0}

    def check(env, obs, scene, info):
        seen["scenes"] += 1
        legal_actions = [a for a in obs.legal_actions() if a.action_type not in WINS]
        assert {_key(a) for a in info["first"]} <= {_key(a) for a in legal_actions}
        # 同じ種類の写し（赤でもツモ切りでもないもの）は、1つの候補にまとまる。
        kind = lambda a: (int(a.action_type), None if a.tile is None else a.tile // 4)  # noqa: E731
        assert {kind(a) for a in legal_actions} <= {kind(a) for a in info["first"]}
        assert scene.n_cands == len(info["first"]) >= 1
        for arr in (scene.round, scene.players, scene.discards, scene.melds, scene.kinds, scene.cand):
            assert np.isfinite(arr).all()
            assert np.abs(arr).max(initial=0) <= 20
        assert scene.discards.shape[0] == sum(len(d) for d in obs.discards)
        assert scene.melds.shape[0] == sum(len(m) for m in obs.melds)
        riichi_legal = any(a.action_type == ActionType.RIICHI for a in obs.legal_actions())
        assert riichi_legal == bool((scene.cand_kinds == ip.RIICHI).any())
        seen["riichi"] += int(riichi_legal)
        seen["calls"] += int((scene.cand_kinds == ip.PASS).any())

    shanten = ip.group_slices("cand", {"state"})[0].start

    def pick(scene, info):
        # 向聴数のいちばん小さい候補（同じならリーチ、それ以外はでたらめ）。鳴きは半分の割合で見送る。
        if (scene.cand_kinds == ip.PASS).any() and rng.random() < 0.5:
            return scene.n_cands - 1
        key = scene.cand[:, shanten] - 0.01 * (scene.cand_kinds == ip.RIICHI) + 1e-3 * rng.random(scene.n_cands)
        return int(np.argmin(key))

    for seed in range(2):
        _play(seed, mode, pick, check)
    assert seen["scenes"] > 50 and seen["riichi"] > 0 and seen["calls"] > 0


def test_same_seed_same_inputs_and_batch():
    got = []

    def check(env, obs, scene, info):
        got.append(scene)

    for _ in range(2):
        got.clear()
        _play(3, "4p-east", lambda s, i: 0, check)
        if not hasattr(test_same_seed_same_inputs_and_batch, "first"):
            test_same_seed_same_inputs_and_batch.first = list(got)
    first = test_same_seed_same_inputs_and_batch.first
    assert len(first) == len(got)
    for a, b in zip(first, got):
        assert np.array_equal(a.cand, b.cand) and np.array_equal(a.kinds, b.kinds)
    t = ip.batch(got[:16], drop={"cand.riichi_conditions", "players.conditions"})
    assert t["cand"].shape[0] == 16 and t["cand_mask"].any(1).all()
    sl = ip.group_slices("players", {"conditions"})[0]
    assert float(t["players"][..., sl].abs().sum()) == 0.0


def test_layout_is_exposed():
    assert core.ai_inputs_layout()["cand"]["dim"] == ip.DIMS["cand"]
