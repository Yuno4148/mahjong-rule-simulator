"""対局AI（第1段階）の学習の仕組み。PyTorch が入っていないときは飛ばす。"""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from riichienv import ActionType, RiichiEnv  # noqa: E402
from riichienv.ai import batching  # noqa: E402
from riichienv.ai import game as ai_game  # noqa: E402
from riichienv.ai import models as models_mod  # noqa: E402
from riichienv.ai import train as train_mod  # noqa: E402
from riichienv.ai.checkpoint import TrainState, load_checkpoint, restore, save_checkpoint  # noqa: E402
from riichienv.ai.config import AiConfig  # noqa: E402
from riichienv.ai.features import (  # noqa: E402
    CALL_DIM,
    DISCARD_DIM,
    DISCARD_RIICHI_POSSIBLE,
    KAN_DIM,
    PLAYER_DIM,
    ROUND_DIM,
    Normalizer,
    ObsRec,
)
from riichienv.ai.models import AiModels, TokenEncoder, padded_batch, padded_tokens  # noqa: E402
from riichienv.ai.normalize import measure  # noqa: E402
from riichienv.ai.ppo import (  # noqa: E402
    MPS_CHUNK_TURNS,
    assign_advantages,
    backward_minibatch,
    make_optimizer,
    minibatch_loss,
    ppo_update,
)
from riichienv.ai.runner import Actor, Runner, make_game_factory  # noqa: E402

from .conftest import NORM, cfg_of, fake_update, prepare, small_models  # noqa: E402

CFG = cfg_of()


def play(models, n=6, greedy=False, seed=0, with_games=False):
    """`n` 局の対局を打つ。返り値は、終わった局の `Segment`（`with_games` なら、終わった Game も）。"""
    ended = []
    runner = Runner(
        Actor(models, "cpu", torch.Generator().manual_seed(seed), greedy),
        4,
        make_game_factory(CFG, NORM, seed, n),
        on_game=ended.append,
    )
    units = runner.pump()
    return (units, ended) if with_games else units


def test_tokens_shapes_and_riichi_flag():
    env = RiichiEnv(game_mode="4p-single", seed=1, rule="tenhou")
    obs = env.reset()
    seen_riichi = False
    while not env.done():
        actions = {}
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            rec = ObsRec.from_tokens(env.ai_tokens(o), NORM)
            assert rec.round.shape == (ROUND_DIM,) and rec.players.shape == (4, PLAYER_DIM)
            assert rec.discard.shape[1:] == (DISCARD_DIM,) and rec.call.shape[1:] == (CALL_DIM,)
            assert rec.kan.shape[1:] == (KAN_DIM,)
            if any(a.action_type == ActionType.RIICHI for a in legal):
                seen_riichi = True
                assert (rec.discard[:, DISCARD_RIICHI_POSSIBLE] > 0.5).any()
            actions[pid] = env.zentsuppa_action(o)
        obs = env.step(actions)
    assert seen_riichi


def test_model_output_shapes():
    m = small_models(CFG)
    b = 3
    r, p = torch.zeros(b, ROUND_DIM), torch.zeros(b, 4, PLAYER_DIM)
    d, dm = torch.randn(b, 5, DISCARD_DIM), torch.ones(b, 5, dtype=torch.bool)
    dm[0, 3:] = False
    k, km = torch.randn(b, 2, KAN_DIM), torch.ones(b, 2, dtype=torch.bool)
    c, cm = torch.randn(b, 4, CALL_DIM), torch.ones(b, 4, dtype=torch.bool)
    push = m.push.push(r, p, "discard", d, dm)
    assert push.shape == (b,) and ((push > 0) & (push < 1)).all()
    assert m.push.value(r, p, "call", c, cm).shape == (b,)
    assert m.discard(p, d, dm, push).shape == (b, 5)
    assert m.call(r, p, c, cm, push).shape == (b, 4)
    for kind in ("riichi", "kyushu"):
        assert m.declare(kind, r, p, d, dm, push).shape == (b,)
    kan = m.declare("kan", r, p, d, dm, push, k, km)
    assert kan.shape == (b, 3) and (kan[:, 0] == 0).all()


def test_linear_inputs_are_contiguous(monkeypatch):
    # MPS は、線形の計算の入力が連続した並びでないとき、形ごとに計算グラフを作る（メモリの断片化のもと）
    m, b = small_models(CFG), 3
    r, p = torch.zeros(b, ROUND_DIM), torch.zeros(b, 4, PLAYER_DIM)
    d, dm = torch.randn(b, 5, DISCARD_DIM), torch.ones(b, 5, dtype=torch.bool)
    seen, linear = [], torch.nn.functional.linear

    def spy(x, *a, **k):
        seen.append(x.is_contiguous())
        return linear(x, *a, **k)

    monkeypatch.setattr(torch.nn.functional, "linear", spy)
    push = m.push.push(r, p, "discard", d, dm)
    m.discard(p, d, dm, push)
    assert seen and all(seen)


def test_padded_sizes_follow_the_steps():
    assert [padded_batch(b) for b in (1, 16, 17, 65, 112, 113)] == [16, 16, 32, 112, 112, 224]
    assert models_mod.PAD_BATCH_STEPS[-1] == MPS_CHUNK_TURNS
    assert [padded_tokens("discard", n) for n in (1, 14)] == [14, 14]
    assert [padded_tokens("call", n) for n in (1, 17, 51)] == [16, 32, 64]
    assert padded_tokens("kan", 1) == 4 and padded_tokens("player", 4) == 4


def _all_outputs(m, gen):
    """5つの頭の出力を、候補の数がふぞろい（候補1つの行を含む）な束3で出す。"""
    b = 3
    r, p = torch.randn(b, ROUND_DIM, generator=gen), torch.randn(b, 4, PLAYER_DIM, generator=gen)
    d, c, k = (torch.randn(b, n, dim, generator=gen) for n, dim in ((5, DISCARD_DIM), (3, CALL_DIM), (2, KAN_DIM)))
    dm = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    cm, km = dm[:, :3], dm[:, :2]
    push = m.push.push(r, p, "discard", d, dm)
    return [
        push,
        m.push.value(r, p, "discard", d, dm),
        m.push.push(r, p, "call", c, cm),
        m.push.value(r, p, "call", c, cm),
        m.discard(p, d, dm, push),
        m.call(r, p, c, cm, push),
        m.declare("riichi", r, p, d, dm, push),
        m.declare("kyushu", r, p, d, dm, push),
        m.declare("kan", r, p, d, dm, push, k, km),
    ]


def test_padding_keeps_outputs_and_gradients(monkeypatch):
    # 形を段に詰めても、出力と勾配は詰めないときと同じ（足した位置と足した束の行は、マスクで外して頭の後で切る）
    m = small_models(CFG)
    m.train()

    def run(pad):
        monkeypatch.setattr(TokenEncoder, "pad_shapes", pad)
        m.zero_grad(set_to_none=True)
        outs = _all_outputs(m, torch.Generator().manual_seed(0))
        w = torch.Generator().manual_seed(1)
        sum(((o.clamp(min=-1e3)) * torch.randn(o.shape, generator=w)).sum() for o in outs).backward()
        return outs, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    (out0, grad0), (out1, grad1) = run(False), run(True)
    assert [o.shape for o in out0] == [o.shape for o in out1]
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(out0, out1, strict=True))
    assert grad0.keys() == grad1.keys()
    assert all(torch.isfinite(grad1[n]).all() and torch.allclose(grad0[n], grad1[n], atol=1e-5) for n in grad0)


def test_padding_keeps_minibatch_gradients(monkeypatch):
    models = small_models(CFG)
    turns = [t for g in play(models, n=8) for t in g.turns][:64]
    rng = np.random.default_rng(0)
    for t in turns:
        t.adv, t.ret = float(rng.standard_normal()), float(rng.standard_normal())

    def run(pad):
        monkeypatch.setattr(TokenEncoder, "pad_shapes", pad)
        models.zero_grad(set_to_none=True)
        info = backward_minibatch(models, turns, CFG, "cpu", 7)
        return info, {n: p.grad.clone() for n, p in models.named_parameters() if p.grad is not None}

    (info0, grad0), (info1, grad1) = run(False), run(True)
    assert grad0.keys() == grad1.keys()
    assert all(torch.allclose(grad0[n], grad1[n], atol=1e-5) for n in grad0)
    assert all(info0[k] == pytest.approx(info1[k], rel=1e-4, abs=1e-6) for k in info0)


def test_padding_only_when_training_on_mps_and_shapes_are_steps(monkeypatch):
    m, seen, encode = small_models(CFG), [], torch.nn.TransformerEncoder.forward

    def spy(self, src, *a, **k):
        seen.append(tuple(src.shape[:2]))  # (列, 束)
        return encode(self, src, *a, **k)

    monkeypatch.setattr(torch.nn.TransformerEncoder, "forward", spy)
    for mode in (m.train, m.eval):
        mode()
        _all_outputs(m, torch.Generator().manual_seed(0))
    assert all(b == 3 for _, b in seen)  # CPU：自動では詰めない（学習の状態でも eval でも）
    seen.clear()
    monkeypatch.setattr(TokenEncoder, "pad_shapes", True)
    _all_outputs(m, torch.Generator().manual_seed(0))
    # 列 = まとめ1 + 局1 + 各者4（打牌は各者4だけ）+ 刻みの倍数の候補
    assert set(seen) == {(20, 16), (22, 16), (19, 16), (24, 16)}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS がない")
def test_mps_training_pads_and_does_not_empty_cache(monkeypatch):
    cpu = small_models(CFG)
    mps = small_models(CFG).to("mps")
    mps.load_state_dict(cpu.state_dict())
    turns = [t for g in play(cpu, n=8) for t in g.turns][:64]
    rng = np.random.default_rng(0)
    for t in turns:
        t.adv, t.ret = float(rng.standard_normal()), float(rng.standard_normal())
    calls = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append(1))
    grads = []
    for models, device, chunk in ((cpu, "cpu", 0), (mps, "mps", MPS_CHUNK_TURNS)):
        models.train()
        models.zero_grad(set_to_none=True)
        backward_minibatch(models, turns, CFG, device, chunk)
        grads.append({n: p.grad.cpu() for n, p in models.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert all(torch.allclose(grads[0][n], grads[1][n], atol=1e-4) for n in grads[0])
    optimizer = make_optimizer(mps, CFG)
    ppo_update(mps, optimizer, play(cpu, n=4), CFG, "mps", np.random.default_rng(0))
    assert not calls


def test_sampling_and_kan_none_is_zero():
    gen = torch.Generator().manual_seed(0)
    # 「しない」は0に固定。候補の点数が十分低ければ、ほぼ必ずしない。候補が0を超えれば、評価ではそのカン。
    scores = torch.tensor([[0.0, -20.0, -20.0], [0.0, 3.0, -1.0], [0.0, -1e9, -1e9]])
    choice, _ = batching.choose("kan", scores, gen, greedy=True)
    assert choice.tolist() == [0, 1, 0]
    counts = np.zeros(3)
    for _ in range(200):
        c, _ = batching.choose("kan", scores[:1], gen, greedy=False)
        counts[c[0]] += 1
    assert counts[0] == 200
    # する・しない：確率どおりに選ぶ。
    flag = torch.full((2000,), 1.0986)  # sigmoid = 0.75
    c, _ = batching.choose("riichi", flag, gen, greedy=False)
    assert abs(c.mean() - 0.75) < 0.05
    assert batching.choose("riichi", torch.tensor([0.1, -0.1]), gen, greedy=True)[0].tolist() == [1, 0]
    # 対数確率
    logp, _ = batching.log_prob_entropy("kan", scores[:1], torch.tensor([0]))
    assert logp.item() == pytest.approx(0.0, abs=1e-6)


def test_games_are_legal_and_decisions_are_recorded():
    segments, games = play(small_models(CFG), n=6, with_games=True)
    assert len(games) == 6 and len(segments) == 6  # 1局だけの対局：学ぶ側1席の Segment が1つずつ
    assert len({g.learner for g in games}) > 1
    kinds = set()
    for g in games:
        assert g.result is not None
    for s in segments:
        for t in s.turns:
            assert t.decisions  # 判断のない手番は記録に入れない
            kinds |= {d.kind for d in t.decisions}
            assert 0.0 <= t.push <= 1.0
    assert "discard" in kinds


def test_push_is_asked_once_per_turn_and_forced_discard():
    models = small_models(CFG)
    counts = {"push": 0, "choice": 0}
    forced = []
    orig = Actor.answer

    def spy(self, requests):
        for r in requests:
            counts["push" if isinstance(r, ai_game.PushReq) else "choice"] += 1
        return orig(self, requests)

    Actor.answer = spy
    try:
        segments, games = play(models, n=10, seed=3, with_games=True)
    finally:
        Actor.answer = orig
    turns = sum(len(s.turns) for s in segments)
    assert counts["push"] == turns  # 押し度のお願いは手番ごとに1回
    assert counts["choice"] == sum(s.n_decisions() for s in segments)
    # 鳴いた後の打牌は判断に入らない：鳴いた回数だけ、打牌の判断が少ない。
    for g in games:
        assert g.result.calls >= 0
        forced.append(g.result.calls)
    assert sum(forced) > 0


def test_forced_discard_after_call():
    g = ai_game.Seat(0, NORM)
    g._pending_discard = 42

    class A:
        def __init__(self, tile):
            self.action_type, self.tile = ActionType.DISCARD, tile

    assert g._forced_discard([A(1), A(42)]).tile == 42
    assert g._pending_discard is None


def test_ppo_update_runs_and_gradients_flow():
    models = small_models(CFG)
    games = play(models, n=8)
    for g in games:
        assign_advantages(g, CFG)
    turns = [t for g in games for t in g.turns]
    assert turns
    opt = make_optimizer(models, CFG)
    info = ppo_update(models, opt, games, CFG, "cpu", np.random.default_rng(0))
    assert np.isfinite(info["loss"]) and info["turns"] == len(turns)

    # 受け取るモデルの損失の勾配は、押し度を通して押し引きモデルの押し度の枝に届く。
    def grads(loss_fn):
        models.zero_grad()
        loss_fn().backward()
        push = [p.grad is not None and p.grad.abs().sum() > 0 for p in models.push.push_net.parameters()]
        value = [p.grad is not None and p.grad.abs().sum() > 0 for p in models.push.value_net.parameters()]
        return any(push), any(value)

    for t in turns:
        t.adv = 1.0
    batch = turns[:64]

    # 方策の損失だけ（価値と押し度の枝の勾配を分けて見る）
    def policy_only():
        loss, _ = minibatch_loss(models, batch, AiConfig(**{**CFG.__dict__, "vf_coef": 0.0, "ent_coef": 0.0}), "cpu")
        return loss

    push_grad, value_grad = grads(policy_only)
    assert push_grad and not value_grad

    # 価値の損失だけ：価値の枝には勾配が流れ、押し度の枝（と押し度の頭）には流れない。
    def value_only():
        inp = batching.collate_push([t.rec for t in batch if t.cand == "discard"], "discard", "cpu")
        value = models.push.value(inp.round, inp.players, "discard", inp.cand, inp.cand_mask)
        return (value**2).mean()

    push_grad, value_grad = grads(value_only)
    assert not push_grad and value_grad
    assert models.push.push_head.weight.grad is None


def test_chunked_backward_matches_unchunked():
    # MPS で束に分けて逆伝播しても、勾配とミニバッチ全体の値は、分けないときと同じになる。
    models = small_models(CFG)
    games = play(models, n=8)
    turns = [t for g in games for t in g.turns][:64]
    rng = np.random.default_rng(0)
    for t in turns:
        t.adv, t.ret = float(rng.standard_normal()), float(rng.standard_normal())

    def run(chunk):
        models.zero_grad(set_to_none=True)
        info = backward_minibatch(models, turns, CFG, "cpu", chunk)
        return info, {n: p.grad.clone() for n, p in models.named_parameters() if p.grad is not None}

    (info0, grad0), (info1, grad1) = run(0), run(7)
    assert grad0.keys() == grad1.keys()
    assert all(torch.allclose(grad0[n], grad1[n], atol=1e-5) for n in grad0)
    assert info0.keys() == info1.keys()
    assert all(info0[k] == pytest.approx(info1[k], rel=1e-4, abs=1e-6) for k in info0)


def test_confirm_halves_the_level_each_time_and_stops(tmp_path, monkeypatch):
    # 半荘戦の評価で水準を下回ったら、新しい山で確かめ直す。k 回目は水準÷2^k。下回れば止める理由が入る。
    eval_path = str(tmp_path / "eval.jsonl")
    trainer = SimpleNamespace(cfg=cfg_of(stop_alpha=0.025, confirm_games=8), eval_path=eval_path, significant=None)
    trainer.infer_models = trainer.normalizer = trainer.infer_device = None
    seeds = []

    def fake_eval(models, cfg, norm, device, games, seed, mode):
        seeds.append(seed)
        return {"rank_mean": 2.3, "rank_p": 0.008}

    monkeypatch.setattr(train_mod, "run_evaluation", fake_eval)
    confirm = train_mod.Trainer.confirm_if_significant
    assert confirm(trainer, {"half": {"rank_p": 0.03}}) is None  # 水準より大きい：確かめ直さない
    first = confirm(trainer, {"half": {"rank_p": 0.01}})
    assert first["k"] == 1 and first["level"] == 0.0125 and first["significant"]
    train_mod._append(eval_path, {"confirm": first})
    trainer.significant = None
    second = confirm(trainer, {"half": {"rank_p": 0.01}})
    assert second["k"] == 2 and not second["significant"] and trainer.significant is None  # 0.008 > 0.00625
    assert seeds[1] - seeds[0] == 8  # 毎回、使っていない山


def test_machine_opponents_use_the_evaluation_seating(tmp_path, monkeypatch):
    fake_update(monkeypatch)
    seen = []
    original = train_mod.make_game_factory
    monkeypatch.setattr(train_mod, "make_game_factory", lambda *a, **k: seen.append(k["mixed"]) or original(*a, **k))
    for who in ("self", "machine"):
        train_mod.train(cfg_of(train_opponents=who), prepare(tmp_path / who), max_updates=1, log=lambda *_: None)
    assert seen == [True, False]  # machine：学ぶ側1人と全ツッパの機械3人（評価と同じ席の決め方）


def test_save_and_resume(tmp_path):
    models = small_models(CFG)
    opt = make_optimizer(models, CFG)
    games = play(models, n=6)
    gen, rng = torch.Generator().manual_seed(5), np.random.default_rng(5)
    ppo_update(models, opt, games, CFG, "cpu", rng)
    state = TrainState(updates=3, games_started=17, games=12, decisions=99, elapsed=1.5)
    path = os.path.join(tmp_path, "c.pt")
    save_checkpoint(path, models, opt, CFG, Normalizer(score=123.0), state, gen, rng)
    payload = load_checkpoint(path)
    assert payload["normalizer"]["score"] == 123.0 and "commit" in payload
    models2 = AiModels(CFG)
    opt2 = make_optimizer(models2, CFG)
    gen2, rng2 = torch.Generator(), np.random.default_rng(0)
    state2 = restore(payload, models2, opt2, gen2, rng2)
    assert state2 == state
    for a, b in zip(models.state_dict().values(), models2.state_dict().values()):
        assert torch.equal(a, b)
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    assert torch.equal(gen.get_state(), gen2.get_state())
    assert rng.random() == rng2.random()


def test_normalization_measure_small():
    n = measure("tenhou", games=2)
    assert n.score > 1000 and n.riichi_sticks > 0 and n.honba > 0
    assert set(n.stats["modes"]) == {"4p-east", "4p-half"}
