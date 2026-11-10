"""PPO の更新。

- 押し度は、確率で選ぶ行動にしない。更新のたびに、押し引きモデルから押し度を計算し直して、受け取る
  モデル（打牌・鳴き・宣言）の入力に入れる。受け取るモデルの損失の勾配は、押し度を通して押し引き
  モデルの押し度の枝まで流れる。対局中に記録した押し度は、更新では使わない。
- 価値の見積もりは押し引きモデルの別の枝が出し、その損失の勾配は押し度の枝には流れない。
- 有利さの正規化は、判断の種類ごとではなく、集めた判断すべてで行う。
- 1つの手番の判断（九種九牌・カン・リーチ・打牌）は、手番の有利さを共有する。
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .batching import collate_choice, collate_push, decision_scores, is_flag, log_prob_entropy
from .config import AiConfig
from .game import Decision, Game, Segment, Turn
from .models import AiModels


def assign_advantages(game: Game | Segment, cfg: AiConfig) -> None:
    """終わった局の手番ごとに、有利さ（GAE）と価値の目標を付ける。報酬は局の終わりの1回だけ。

    `game` は、1局だけの対局の Game か、東風戦・半荘戦の終わった局（`Segment`）。報酬（その局の結果）は
    前者では局の素点の増減÷1000、後者では前後の最終的なポイントの予測の差で、それぞれ設定の大きさで割る。
    """
    reward = game.reward / game.scale(cfg)
    adv = 0.0
    next_value = 0.0
    for i in reversed(range(len(game.turns))):
        turn = game.turns[i]
        r = reward if i == len(game.turns) - 1 else 0.0
        delta = r + cfg.gamma * next_value - turn.value
        adv = delta + cfg.gamma * cfg.lam * adv
        turn.adv = adv
        turn.ret = adv + turn.value
        next_value = turn.value


def minibatch_loss(models: AiModels, turns: list[Turn], cfg: AiConfig, device) -> tuple[torch.Tensor, dict]:
    """手番の束の損失。`turn.adv` は正規化済みの有利さが入っているものとする。"""
    turns = sorted(turns, key=lambda t: t.cand)
    pushes, values = [], []
    for cand in ("call", "discard"):
        group = [t for t in turns if t.cand == cand]
        if not group:
            continue
        inp = collate_push([t.rec for t in group], cand, device)
        args = (inp.round, inp.players, cand, inp.cand, inp.cand_mask)
        pushes.append(models.push.push(*args))
        values.append(models.push.value(*args))
    push = torch.cat(pushes)
    value = torch.cat(values)
    # 同じ順番（"call" が先）に並べ直す。
    turns = [t for cand in ("call", "discard") for t in turns if t.cand == cand]
    targets = torch.tensor([t.ret for t in turns], dtype=torch.float32, device=device)
    value_loss = ((value - targets) ** 2).mean()

    by_kind: dict[str, list[tuple[int, Decision, Turn]]] = defaultdict(list)
    for pos, turn in enumerate(turns):
        for d in turn.decisions:
            by_kind[d.kind].append((pos, d, turn))
    surrogates, entropies, ratios = [], [], []
    for kind, entries in by_kind.items():
        positions = torch.tensor([e[0] for e in entries], device=device)
        decisions = [e[1] for e in entries]
        inp = collate_choice(kind, [(d.rec, d.sub) for d in decisions], device)
        scores = decision_scores(models, kind, inp, push[positions])
        dtype = torch.float32 if is_flag(kind) else torch.long
        choice = torch.tensor([d.choice for d in decisions], dtype=dtype, device=device)
        old = torch.tensor([d.logp for d in decisions], dtype=torch.float32, device=device)
        adv = torch.tensor([e[2].adv for e in entries], dtype=torch.float32, device=device)
        logp, entropy = log_prob_entropy(kind, scores, choice)
        ratio = torch.exp(logp - old)
        surrogates.append(torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv))
        entropies.append(entropy)
        ratios.append(ratio)
    surrogate = torch.cat(surrogates)
    entropy = torch.cat(entropies).mean()
    ratio = torch.cat(ratios)
    policy_loss = -surrogate.mean()
    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
    info = {
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": (-(ratio.detach().log())).mean().item(),
        "clip_frac": ((ratio.detach() - 1).abs() > cfg.clip).float().mean().item(),
        "push_mean": push.detach().mean().item(),
        "decisions": len(ratio),
    }
    return loss, info


def ppo_update(
    models: AiModels,
    optimizer: torch.optim.Optimizer,
    games: list[Game],
    cfg: AiConfig,
    device,
    rng: np.random.Generator,
) -> dict:
    """終わった局のデータで、`cfg.epochs` 回、PPO で更新する。返り値は、損失などの平均。"""
    for game in games:
        assign_advantages(game, cfg)
    turns = [t for g in games for t in g.turns]
    if not turns:
        return {}
    advs = np.array([t.adv for t in turns for _ in t.decisions], dtype=np.float64)
    mean, std = advs.mean(), advs.std() + 1e-8
    originals = [t.adv for t in turns]
    for t in turns:
        t.adv = (t.adv - mean) / std
    sums: dict[str, float] = defaultdict(float)
    count = 0
    models.train()
    for _ in range(cfg.epochs):
        order = rng.permutation(len(turns))
        for start in range(0, len(turns), cfg.minibatch_turns):
            batch = [turns[i] for i in order[start : start + cfg.minibatch_turns]]
            loss, info = minibatch_loss(models, batch, cfg, device)
            optimizer.zero_grad()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(models.parameters(), cfg.max_grad_norm)
            optimizer.step()
            info["grad_norm"] = float(grad)
            for k, v in info.items():
                sums[k] += v
            count += 1
    for t, a in zip(turns, originals):
        t.adv = a
    models.eval()
    out = {k: v / count for k, v in sums.items() if k != "decisions"}
    out["turns"] = len(turns)
    out["decisions"] = int(sum(len(t.decisions) for t in turns))
    return out
