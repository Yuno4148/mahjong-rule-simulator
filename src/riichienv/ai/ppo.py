"""PPO の更新。

- 押し度は、確率で選ぶ行動にしない。更新のたびに、押し引きモデルから押し度を計算し直して、受け取る
  モデル（打牌・鳴き・宣言）の入力に入れる。受け取るモデルの損失の勾配は、押し度を通して押し引き
  モデルの押し度の枝まで流れる。対局中に記録した押し度は、更新では使わない。
- 価値の見積もりは押し引きモデルの別の枝が出し、その損失の勾配は押し度の枝には流れない。
- 有利さの正規化は、判断の種類ごとではなく、集めた判断すべてで行う。
- 1つの手番の判断（九種九牌・カン・リーチ・打牌）は、手番の有利さを共有する。

学習の安定（設計メモ「学習の安定」）：
- ミニバッチごとに、今の重みで方策の動いた量（approx_kl = mean((r - 1) - log r)、r は確率の比）を測る。
  `1.5 × target_kl` を超えたら、そのミニバッチからその回の更新の終わりまで（残りのミニバッチと epoch すべて）、
  方策の損失とエントロピーの項を外し、価値の損失だけで重みを動かす（`early_stop`）。`steps` は方策を動かした
  回数、`value_steps` は価値だけで動かした回数。
- エントロピーの項は、そのミニバッチの全判断のエントロピーの平均（記録の `entropy`）に `ent_coef` をかける。
- 最適化の部品は2つの組に分ける。押し度の枝（`push_net`・`push_head`）は `lr × push_lr_scale`、それ以外
  （価値の枝を含む）は `lr`。
- 損失か勾配のノルムが有限でなくなったら、重みを動かさずに `NonFiniteError` で止める。
- ミニバッチの最後の端数が `minibatch_turns` の半分未満なら、1つ前のミニバッチに混ぜる（`minibatch_bounds`）。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch

from . import memory
from .batching import collate_choice, collate_push, decision_scores, is_flag, log_prob_entropy
from .config import AiConfig
from .game import Decision, Segment, Turn
from .models import AiModels


class NonFiniteError(RuntimeError):
    """損失か勾配のノルムが有限でなくなった（重みは動かしていない）。"""


PUSH_BRANCH = ("push.push_net.", "push.push_head.")  # 押し度の枝のパラメータの名前の始まり


def make_optimizer(models: AiModels, cfg: AiConfig) -> torch.optim.Optimizer:
    """Adam。押し度の枝だけ学習率を下げた、2つの組に分ける（0番が押し度以外、1番が押し度の枝）。"""
    push, other = [], []
    for name, param in models.named_parameters():
        (push if name.startswith(PUSH_BRANCH) else other).append(param)
    return torch.optim.Adam(
        [
            {"params": other, "lr": cfg.lr, "name": "main"},
            {"params": push, "lr": cfg.lr * cfg.push_lr_scale, "name": "push"},
        ]
    )


def set_learning_rates(optimizer: torch.optim.Optimizer, cfg: AiConfig) -> None:
    """設定の学習率を、2つの組に入れ直す（保存から再開したときに、設定の値を使うため）。"""
    optimizer.param_groups[0]["lr"] = cfg.lr
    optimizer.param_groups[1]["lr"] = cfg.lr * cfg.push_lr_scale


def assign_advantages(game: Segment, cfg: AiConfig) -> None:
    """終わった局（`Segment`。局と席ごと）の手番ごとに、有利さ（GAE）と価値の目標を付ける。報酬は局の終わりの1回だけ。

    報酬（その局の結果）は、1局だけの対局ではその席の素点の増減÷1000、東風戦・半荘戦では前後の最終的なポイントの
    予測の差で、それぞれ `Segment.scale_key` の設定の大きさで割る。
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


def minibatch_bounds(n: int, size: int) -> list[tuple[int, int]]:
    """`n` 個の手番を、`size` 個ずつのミニバッチに分ける区間（始め, 終わり）。

    最後の端数が `size` の半分未満なら、1つ前のミニバッチに混ぜる（端数が小さいと、そのミニバッチで測る
    approx_kl がぶれ、`target_kl` による打ち切りの判定もぶれるため）。混ぜた最後のミニバッチは、
    `size` 以上 1.5×`size` 未満になる。全体が `size` 未満なら、ミニバッチは1つ。
    """
    bounds = [(s, min(s + size, n)) for s in range(0, n, size)]
    if len(bounds) >= 2 and bounds[-1][1] - bounds[-1][0] < size / 2:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    return bounds


PUSH_LOW = 0.05  # 押し度がこれ未満・PUSH_HIGH 超の割合を記録する（端に張り付いていないかを見る）
PUSH_HIGH = 0.95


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
    surrogates, entropies, ratios, log_ratios = [], [], [], []
    by_kind_entropy: dict[str, tuple[float, int]] = {}  # 判断の種類ごとの (エントロピーの和, 判断の数)
    for kind, entries in by_kind.items():
        positions = torch.tensor([e[0] for e in entries], device=device)
        decisions = [e[1] for e in entries]
        inp = collate_choice(kind, [(d.rec, d.sub) for d in decisions], device)
        # `push[positions]` は MPS で呼ぶたびに命令の入れ物が残る（PyTorch 2.15 の索引の経路）。index_select は残らない
        scores = decision_scores(models, kind, inp, push.index_select(0, positions))
        dtype = torch.float32 if is_flag(kind) else torch.long
        choice = torch.tensor([d.choice for d in decisions], dtype=dtype, device=device)
        old = torch.tensor([d.logp for d in decisions], dtype=torch.float32, device=device)
        adv = torch.tensor([e[2].adv for e in entries], dtype=torch.float32, device=device)
        logp, entropy = log_prob_entropy(kind, scores, choice)
        log_ratio = logp - old
        ratio = torch.exp(log_ratio)
        surrogates.append(torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv))
        entropies.append(entropy)
        by_kind_entropy[kind] = (entropy.detach().sum().item(), len(decisions))
        ratios.append(ratio)
        log_ratios.append(log_ratio.detach())
    surrogate = torch.cat(surrogates)
    entropy = torch.cat(entropies).mean()  # 全判断の平均（損失にも使う）
    ratio = torch.cat(ratios)
    log_ratio = torch.cat(log_ratios)
    policy_loss = -surrogate.mean()
    value_only = cfg.vf_coef * value_loss
    loss = value_only + policy_loss - cfg.ent_coef * entropy
    info = {
        "value_only": value_only,  # 打ち切った後に使う、価値だけの損失（`ppo_update` が取り出す）
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        # 負にならない形：mean((r - 1) - log r)
        "approx_kl": ((log_ratio.exp() - 1) - log_ratio).mean().item(),
        "clip_frac": ((ratio.detach() - 1).abs() > cfg.clip).float().mean().item(),
        "push_mean": push.detach().mean().item(),
        "push_low_frac": (push.detach() < PUSH_LOW).float().mean().item(),
        "push_high_frac": (push.detach() > PUSH_HIGH).float().mean().item(),
        "decisions": len(ratio),
    }
    for kind, (total, n) in by_kind_entropy.items():
        info[f"ent_sum_{kind}"] = total
        info[f"ent_n_{kind}"] = n
    return loss, info


MPS_CHUNK_TURNS = 112  # MPS のとき、ミニバッチをこの手番の数ずつに分けて計算する（1GiB の塊の確保を避ける大きさ）
VALUE_PARAMS = ("push.value_net.", "push.value_head.")  # 価値の見積もりの枝（押し度の枝と重みを共有しない）
_BY_TURN = ("value_loss", "push_mean", "push_low_frac", "push_high_frac")
_BY_DECISION = ("policy_loss", "entropy", "approx_kl", "clip_frac")


def backward_minibatch(models: AiModels, batch: list[Turn], cfg: AiConfig, device, chunk: int) -> dict:
    """ミニバッチの損失を、`chunk` 手番ずつの束に分けて逆伝播し（勾配は足し合わせる）、ミニバッチ全体の値を返す。

    束ごとの価値の損失は手番の数、方策とエントロピーの項は判断の数の割合で重みを付けるので、勾配は分けないときと
    数学的に同じになる。`chunk` が 0 なら分けない。"""
    parts = [batch[i : i + chunk] for i in range(0, len(batch), chunk)] if chunk else [batch]
    infos = []
    total_dec = sum(len(t.decisions) for t in batch)
    for part in parts:
        loss, info = minibatch_loss(models, part, cfg, device)
        value_only = info.pop("value_only")
        if len(parts) == 1:
            loss.backward()
        else:
            w_t, w_d = len(part) / len(batch), info["decisions"] / total_dec
            (w_t * value_only + w_d * (loss - value_only)).backward()
        infos.append((len(part), info))
    if len(parts) == 1:
        return infos[0][1]
    out: dict = defaultdict(float)
    for n, info in infos:
        for k, v in info.items():
            if k in _BY_TURN:
                out[k] += v * n / len(batch)
            elif k in _BY_DECISION:
                out[k] += v * info["decisions"] / total_dec
            elif k != "loss":
                out[k] += v  # decisions・ent_sum_*・ent_n_*
    out["loss"] = cfg.vf_coef * out["value_loss"] + out["policy_loss"] - cfg.ent_coef * out["entropy"]
    return dict(out)


def _step(models: AiModels, optimizer: torch.optim.Optimizer, cfg: AiConfig, value_only: bool, chunk: int) -> float:
    """勾配を切り詰めて、重みを1回動かす。`value_only` なら価値の枝だけを動かす（方策の損失は価値の枝に
    流れないので、価値の枝の勾配は価値の損失だけのときと同じ）。返り値は勾配のノルム。"""
    if value_only:
        for name, p in models.named_parameters():
            if not name.startswith(VALUE_PARAMS):
                p.grad = None
    grad = float(torch.nn.utils.clip_grad_norm_(models.parameters(), cfg.max_grad_norm))
    if not math.isfinite(grad):
        optimizer.zero_grad()
        raise NonFiniteError(f"勾配のノルムが有限でない（{grad}）。重みは動かしていない")
    optimizer.step()
    if chunk:
        memory.empty_gpu_cache("mps")  # 束ごとに形が変わり、計算グラフが貯まるため
    return grad


def _averages(sums: dict[str, float], count: int) -> dict[str, float]:
    """ミニバッチごとの値の和から平均を作る。判断の種類ごとのエントロピーは、その種類の判断の数で重みを付ける。"""
    out = {k: v / count for k, v in sums.items() if k != "decisions" and not k.startswith(("ent_sum_", "ent_n_"))}
    for key, total in sums.items():
        if key.startswith("ent_sum_"):
            kind = key[len("ent_sum_") :]
            out[f"entropy_{kind}"] = total / sums[f"ent_n_{kind}"]
    return out


def _value_ev(turns: list[Turn], rets: list[float] | None = None) -> float:
    """価値の見積もりの当たり具合：1 − Var(結果 − value) ÷ Var(結果)（分散がなければ 0）。結果は `rets`（省略は ret）"""
    rets = np.array([t.ret for t in turns] if rets is None else rets, dtype=np.float64)
    errs = rets - np.array([t.value for t in turns], dtype=np.float64)
    return float(1 - errs.var() / rets.var()) if rets.var() > 1e-12 else 0.0


def _rate(decisions: list[Decision], kind: str, hit) -> float | None:
    """`kind` の判断のうち、`hit(判断)` が真の割合（その種類の判断がなければ None）。"""
    chosen = [hit(d) for d in decisions if d.kind == kind]
    return sum(chosen) / len(chosen) if chosen else None


def _choice_stats(turns: list[Turn], sums: dict[str, float], epochs: int) -> dict:
    """種類ごとの判断の数（1 epoch ぶん）と、する・鳴くを選んだ割合（見送りは鳴きの最後の候補）。"""
    decisions = [d for t in turns for d in t.decisions]
    out = {f"n_{k}": round(sums[f"ent_n_{k}"] / epochs) for k in ("discard", "call", "riichi", "kan", "kyushu")}
    out["do_rate_riichi"] = _rate(decisions, "riichi", lambda d: d.choice == 1)
    out["do_rate_kyushu"] = _rate(decisions, "kyushu", lambda d: d.choice == 1)
    out["call_rate"] = _rate(decisions, "call", lambda d: d.choice < len(d.sub) - 1)
    return out


def _normalize_advantages(turns: list[Turn]) -> list[float]:
    """有利さを、判断すべてで正規化する（手番に書き込む）。元の値を返す。"""
    advs = np.array([t.adv for t in turns for _ in t.decisions], dtype=np.float64)
    mean, std = advs.mean(), advs.std() + 1e-8
    originals = [t.adv for t in turns]
    for t in turns:
        t.adv = (t.adv - mean) / std
    return originals


def ppo_update(
    models: AiModels,
    optimizer: torch.optim.Optimizer,
    games: list[Segment],
    cfg: AiConfig,
    device,
    rng: np.random.Generator,
) -> dict:
    """終わった局（`Segment`）のデータで、`cfg.epochs` 回、PPO で更新する。返り値は、損失などの平均。

    判断の種類（discard・call・riichi・kan・kyushu）ごとのエントロピーは `entropy_<種類>`（その種類の判断の数で
    重みを付けた平均。その更新に1つもなかった種類は入らない）。
    """
    for game in games:
        assign_advantages(game, cfg)
    turns = [t for g in games for t in g.turns]
    if not turns:
        return {}
    value_ev = _value_ev(turns)
    final = [g.reward / g.scale(cfg) for g in games for _ in g.turns]  # 局の終わりまでの報酬の合計（γ=1）
    originals = _normalize_advantages(turns)
    sums: dict[str, float] = defaultdict(float)
    count = 0  # 測ったミニバッチの数
    moved = [0, 0]  # 重みを動かした回数：[方策を動かした回数, 価値だけで動かした回数]
    grad_sum = 0.0
    last: dict = {}
    early_stop = False
    chunk = MPS_CHUNK_TURNS if torch.device(device).type == "mps" else 0
    models.train()
    try:
        for _ in range(cfg.epochs):
            order = rng.permutation(len(turns))
            for start, end in minibatch_bounds(len(turns), cfg.minibatch_turns):
                batch = [turns[i] for i in order[start:end]]
                optimizer.zero_grad()
                info = backward_minibatch(models, batch, cfg, device, chunk)
                count += 1
                last = info
                for k, v in info.items():
                    sums[k] += v
                if not math.isfinite(info["loss"]):
                    optimizer.zero_grad()
                    raise NonFiniteError(f"損失が有限でない（{info['loss']}）。重みは動かしていない")
                if cfg.target_kl > 0 and info["approx_kl"] > 1.5 * cfg.target_kl:
                    early_stop = True  # 方策の動いた量が大きい：ここから先は価値の損失だけで動かす
                grad = _step(models, optimizer, cfg, early_stop, chunk)
                moved[early_stop] += 1
                grad_sum += grad
    finally:
        for t, a in zip(turns, originals):
            t.adv = a
        models.eval()
    out = _averages(sums, count)
    steps, value_steps = moved
    out["grad_norm"] = grad_sum / sum(moved) if sum(moved) else 0.0
    out["final_approx_kl"] = last["approx_kl"]
    out["final_clip_frac"] = last["clip_frac"]
    out["early_stop"] = early_stop
    out["steps"] = steps
    out["value_steps"] = value_steps
    out.update(_choice_stats(turns, sums, cfg.epochs), value_ev=value_ev, value_ev_final=_value_ev(turns, final))
    out["turns"] = len(turns)
    out["decisions"] = int(sum(len(t.decisions) for t in turns))
    return out
