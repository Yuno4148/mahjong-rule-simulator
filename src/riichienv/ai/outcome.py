"""最終的なポイントの予測のモデル（段階2）。

局の始まりの時点の、残りの局数・場風・本場・供託・4人の持ち点（親と席の順が分かる形）から、4人それぞれの
最終的なポイント（素点＋順位点。本体の `points()`）の見込みを出す。数層の全結合の小さなモデルで、
東風戦と半荘戦を1つのモデルで扱う（残りの局数で見分ける）。

学ばせるデータは、学習と同じ席の決め方（最新の重みと、RUN/generations の過去の世代の重みを混ぜる。
`seating.decide_seats`）で、天鳳の東風戦と半荘戦を打たせた記録である。各局の始まりの時点の入力と、対局の終わりの
実際の最終的なポイントの組を集め、4つの席それぞれから見た形にして使う（席を回した4通り）。
~~学ぶ側1人と全ツッパの機械3人で打たせた記録~~（2026-11-11 改訂：学習の相手が自分と同じモデルになったため、
予測のデータも同じ相手で集める）。

段階2の間は固定する。作り直すときは、このコマンドをもう一度実行する。

    python -m riichienv.ai.outcome --run RUN [--games 20000] [--設定の名前 値 ...]

RUN の checkpoint.pt の重み（段階1で学んだ打ち手）で打たせる。なければ、学んでいない重みで打たせる。
結果は RUN/outcome.pt（重みと設定と正規化の値）と、RUN/outcome.json（損失などの記録）に保存する。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .checkpoint import load_checkpoint, resolve_device, resolve_rollout_device, save_cpu
from .config import OUTCOME_SEED_STRIDE, AiConfig, add_config_arguments, config_from_args, without_workplace
from .features import OUTCOME_DIM, KyokuStart, Normalizer, outcome_features
from .generations import GenerationPool, list_generations, pick_generations
from .lock import EXIT_LOCKED, LockedError, RunLock, add_lock_argument
from .models import AiModels
from .runner import Actor, Runner, make_game_factory
from .seating import SeatContext


class OutcomeModel(nn.Module):
    """全結合の層を重ねたもの。出力は4人の最終的なポイントを `scale` で割った値。"""

    def __init__(self, hidden: int = 128, layers: int = 3, scale: float = 20.0):
        super().__init__()
        self.hidden, self.layers, self.scale = hidden, layers, scale
        dims = [OUTCOME_DIM] + [hidden] * layers
        parts: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            parts += [nn.Linear(a, b), nn.GELU()]
        self.body = nn.Sequential(*parts)
        self.head = nn.Linear(hidden, 4)

    @classmethod
    def from_config(cls, cfg: AiConfig) -> OutcomeModel:
        return cls(cfg.outcome_hidden, cfg.outcome_layers, cfg.outcome_scale)

    def forward(self, x: Tensor) -> Tensor:
        """学ばせる側の出力（最終的なポイント ÷ scale）。(B, 4)：自分・下家・対面・上家の順。"""
        return self.head(self.body(x))

    @torch.no_grad()
    def predict(self, x: Tensor) -> Tensor:
        """最終的なポイントの見込み。(B, 4)"""
        return self.forward(x) * self.scale


# ---- データ ----


@dataclass
class Collected:
    """データ集めで残す、終わった対局1つぶん：各局の始まりの状態と、最終的なポイント（絶対の席の順）だけ。"""

    seed: int
    starts: list[KyokuStart]
    final_abs: list[float]


def make_samples(games, normalizer: Normalizer, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """終わった対局から、(入力, 目標) を作る。各局の始まりを、4つの席から見た形にする。

    目標は、その席から見た4人の実際の最終的なポイントを `scale` で割った値。
    `games` は `starts` と `final_abs` を持つもの（`Collected`、または終わった Game）。
    """
    total = sum(len(g.starts) * 4 for g in games)
    x = np.zeros((total, OUTCOME_DIM), np.float32)
    y = np.zeros((total, 4), np.float32)
    row = 0
    for g in games:
        final = np.array(g.final_abs, dtype=np.float32)
        for start in g.starts:
            for me in range(4):
                x[row] = outcome_features(start, me, normalizer)
                y[row] = np.roll(final, -me) / scale
                row += 1
    return x, y


def collect_games(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int,
    seed_base: int,
    log=print,
    update: int = 0,
    gens: dict[int, AiModels] | None = None,
) -> list[Collected]:
    """現在の打ち手で、東風戦と半荘戦を `games` 局打たせ、`Collected`（局の始まりの状態と最終的なポイント）を返す。

    席の決め方は学習と同じ（`mixed=True`）：`gens`（{世代の番号: モデル}）があれば、最新の重みに混ぜる。なければ
    4席とも最新。終わった対局の Game は貯めない（1つ終わるごとに、要るものだけを取り出す）。"""
    generator = torch.Generator().manual_seed(cfg.outcome_seed)
    models.eval()
    weights = (0.0, cfg.outcome_east_ratio, 1.0 - cfg.outcome_east_ratio)
    ctx = SeatContext(update, tuple(sorted(gens or {})))
    factory = make_game_factory(
        cfg,
        normalizer,
        seed_base,
        total=games,
        weights=weights,
        keep_turns=False,
        keep_samples=False,
        mixed=True,
        ctx=ctx,
    )
    collected: list[Collected] = []
    runner = Runner(
        Actor(models, device, generator, greedy=False, gens=gens),
        min(cfg.n_envs, games),
        factory,
        on_game=lambda g: collected.append(Collected(g.seed, list(g.starts), list(g.final_abs))),
    )
    start = time.time()
    runner.pump()
    collected.sort(key=lambda c: c.seed)
    log(f"データ集め：{len(collected)} 対局、{time.time() - start:.0f} 秒")
    return collected


# ---- 学習 ----


def fit(
    model: OutcomeModel,
    x: np.ndarray,
    y: np.ndarray,
    cfg: AiConfig,
    device,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    log=print,
) -> dict:
    """平均二乗誤差で学ばせる。各 epoch の学習の損失（と検証の損失）の並びを返す。"""
    rng = np.random.default_rng(cfg.outcome_seed)
    torch.manual_seed(cfg.outcome_seed)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.outcome_lr)
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    history: dict[str, list[float]] = {"train": [], "val": []}
    for epoch in range(cfg.outcome_epochs):
        order = rng.permutation(len(xt))
        total = 0.0
        for i in range(0, len(order), cfg.outcome_batch):
            idx = torch.from_numpy(order[i : i + cfg.outcome_batch]).to(device)
            loss = ((model(xt[idx]) - yt[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history["train"].append(total / len(order))
        if val is not None:
            history["val"].append(evaluate_loss(model, val[0], val[1], device))
            model.train()
        if epoch % 5 == 4 or epoch == cfg.outcome_epochs - 1:
            log(
                f"  epoch {epoch + 1}: 損失 {history['train'][-1]:.4f}"
                + (f" 検証 {history['val'][-1]:.4f}" if val is not None else "")
            )
    model.eval()
    return history


@torch.no_grad()
def evaluate_loss(model: OutcomeModel, x: np.ndarray, y: np.ndarray, device) -> float:
    model.eval()
    out = model(torch.from_numpy(x).to(device))
    return float(((out - torch.from_numpy(y).to(device)) ** 2).mean())


# ---- 保存と読み込み ----


def save_outcome(
    path: str, model: OutcomeModel, cfg: AiConfig, normalizer: Normalizer, info: dict | None = None
) -> None:
    payload = {
        "model": model.state_dict(),
        "hidden": model.hidden,
        "layers": model.layers,
        "scale": model.scale,
        "normalizer": asdict(normalizer),
        "info": info or {},
    }
    save_cpu(payload, path)  # どの端末でも読めるように、CPU に写して保存する


def load_outcome(path: str, device="cpu") -> tuple[OutcomeModel, Normalizer, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = OutcomeModel(payload["hidden"], payload["layers"], payload["scale"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, Normalizer.from_dict(payload["normalizer"]), payload.get("info", {})


def outcome_seed_base(cfg: AiConfig) -> int:
    """データ集めの山の seed の始まり（学習・評価・目標の判定とは離れた範囲）。"""
    return cfg.outcome_data_seed + cfg.outcome_seed * OUTCOME_SEED_STRIDE


def build_outcome(
    models: AiModels,
    cfg: AiConfig,
    normalizer: Normalizer,
    device,
    games: int | None = None,
    log=print,
    infer_device=None,
    update: int = 0,
    gens: dict[int, AiModels] | None = None,
) -> tuple[OutcomeModel, dict]:
    """データを集めて、予測のモデルを作る。返り値は、(モデル, 記録)。

    `models` と `gens` は推論の場所（`infer_device`。なければ `device`）に置いてあるもの。
    予測のモデルの学習は `device`。
    """
    games = games if games is not None else cfg.outcome_games
    ended = collect_games(
        models, cfg, normalizer, infer_device or device, games, outcome_seed_base(cfg), log, update=update, gens=gens
    )
    x, y = make_samples(ended, normalizer, cfg.outcome_scale)
    # 検証は、対局の単位で取り分ける（同じ対局の4つの席の形が学習と検証にまたがらないように）。
    n_val_games = int(len(ended) * cfg.outcome_val_ratio)
    per_game = [len(g.starts) * 4 for g in ended]
    split = sum(per_game[: len(ended) - n_val_games])
    train, val = (x[:split], y[:split]), ((x[split:], y[split:]) if n_val_games else None)
    log(f"学習のデータ {len(train[0])} 件、検証 {0 if val is None else len(val[0])} 件")
    model = OutcomeModel.from_config(cfg)
    history = fit(model, train[0], train[1], cfg, device, val, log)
    info = {
        "games": len(ended),
        "samples": int(len(x)),
        "train_loss": history["train"],
        "val_loss": history["val"],
        # 何も見ずに平均だけ出したときの損失（これより下がっていれば、予測として役に立っている）。
        "baseline_loss": float(((y[:split] - y[:split].mean(0)) ** 2).mean()) if split else None,
        "baseline_val_loss": float(((val[1] - train[1].mean(0)) ** 2).mean()) if val else None,
    }
    return model, info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="学習のフォルダ（outcome.pt をここに書く）")
    parser.add_argument("--games", type=int, default=None, help="データのための対局の数（省略すると設定の値）")
    parser.add_argument(
        "--checkpoint", default=None, help="打ち手の重み（省略すると RUN/checkpoint.pt。なければ学んでいない重み）"
    )
    add_config_arguments(parser)
    add_lock_argument(parser)
    args = parser.parse_args(argv)
    ckpt = args.checkpoint or os.path.join(args.run, "checkpoint.pt")
    payload = load_checkpoint(ckpt) if os.path.exists(ckpt) else None
    base = without_workplace(payload["config"]) if payload else None  # 作業場所の設定は、保存の値を使わない
    cfg = config_from_args(args, base)
    norm_path = os.path.join(args.run, "normalization.json")
    if payload:
        normalizer = Normalizer.from_dict(payload["normalizer"])
    elif os.path.exists(norm_path):
        normalizer = Normalizer.load(norm_path)
    else:
        raise SystemExit("正規化の値がない。先に `python -m riichienv.ai.normalize --out RUN` を実行する")
    try:
        # RUN/outcome.pt を書くので、使用中の印を確かめる（始めるときに置き、終わったら外す）
        with RunLock(args.run, cfg.lock_timeout_min, args.take_over):
            _build_and_save(args, cfg, payload, normalizer, ckpt)
    except LockedError as e:
        raise SystemExit(f"{e}\n（終了コード {EXIT_LOCKED}）") from e


def _build_and_save(args, cfg: AiConfig, payload, normalizer: Normalizer, ckpt: str) -> None:
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    device = resolve_device(cfg.device)
    infer_device = resolve_rollout_device(cfg, device)
    torch.manual_seed(cfg.seed)
    models = AiModels(cfg).to(infer_device)
    update, gens = 0, {}
    if payload:
        models.load_state_dict(payload["models"])
        update = payload["state"]["updates"]
        print(f"打ち手の重み：{ckpt}（更新 {update} 回）")
        # 学習と同じ決め方で、残してある世代（保存の更新より新しいものは使わない）から選んで混ぜる
        chosen = pick_generations(cfg, update + 1, list_generations(args.run))
        if chosen:
            pool = GenerationPool(args.run, lambda: AiModels(cfg).to(infer_device).eval(), len(chosen))
            gens = pool.load(chosen)
            print(f"相手に混ぜる過去の世代：{list(chosen)}")
    else:
        print("打ち手の重み：学んでいない重み")
    model, info = build_outcome(
        models, cfg, normalizer, device, args.games, infer_device=infer_device, update=update, gens=gens
    )
    os.makedirs(args.run, exist_ok=True)
    save_outcome(os.path.join(args.run, "outcome.pt"), model, cfg, normalizer, info)
    with open(os.path.join(args.run, "outcome.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"保存した：{os.path.join(args.run, 'outcome.pt')}")


if __name__ == "__main__":
    main()
