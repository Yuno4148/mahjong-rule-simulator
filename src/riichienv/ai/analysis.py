"""局の分析モデル：局の始まりの点数状況から、4人の最終順位の並べ方（24通り）の確率を出す。

- 点数状況（`Situation`）：4人の持ち点（起家から数えた絶対の席の順）・親・場風・本場・供託・対局の長さ・残りの局数・
  残りの親番・延長の印。入力（`features`）は、この値だけから作る。残りの局数・残りの親番・延長の判定は、本体の
  局の予定（`ai_round_schedule`）の値を読む。対局の途中の観測は要らない。
- 出力：24通りの並べ方（順位の順に席を並べた組）の確率。足し合わせて、各席の1〜4位の確率（`rank_probs`）と、
  成績の見込み（`expected_payoff`。天鳳だけ）を出す。
- データは、記録（`RUN/records/`）を再生して局の始まりごとに作り（`build_data`）、`RUN/analysis_data.npz` に置く。
  前に取り出した対局の分は残してあり、新しく増えた対局だけをたどる。作り直しのときは、新しい方から
  `analysis_recent_games` 局だけを使う（いまの打ち方の対局から学び直すため）。
  記録が増えていなければ作り直さない。学習用と確かめ用は、対局の単位で分ける。

    python -m riichienv.ai.analysis --run RUN [--resume] [--設定の名前 値 ...]

結果は RUN/analysis.pt（重み・入力の作り方の版・成績の式の名前と版・記録の数）と RUN/analysis.json（確かめ）。
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from riichienv import GameRule
from riichienv import _riichienv as core

from .checkpoint import resolve_device, save_cpu
from .config import AiConfig, add_config_arguments, config_from_args
from .lock import EXIT_LOCKED, LockedError, RunLock, add_lock_argument
from .payoff import TENHOU_NAME, TENHOU_TABLE, game_length, is_multi, payoff_name
from .record import read_records, replay

FEATURE_VERSION = 1
CACHE_SIGNATURE = f"rows-by-game/{FEATURE_VERSION}"  # 取り出したデータの置き場（analysis_data.npz）の形の印
ANALYSIS_DIM = 52
SCORE_UNIT = 10000.0
LENGTHS = ("east", "half")
GAME_MODES = {"east": 1, "half": 2}  # 本体の対局の長さの番号
PERMS = list(itertools.permutations(range(4)))  # 順位の順に席を並べた組（1位の席から）
# MATRIX[並べ方, 席, 順位（0が1位）] = 1：その並べ方で、その席がその順位になる
MATRIX = torch.tensor([[[float(perm[r] == s) for r in range(4)] for s in range(4)] for perm in PERMS])
TABLES = torch.tensor([TENHOU_TABLE[x] for x in LENGTHS])  # (対局の長さ, 順位)
BINS = 10


def current_ranks(scores) -> list[int]:
    """4人の今の順位（1〜4）。成績の式と同じ決め方：同点は起家に近い（番号の小さい）席が上。"""
    ranks = [0] * 4
    for pos, seat in enumerate(sorted(range(4), key=lambda s: (-scores[s], s))):
        ranks[seat] = pos + 1
    return ranks


@dataclass
class Situation:
    scores: tuple[int, ...]  # 開始の持ち点との差（絶対の席の順）
    oya: int
    wind: int
    honba: int
    sticks: int
    length: str  # east か half
    remaining: int  # この局より後に、予定どおりなら続く局の数（本体の値。7以上は7）
    dealer_turns: tuple[int, ...]  # 4人それぞれの残りの親番の数（今の局を含む。本体の値）
    ext_left: int = -1  # 延長に入っているとき、延長で残っている局の数（今の局を除く）。入っていなければ -1

    @classmethod
    def from_values(
        cls, scores, oya: int, wind: int, honba: int, sticks: int, length: str, rule: GameRule
    ) -> Situation:
        """値から作る。`scores` は4人の持ち点（絶対の席の順）、`length` は east か half。"""
        plan = core.ai_round_schedule(GAME_MODES[length], wind, oya, rule)
        left = plan["extension_left"]
        return cls(
            tuple(int(s - rule.starting_score) for s in scores),
            oya,
            wind,
            honba,
            sticks,
            length,
            min(plan["remaining"], 7),
            tuple(plan["dealer_turns"]),
            -1 if left is None else left,
        )

    @classmethod
    def from_env(cls, env, game_mode: str) -> Situation:
        """対局の途中の `env`（局の始まり）から作る。"""
        return cls.from_values(
            env.scores(), env.oya, env.round_wind, env.honba, env.riichi_sticks, game_length(game_mode), env.rule
        )

    def to_row(self) -> list[int]:
        length, rest = LENGTHS.index(self.length), [self.remaining, *self.dealer_turns, self.ext_left]
        return [*self.scores, self.oya, self.wind, self.honba, self.sticks, length, *rest]

    @classmethod
    def from_row(cls, r) -> Situation:
        r = [int(v) for v in r]
        return cls(tuple(r[0:4]), r[4], r[5], r[6], r[7], LENGTHS[r[8]], r[9], tuple(r[10:14]), r[14])


def features(sit: Situation) -> np.ndarray:
    """入力（ANALYSIS_DIM）：持ち点4・今の順位の one-hot 16・2人の組の点差6・親4・場風4・残りの局数8・残りの親番4・
    本場・供託・対局の長さ2・延長の印と残り。"""
    f = np.zeros(ANALYSIS_DIM, np.float32)
    sc = np.array(sit.scores, np.float32) / SCORE_UNIT
    f[0:4] = sc
    for seat, rank in enumerate(current_ranks(sit.scores)):
        f[4 + seat * 4 + rank - 1] = 1.0
    for k, (i, j) in enumerate(itertools.combinations(range(4), 2)):
        f[20 + k] = sc[i] - sc[j]
    f[26 + sit.oya] = 1.0
    f[30 + sit.wind % 4] = 1.0
    f[34 + min(sit.remaining, 7)] = 1.0
    f[42:46] = np.array(sit.dealer_turns, np.float32) / 3
    f[46], f[47] = sit.honba / 4, sit.sticks / 2
    f[48 + LENGTHS.index(sit.length)] = 1.0
    f[50], f[51] = float(sit.ext_left >= 0), max(sit.ext_left, 0) / 3
    return f


def features_rows(rows: np.ndarray) -> np.ndarray:
    return np.array([features(Situation.from_row(r)) for r in rows], np.float32).reshape(-1, ANALYSIS_DIM)


class AnalysisModel(nn.Module):
    """全結合の層を重ねたもの。出力は24通りの並べ方の logit。"""

    def __init__(self, hidden: int = 128, layers: int = 3):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        dims = [ANALYSIS_DIM] + [hidden] * layers
        parts: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            parts += [nn.Linear(a, b), nn.GELU()]
        self.net = nn.Sequential(*parts, nn.Linear(hidden, len(PERMS)))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    @torch.no_grad()
    def perm_probs(self, x: Tensor) -> Tensor:
        """24通りの並べ方の確率。(B, 24)"""
        return torch.softmax(self.forward(x), dim=-1)


def rank_probs(perm_probs: Tensor) -> Tensor:
    """4人それぞれの、1〜4位の確率。(B, 席, 順位)。行も列も合計が1。"""
    m = MATRIX.to(perm_probs.device)
    return torch.einsum("bp,psr->bsr", perm_probs.to(m.dtype), m)


def expected_payoff(probs: Tensor, lengths, rule: str) -> Tensor:
    """4人それぞれの成績の見込み。(B, 席)。`lengths` は対局の長さの番号（0東風 1半荘）。天鳳だけ。他は誤りで止める。"""
    if payoff_name(rule) != TENHOU_NAME:
        raise ValueError("成績の見込みを直接学ぶ出力は、まだない")
    tables = TABLES.to(probs.device).index_select(0, torch.as_tensor(lengths, device=probs.device))
    return torch.einsum("bsr,br->bs", probs, tables.to(probs.dtype))


def make_rows(record: dict) -> list[list[int]]:
    """記録1件を再生して、局の始まりごとの点数状況の並びを作る。"""
    starts = {k["step"] for k in record["kyokus"]}
    return [Situation.from_env(s.env, record["game_mode"]).to_row() for s in replay(record) if s.index in starts]


def build_data(folder: str, cache: str, log=print, max_games: int | None = None) -> dict[str, np.ndarray]:
    """記録のフォルダから、局の始まりごとのデータ（点数状況 `rows`・正解の並べ方 `y`・対局の seed `game`・
    最後の局か `last`）を作る。東風戦・半荘戦の記録だけを使う。

    `max_games` を渡すと、新しい方からその数の対局だけを使う（作り直しのとき。いまの打ち方の対局から学び直すため）。
    前に取り出した対局の分は `cache` に残してあり、たどり直さない（新しく増えた対局だけを、記録からたどる）。"""
    paths = sorted(glob.glob(os.path.join(folder, "records_*.jsonl.gz")))
    known: dict[int, tuple[np.ndarray, int]] = {}  # 対局の seed → (その対局の rows, 正解の並べ方)
    if os.path.exists(cache):
        with np.load(cache) as z:
            if str(z["signature"]) == CACHE_SIGNATURE:
                game, rows_all, y_all = z["game"], z["rows"], z["y"]
                cuts = [
                    0,
                    *(np.flatnonzero(np.diff(game)) + 1).tolist(),
                    len(game),
                ]  # 対局の境目（同じ対局は続いている）
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    if hi > lo:
                        known[int(game[lo])] = (rows_all[lo:hi], int(y_all[lo]))
    picked: list[tuple[int, np.ndarray, int]] = []  # 新しい方から
    fresh = 0
    for path in reversed(paths):
        if max_games is not None and len(picked) >= max_games:
            break
        for rec in reversed(list(read_records(path))):
            if max_games is not None and len(picked) >= max_games:
                break
            if not is_multi(rec["game_mode"]):
                continue
            seed = rec["seed"]
            if seed in known:
                rs, y = known[seed]
            else:
                rs = np.array(make_rows(rec), np.int32).reshape(-1, 15)
                order = tuple(sorted(range(4), key=lambda s: rec["final"]["ranks"][s]))
                y = PERMS.index(order)
                fresh += 1
            picked.append((seed, rs, y))
    picked.reverse()  # 古い方から並べる
    rows = [rs for _, rs, _ in picked]
    data = {
        "rows": np.concatenate(rows).reshape(-1, 15) if rows else np.zeros((0, 15), np.int32),
        "y": np.array([y for _, rs, y in picked for _ in range(len(rs))], np.int64),
        "game": np.array([seed for seed, rs, _ in picked for _ in range(len(rs))], np.int64),
        "last": np.array([i == len(rs) - 1 for _, rs, _ in picked for i in range(len(rs))], bool),
    }
    if fresh or len(picked) != len(known):
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez(cache, signature=CACHE_SIGNATURE, **data)
        log(f"データを作った：{len(picked)} 対局（うち新しくたどった {fresh} 対局）、{len(data['y'])} 局")
    return data


def split_by_game(game: np.ndarray, cfg: AiConfig) -> np.ndarray:
    """確かめ用の行か（同じ対局の局は同じ側。記録が増えても、すでにある対局の側は変わらない）。"""
    draws = [np.random.default_rng([cfg.analysis_seed, s]).random() for s in game.tolist()]
    return np.array(draws) < cfg.analysis_val_ratio


def fit(model: AnalysisModel, x: np.ndarray, y: np.ndarray, cfg: AiConfig, device, log=print) -> list[float]:
    """24通りの分類の交差エントロピーで学ばせる。各 epoch の損失の並びを返す。"""
    rng = np.random.default_rng(cfg.analysis_seed)
    torch.manual_seed(cfg.analysis_seed)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.analysis_lr)
    xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    history = []
    for epoch in range(cfg.analysis_epochs):
        order = rng.permutation(len(xt))
        total = 0.0
        for i in range(0, len(order), cfg.analysis_batch):
            idx = torch.from_numpy(order[i : i + cfg.analysis_batch]).to(device)
            loss = nn.functional.cross_entropy(model(xt.index_select(0, idx)), yt.index_select(0, idx))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append(total / max(len(order), 1))
        if epoch % 5 == 4:
            log(f"  epoch {epoch + 1}: 損失 {history[-1]:.4f}")
    model.eval()
    return history


def calibration(pred: np.ndarray, actual: np.ndarray) -> list[dict]:
    """予測を10に区切り、区切りごとの、予測の平均・実際の平均・件数。"""
    if len(pred) == 0:
        return []
    idx = np.clip(np.searchsorted(np.linspace(pred.min(), pred.max(), BINS + 1), pred, side="right") - 1, 0, BINS - 1)
    n = np.bincount(idx, minlength=BINS)
    p, a = np.bincount(idx, pred, BINS) / np.maximum(n, 1), np.bincount(idx, actual, BINS) / np.maximum(n, 1)
    return [{"pred_mean": float(p[b]), "actual_mean": float(a[b]), "n": int(n[b])} for b in np.flatnonzero(n)]


def _rank_index(y: np.ndarray) -> np.ndarray:
    """正解の並べ方から、席ごとの順位の番号（0が1位）。(N, 席)"""
    return MATRIX.numpy().argmax(axis=2)[y]


def _cur_ranks(rows: np.ndarray) -> np.ndarray:
    return np.array([current_ranks(r[0:4]) for r in rows])


def _by(exp: np.ndarray, actual: np.ndarray, key: np.ndarray) -> dict:
    """`key`（行ごと (N,)、または席ごと (N, 4)）の値ごとに、成績の見込みを10に区切った当たり具合。"""
    out = {}
    for k in sorted(set(key.ravel().tolist())):
        mask = np.broadcast_to((key == k).reshape(len(key), -1), exp.shape)
        out[str(k)] = calibration(exp[mask], actual[mask])
    return out


def evaluate_model(model: AnalysisModel, train, val, cfg: AiConfig) -> dict:
    """確かめ用のデータで、確かめの項目を計算する（基準は、記録の実際の最終順位と成績）。`val` は (rows, y, last)。
    `train` は使わない（呼ぶ側の形を保つために残す）。"""
    model.cpu().eval()
    rows, y, last = val
    length = rows[:, 8]
    perm = model.perm_probs(torch.from_numpy(features_rows(rows)))
    probs = rank_probs(perm)
    exp = expected_payoff(probs, length, cfg.rule).numpy()
    rank = _rank_index(y)  # (N, 席)
    onehot = np.eye(4)[rank]  # (N, 席, 順位)
    actual = TABLES.numpy()[length[:, None], rank]  # (N, 席) 実際の成績
    label = np.where(rows[:, 14] >= 0, "extension", np.array(LENGTHS)[length])
    ce = lambda p: float(-np.log(np.maximum((p * onehot).sum(-1), 1e-12)).mean())  # noqa: E731
    # 自分の点数を1,000点増やしたとき、成績の見込みが下がった割合（先頭 5,000 局。席ごと）
    raised = np.repeat(rows[:5000], 4, axis=0)
    raised[np.arange(len(raised)), np.arange(len(raised)) % 4] += 1000
    p2 = rank_probs(model.perm_probs(torch.from_numpy(features_rows(raised))))
    e2 = expected_payoff(p2, raised[:, 8], cfg.rule).numpy().reshape(-1, 4, 4)
    down = np.einsum("nii->ni", e2) < exp[:5000] - 1e-6
    # 局の成績の大きさ：同じ対局の次の局の始まりとの差（最後の局は実際の成績との差）
    nxt = np.zeros_like(exp)
    nxt[:-1] = exp[1:]
    nxt[last] = actual[last]
    gap = ((nxt - exp) ** 2).mean(-1)
    rms = lambda key: {str(k): float(np.sqrt(gap[key == k].mean())) for k in sorted(set(key.tolist()))}  # noqa: E731
    return {
        "rank_calibration": calibration(probs.numpy().ravel(), onehot.ravel()),
        "payoff_calibration": calibration(exp.ravel(), actual.ravel()),
        "payoff_calibration_by_remaining": _by(exp, actual, rows[:, 9]),
        "payoff_calibration_by_current_rank": _by(exp, actual, _cur_ranks(rows)),
        "payoff_calibration_by_length": _by(exp, actual, label),
        "loss": {
            "model_perm": float(-np.log(np.maximum(perm.numpy()[np.arange(len(y)), y], 1e-12)).mean()),
            "model_rank": ce(probs.numpy()),
        },
        "plus_1000_down": {"rate": float(down.mean()), "n": int(down.size)},
        "payoff_sum_max_error": {
            x: float(np.abs(exp[length == i].sum(1) - TABLES[i].sum().item()).max()) if (length == i).any() else None
            for i, x in enumerate(LENGTHS)
        },
        "round_rms": {"by_length": rms(label), "by_remaining": rms(rows[:, 9]), "all": float(np.sqrt(gap.mean()))},
    }


def save_analysis(path: str, model: AnalysisModel, cfg: AiConfig, games: int) -> None:
    info = {"feature_version": FEATURE_VERSION, "payoff": payoff_name(cfg.rule), "games": games}
    save_cpu({"model": model.state_dict(), "hidden": model.hidden, "layers": model.layers, **info}, path)


def load_analysis(path: str, device="cpu") -> tuple[AnalysisModel, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = AnalysisModel(payload["hidden"], payload["layers"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), {k: v for k, v in payload.items() if k != "model"}


def build_analysis(run: str, cfg: AiConfig, resume: bool = False, log=print, max_games: int | None = None) -> dict:
    """記録からデータを作り、学ばせ、確かめて、RUN/analysis.pt と analysis.json に保存する。確かめの結果を返す。
    `max_games` を渡すと、新しい方からその数の対局だけを使う。"""
    data = build_data(os.path.join(run, "records"), os.path.join(run, "analysis_data.npz"), log, max_games)
    val = split_by_game(data["game"], cfg)
    part = lambda m: (data["rows"][m], data["y"][m], data["last"][m])  # noqa: E731
    train, held = part(~val), part(val)
    path = os.path.join(run, "analysis.pt")
    model = AnalysisModel(cfg.analysis_hidden, cfg.analysis_layers)
    if resume and os.path.exists(path):
        model = load_analysis(path)[0]
    history = fit(model, features_rows(train[0]), train[1], cfg, resolve_device(cfg.device), log)
    games = len(set(data["game"].tolist()))
    result = evaluate_model(model, train, held, cfg)
    result.update(train_loss=history, train_rows=len(train[0]), games=games, feature_version=FEATURE_VERSION)
    result["payoff"] = payoff_name(cfg.rule)
    save_analysis(path, model, cfg, games)
    with open(os.path.join(run, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="記録（RUN/records/）のあるフォルダ。重みと結果をここに書く")
    parser.add_argument("--resume", action="store_true", help="RUN/analysis.pt の重みから続けて学ばせる")
    add_config_arguments(parser)
    add_lock_argument(parser)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        with RunLock(args.run, cfg.lock_timeout_min, args.take_over):
            result = build_analysis(args.run, cfg, args.resume)
    except LockedError as e:
        raise SystemExit(f"{e}\n（終了コード {EXIT_LOCKED}）") from e
    print(json.dumps({k: result[k] for k in ("games", "loss", "plus_1000_down")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
