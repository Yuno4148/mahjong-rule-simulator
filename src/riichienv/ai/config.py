"""対局AI（第1段階）の設定。値は JSON で保存し、コマンドの引数（--名前 値）で上書きできる。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class AiConfig:
    # --- モデルの大きさ ---
    width: int = 128  # トークンの幅
    layers: int = 3  # Transformer の層の数
    heads: int = 4  # ヘッドの数
    ff: int = 512  # 中間の幅

    # --- 対局 ---
    game_mode: str = "4p-single"  # 段階1は本体の1局だけの対局
    rule: str = "tenhou"
    n_envs: int = 64  # 同時に進める対局の数（作業場所の設定。WORKPLACE_FIELDS）
    reward_scale: float = 4.0  # 結果（素点の増減÷1000）をこれで割って価値の目標にする（機械4人の1局の標準偏差が約4.3）

    # --- PPO ---
    seed: int = 0
    lr: float = 1e-4
    # この回に打った判断がこれだけになったら、新しい局を始めるのをやめ、打ちかけの局を打ち終えてから更新する
    batch_decisions: int = 32768
    epochs: int = 2  # 集めたデータでの更新の回数
    minibatch_turns: int = 2048  # 更新1回あたりの手番（押し度を出す単位）の数
    clip: float = 0.2
    vf_coef: float = 0.5  # 価値の損失の重み
    ent_coef: float = 0.03  # 方策のエントロピーの項の重み
    max_grad_norm: float = 0.5
    # 方策の動いた量（approx_kl）が、これの 1.5 倍を超えたミニバッチからは、その回の更新の終わりまで、方策の損失と
    # エントロピーの項を外して価値の損失だけで動かす（0なら使わない）。
    target_kl: float = 0.01
    push_lr_scale: float = 0.1  # 押し度の枝（push_net・push_head）の学習率は lr × この値
    gamma: float = 1.0
    lam: float = 0.95

    # --- 評価・保存 ---
    eval_every: int = 10  # 何回の更新ごとに評価するか（0なら評価しない）
    eval_games: int = 2048  # 1局だけの対局の評価の数（決まった山、席を回す）
    eval_multi_games: int = 0  # 東風戦・半荘戦の評価の数（それぞれ。0なら打たない）
    eval_multi_modes: str = "east,half"  # 学習中の評価で打つ長さ（east, half をコンマで区切る）
    # 半荘戦の評価の平均着順が 2.5 より有意に良ければ止める（片側の水準。0なら止めない）。評価で下回ったら、
    # 使っていない山で confirm_games 回の確かめ直しをし、k 回目は水準÷2^k で判定する
    stop_alpha: float = 0.0
    confirm_games: int = 4000
    save_every: int = 10  # 何回の更新ごとに保存するか
    snapshot_every: int = 50  # 何回の更新ごとに番号つきの写し（RUN/snapshots/）を残すか（0なら残さない）
    keep_snapshots: int = 20  # 番号つきの写しを新しい方からいくつ残すか
    # メモリがこれを超えたら、保存して止める（0なら使わない）。MPS はプロセス + GPU の確保量、CUDA はプロセスだけ
    max_memory_gb: float = 5.0

    # --- 対局の記録（record.py）：入にすると、学習の対局を RUN/records/ に残す ---
    record: bool = False
    record_games_per_file: int = 1000  # 1つのファイルに入れる対局の数

    # --- 山（seed）の範囲。互いに重ならない、離れた範囲に置く（`seed_ranges` と、そのテストを参照） ---
    # 学習の山は `seed × 10^7 + 対局の番号`（10^12 未満）。ほかは下の始まりから。本体の seed は u64。
    eval_seed: int = 1_000_000_000_000  # 評価（1局だけの対局）。東風戦・半荘戦の評価は + 10^9 から
    goal_seed: int = 2_000_000_000_000  # 目標の判定（学習中の評価には使わない）
    outcome_data_seed: int = 3_000_000_000_000  # 最終的なポイントの予測のモデルのデータ集め
    rec_seed: int = 4_000_000_000_000  # 牌譜を作る対局（東風戦は始めから、半荘戦は + 5×10^8 から）
    # 牌譜を作るコマンド（make_records.py）の卓の構成（仮の既定。実行の前に司令役が決める）
    rec_solo_ratio: float = 0.5  # 保存した重みの席が1つ、機械が3つの卓の割合（目標の判定と同じ構成）
    rec_machine_prob: float = 0.25  # それ以外の卓で、学ぶ側以外の席が機械になる確率（残りは保存した重み）
    # --- 局の分析モデル（analysis.py） ---
    analysis_hidden: int = 128  # 全結合の幅
    analysis_layers: int = 3  # 全結合の層の数
    analysis_epochs: int = 30
    analysis_lr: float = 1e-3
    analysis_batch: int = 512
    analysis_seed: int = 0  # 学習の乱数と、学習用・確かめ用の分け方
    analysis_val_ratio: float = 0.05  # 確かめ用に取り分ける対局の割合
    # 作り直しのときに、局の分析モデルに使う新しい記録の対局の数（仮の値。相手の読み・手の進行の読みのモデルの
    # `reads_recent_games` と同じにしてある。古い打ち方の対局を、いつまでも混ぜないため）
    analysis_recent_games: int = 1200

    # --- 本番のモデル（再設計。agent.py・reads.py・learn.py・cycle.py） ---
    brain_width: int = 128  # 網の幅（5つの網で共通）
    brain_layers: int = 3  # Transformer の層の数
    reads_seed: int = 0  # 読みのデータの乱数と、学習用・確かめ用の分け方
    reads_val_ratio: float = 0.05  # 確かめ用に取り分ける対局の割合
    reads_opp_per_game: int = 40  # 1対局から、相手の読みのデータに使う場面の上限
    reads_prog_per_game: int = 60  # 1対局から、手の進行の読みのデータに使う場面の上限（モデルで打った席）
    reads_games_per_shard: int = 200  # データのファイル1つに入れる対局の数
    # 読みのデータを新しく取り出すときに、対局を分けて並べて動かすプロセスの数（0＝CPUの数）。1つあたり約240MBの
    # メモリを使う（作業場所の設定。WORKPLACE_FIELDS）
    reads_workers: int = 0
    reads_epochs: int = 3
    reads_lr: float = 3e-4
    reads_batch: int = 256
    reads_density_fallback: bool = False  # 濃淡の損失を、そろえる前の割合にかける（損失が有限でなくなったときの逃げ道）
    reads_recent_games: int = 1200  # 作り直しのときに、読みのモデルに使う新しい記録の対局の数
    learn_games: int = 64  # 1回の更新に入れる対局の数
    learn_east_ratio: float = 0.5  # 学習の対局のうち東風戦の割合（残りは半荘戦）
    learn_machine_prob: float = 0.0  # 学習の対局で、学ぶ側以外の席が全ツッパの機械になる確率（局ごと）
    learn_gen_prob: float = 0.2  # 学ぶ側以外の、機械でない席が過去の世代になる確率（局ごと）
    learn_gen_every: int = 20  # 世代を残す更新の間隔
    learn_gen_recent: int = 8  # 残す世代：新しいものの数
    learn_gen_old: int = 8  # 残す世代：古いもの（`learn_gen_old_every` 回ごと）の数の上限
    learn_gen_old_every: int = 100  # 古いものとして残す世代の間隔（更新の回数）
    learn_gen_per_update: int = 2  # 1回の更新で使う過去の世代の数
    learn_high_ratio: float = 0.1  # 高い手が要る点数状況から始める対局の割合
    learn_reward_scale: float = 30.0  # 局の成績を割る大きさ（仮。区切り3で、局の成績の大きさを測って決める）
    learn_lr: float = 1e-4
    learn_epochs: int = 2
    # 判断の場面の数（重みを1回動かす単位）。逆伝播のために持つ分は、`learn_chunk` 場面ずつに分けて通すので、
    # その大きさで決まる（Mac の M1 8GB に入る値は、まだ測っていない。docs/ai_mps_memory_notes.md の6章）
    learn_minibatch: int = 1024
    # 1つのミニバッチを、この数の場面ずつ小分けに通して勾配を足す（0 なら分けない）。重みを動かすのは
    # ミニバッチごとに1回で、勾配は分けないときと同じ。GPU のメモリだけが変わる
    # （trial4 で、1,024場面を1回で通して T4 の 15GB を超えた）
    learn_chunk: int = 256
    learn_target_kl: float = (
        0.015  # 方策の動きがこれを超えたら、その更新の残りは方策とエントロピーの項を外す（価値は続ける）
    )
    learn_clip: float = 0.2
    learn_gae_lambda: float = 0.95
    learn_ent_action: float = 0.03  # エントロピーの項の重み：行動
    learn_ent_decide: float = 0.03  # エントロピーの項の重み：押し引きの決定
    learn_value_coef: float = 0.5
    learn_draw_max_shanten: int = -1  # 1枚引いて変わる範囲を数える手の向聴数の上限（−1 なら絞らない）
    learn_threads: int = 0  # 入力の組み立ての並列の数（0 なら CPU の数）
    learn_eval_games: int = 256  # 学習中の評価の対局の数（東風戦・半荘戦のそれぞれ）
    learn_eval_every: int = 10  # 評価の間隔（更新の回数）
    cycle_rebuild_every: int = 50  # 読みのモデルを作り直す間隔（更新の回数）
    cycle_record_games: int = 400  # 作り直しの前に打つ、牌譜を作る対局の数
    cycle_value_warmup_max: int = 10  # 作り直しの後に、価値だけを学ばせる回数の上限

    # --- 段階2：対局の長さの混ぜ方（3つの割合の合計が1でなくてもよい。比で使う） ---
    # 東風戦・半荘戦の割合が両方0なら、`game_mode` の1つの長さだけで打つ（段階1）。
    mix_single: float = 1.0  # 1局だけの対局の割合
    mix_east: float = 0.0  # 東風戦の割合
    mix_half: float = 0.0  # 半荘戦の割合
    final_reward_scale: float = 20.0  # 局の結果（最終的なポイントの予測の差）をこれで割って価値の目標にする

    # --- 段階2：最終的なポイントの予測のモデル ---
    outcome_hidden: int = 128  # 全結合の幅
    outcome_layers: int = 3  # 全結合の層の数
    outcome_scale: float = 20.0  # 出力（最終的なポイント）をこれで割って学ばせる
    outcome_games: int = 20000  # 学ばせるデータのための対局の数
    outcome_east_ratio: float = 0.5  # そのうち東風戦の割合（残りは半荘戦）
    outcome_epochs: int = 30
    outcome_lr: float = 1e-3
    outcome_batch: int = 512
    outcome_seed: int = 0  # データの山の seed の始まりと、学習の乱数
    outcome_val_ratio: float = 0.05  # 検証に取り分けるデータの割合

    # --- 段階2：目標の判定の評価（東風戦・半荘戦のそれぞれ） ---
    goal_games: int = 10000  # 1つの長さあたりの対局の数（山の始まりは上の `goal_seed`。東風戦と半荘戦で同じ山を使う）

    # --- 学習の相手（設計メモ版160）：4席とも自分と同じモデル。最新の重みと過去の世代の重みを混ぜる ---
    # 席の決め方は seating.py。`from_dict` は、知らない項目（古い保存の設定の項目）を捨てる。
    train_opponents: str = "self"  # 学習の相手：self（自分と同じモデル）か machine（全ツッパの機械3人）
    latest_prob: float = 0.8
    gen_every: int = 20  # 何回の更新ごとに、重みを世代（RUN/generations/gen_<更新の番号>.pt）に残すか（0なら残さない）
    gens_recent: int = 8  # 残す世代のうち、新しい方からいくつを残すか
    gens_old: int = 8  # それより古い世代のうち、更新の番号が gen_old_every の倍数のものを、いくつまで残すか
    gen_old_every: int = 100
    gens_per_update: int = 2  # 更新の始めに、残した世代から選ぶ数（その更新の間は変えない）

    # --- 計算（作業場所の設定。WORKPLACE_FIELDS） ---
    device: str = "auto"  # 更新（学習）の場所。auto（その端末にある GPU。なければ cpu） / mps / cpu / cuda
    rollout_device: str = "same"  # 対局中の推論の場所。"same" なら `device` と同じ
    torch_threads: int = 0  # 0なら PyTorch の既定

    # --- 使用中の印（RUN/lock.json。作業場所の設定。WORKPLACE_FIELDS） ---
    lock_timeout_min: float = 15.0  # 別の端末の印は、最後に更新してからこの分数が過ぎたら古いとみなして、始められる

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def workplace(self) -> dict[str, Any]:
        """作業場所の設定の、今の値。"""
        return {name: getattr(self, name) for name in WORKPLACE_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AiConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def load(cls, path: str) -> AiConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# 作業場所（端末）ごとに決める設定の項目。ここ1か所で決める。
# 学習の設定（上の残り）は、保存の中の値を引き継ぐが、これらは引き継がない。再開のとき・保存を読むときは、
# その端末で指定した値を使い、指定がなければ既定値を使う（device は auto で、その端末にある GPU を選ぶ）。
WORKPLACE_FIELDS = ("device", "rollout_device", "torch_threads", "n_envs", "lock_timeout_min", "reads_workers")


def without_workplace(cfg: AiConfig | dict[str, Any]) -> AiConfig:
    """保存の中の設定から、作業場所の設定を既定値に戻した設定を作る（別の端末で保存した値を引き継がないため）。"""
    data = asdict(cfg) if isinstance(cfg, AiConfig) else dict(cfg)
    defaults = AiConfig()
    for name in WORKPLACE_FIELDS:
        data[name] = getattr(defaults, name)
    return AiConfig.from_dict(data)


# 山（seed）の範囲。学習は `seed × TRAIN_SEED_STRIDE + 対局の番号`。
TRAIN_SEED_STRIDE = 10_000_000
EVAL_MULTI_OFFSET = 1_000_000_000  # 東風戦・半荘戦の評価の山は、評価の始まりからこれだけ離す
OUTCOME_SEED_STRIDE = 10_000_000
REC_HALF_OFFSET = 500_000_000  # 牌譜を作る半荘戦の山は、東風戦の山の始まりからこれだけ離す
SEED_RANGE_SIZE = 1_000_000_000  # 評価・目標の判定・予測のデータが使える範囲の大きさ（対局の数の上限）


def train_seed_base(cfg: AiConfig) -> int:
    return cfg.seed * TRAIN_SEED_STRIDE


def seed_ranges(cfg: AiConfig, train_games: int = 0) -> dict[str, tuple[int, int]]:
    """山（seed）の範囲 [始まり, 終わり) を、使い道ごとに返す。互いに重ならないこと（テストで確かめる）。

    学習は、`train_games`（これまでに始めた対局の数）までの範囲。
    """
    base = train_seed_base(cfg)
    return {
        "train": (base, base + max(train_games, 1)),
        "eval_single": (cfg.eval_seed, cfg.eval_seed + max(cfg.eval_games, 1)),
        "eval_multi": (
            cfg.eval_seed + EVAL_MULTI_OFFSET,
            cfg.eval_seed + EVAL_MULTI_OFFSET + max(cfg.eval_multi_games, 1),
        ),
        "eval_confirm": (cfg.eval_seed + 2 * EVAL_MULTI_OFFSET, cfg.eval_seed + 3 * EVAL_MULTI_OFFSET),
        "goal": (cfg.goal_seed, cfg.goal_seed + max(cfg.goal_games, 1)),
        "record": (cfg.rec_seed, cfg.rec_seed + SEED_RANGE_SIZE),
        "outcome": (
            cfg.outcome_data_seed + cfg.outcome_seed * OUTCOME_SEED_STRIDE,
            cfg.outcome_data_seed + cfg.outcome_seed * OUTCOME_SEED_STRIDE + max(cfg.outcome_games, 1),
        ),
    }


def _to_bool(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes", "on")


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """設定の各項目を `--名前 値` の引数として足す。指定しなかった項目は None のまま。"""
    for f in fields(AiConfig):
        kind = _to_bool if isinstance(f.default, bool) else type(f.default)
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=kind, default=None)


def config_from_args(args: argparse.Namespace, base: AiConfig | None = None) -> AiConfig:
    """`base`（なければ既定値）に、引数で指定された項目を上書きする。"""
    data = asdict(base or AiConfig())
    for f in fields(AiConfig):
        value = getattr(args, f.name, None)
        if value is not None:
            data[f.name] = value
    return AiConfig.from_dict(data)
