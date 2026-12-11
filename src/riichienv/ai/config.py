"""対局AIの設定。値は JSON で保存し、コマンドの引数（--名前 値）で上書きできる。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class AiConfig:
    # --- 対局 ---
    rule: str = "tenhou"
    seed: int = 0
    n_envs: int = 64  # 同時に進める対局の数
    device: str = "auto"  # 計算する場所。auto（その端末にある GPU。なければ cpu） / mps / cpu / cuda

    # --- 網の大きさ（相手の読み・押し引きの網で共通） ---
    brain_width: int = 128
    brain_layers: int = 3

    # --- 局の分析モデル（analysis.py） ---
    analysis_hidden: int = 128  # 全結合の幅
    analysis_layers: int = 3  # 全結合の層の数
    analysis_epochs: int = 30  # 記録からまとめて学ばせるとき（analysis.py のコマンド）の巡の数
    analysis_lr: float = 1e-3
    analysis_batch: int = 512
    analysis_seed: int = 0  # 学習の乱数と、学習用・確かめ用の分け方
    analysis_val_ratio: float = 0.05  # 確かめ用に取り分ける対局の割合

    # --- 学習（learn.py） ---
    learn_games: int = 512  # 1回の更新で打つ1局勝負の数（卓ごとに、学ぶ席は1つ）
    learn_repeats: int = 4  # 局ごとに、同じ局の始まりから打つ回数（学ぶ側の席の配牌と点数状況はそのまま）
    learn_explore_action: float = 0.1  # 学習の対局で、打牌をわざと選ぶ割合（選ぶ候補の割合は、agent.py の call_start）
    learn_lr: float = 1e-4
    learn_epochs: int = 2
    learn_minibatch: int = 1024  # 判断の場面の数（重みを1回動かす単位）
    learn_chunk: int = 256  # ミニバッチを、この数の場面ずつに分けて網に通す（メモリを抑える）
    learn_threads: int = 0  # 入力の組み立ての並列の数（0 なら CPU の数）
    learn_eval_games: int = 512  # 学習中の評価の対局の数（半荘戦）
    learn_eval_every: int = 10  # 評価の間隔（更新の回数）
    # 評価（このAI1人と、目安の相手3人の半荘戦）の平均着順が、2.5 より有意に良ければ、今の重みを次の世代として残し、
    # 目安の相手にする（片側の水準。learn.py の「世代」）
    learn_promote_p: float = 0.01
    # 学習の卓の相手：gens（過去の世代と全ツッパの機械を混ぜる）か machines（全ツッパの機械3人）。learn.py の「相手」
    learn_opponents: str = "gens"
    learn_eval_against: str = "newest"  # 評価の相手：newest（いちばん新しい世代。まだなければ機械）か machines
    learn_on_win: str = "promote"  # 評価で有意に勝ったとき：promote（世代を残して続ける）か stop（止める）
    learn_newest_share: float = 0.5  # 学習の卓の相手の席に、いちばん新しい世代を座らせる割合（gens のとき）
    # 性能試験（reward.py の `TRIALS`）を打つ間隔（前の試験からの評価の回数。0 なら打たない）。評価の対局と同じ配牌と
    # 山で、押し引きを固定して打ち、実際の結果を比べる。試験1つで評価の対局1回分の時間（約12分）がかかるので、
    # 毎回の評価では打たない（2026-12-08。利用者と決めた：評価10回、更新100回ごと）
    learn_trial_every: int = 10
    # 押しの度合いの決め方：リーチしている相手が0人、1人、2人以上のときの値（0〜1 か rand。rand は、その局のその席の
    # 乱数）か、walk（押しと引きを、局の始まりから足し引きで作る）。学習の対局と評価の対局で別に決める（reward.py の
    # `PushOrders`）。学習は walk（2026-12-06。決まった値だと、打牌選択モデルが度合いを読まずに済み、従う打ち方を
    # 学ばなかった）。評価は、前の評価と比べられるように、決まった値のまま
    learn_push_rule: str = "walk"
    learn_eval_push_rule: str = "1,rand,0"
    # walk の足し引きの量（reward.py の `PushOrders`）：今の決まりの値に掛ける倍率（中心）、1巡ごとの量の中心、量が
    # 逆向きになる割合（ラプラス分布の幅を決める）
    learn_order_scale: float = 0.7
    learn_order_turn: float = 0.02
    learn_order_reverse: float = 0.087
    # 打牌選択の報酬関数で、押しと引きの度合いが1のときに、和了の得と放銃の損に掛ける重み（reward.py の
    # `candidate_scores`。度合い0で1倍）
    learn_order_weight: float = 8.0
    learn_task_redraw: float = 0.1  # 1局勝負で、局の途中にリーチ棒が出たとき、席ごとにお題を作り直す確率
    learn_game_mode: str = "4p-half"  # 学習と評価の対局の長さ（4p-half：半荘戦、4p-east：東風戦）
    # わざと選ぶときの、鳴ける場面の候補の重み：1局（鳴ける場面が平均 learn_call_chances 回）を通して1回も鳴かない
    # 局の割合が learn_no_call_share になるように置く（agent.py の `Explore`）
    learn_call_chances: float = 3.2
    learn_no_call_share: float = 0.5

    # --- 押し引きの学習（push_learn.py）。なぞる回数・ミニバッチ・評価の間隔と対局の数・学習の卓の相手は、学習
    # （learn_）の項目を使う ---
    push_deals: int = 8  # 更新1回で打ち比べる配牌の数
    # 1つの配牌から、ほかの3席の手牌と山を配り直して打つ回数。同じ配牌の全部の回の成績の平均を基準にするので、基準の
    # ぶれが1局の成績のぶれの16分の1になる回数にする（2026-12-07）
    push_copies: int = 256
    push_explore: float = 0.5  # 学習の対局で、押し引きの網のお題のロジットに足す乱数（正規分布）の標準偏差
    # 押し引きの学習の学習率。1e-4 では、局の成績という弱い信号で網全体（中の層も）を大きく動かし、最初の1回の更新で、
    # 網の中の表現が場面の違いを失った（どの場面でも同じお題を出すようになった）ので、10分の1にする
    push_lr: float = 1e-5

    # --- 対局の記録（record.py）：入にすると、対局を RUN/records/ に残す ---
    record: bool = False
    record_games_per_file: int = 1000  # 1つのファイルに入れる対局の数

    # --- 使用中の印（RUN/lock.json） ---
    lock_timeout_min: float = 15.0  # 別の端末の印は、最後に更新してからこの分数が過ぎたら古いとみなして、始められる

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AiConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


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
