"""学習（段階1：本体の1局だけの対局。段階2：東風戦・半荘戦を混ぜる）。

学習の相手は、自分と同じモデル（設計メモ版160）。4席とも同じモデルが打ち、各席に最新の重みか過去の世代の重みを
混ぜて座らせる（席の決め方は `seating.py`）。最新の重みの席の判断は、すべて学習のデータ（`Segment`。局と席ごと）に
なり、過去の世代の席の判断は使わない。1つのプロセスで多くの対局を同時に進め、最新の重みの席が打った判断が一定の量
（`batch_decisions`。記録した全席の合計）に届いたら、新しい局を始めず、打ちかけの局を今の重みで打ち終えてから
PPO で更新し、そのデータを捨てる（終わった対局は貯めない）。1回の更新で使う局は、すべて同じ重み（最新の重みと、
その更新の世代）で打つ。東風戦・半荘戦の対局は、局の区切りで止めて、更新の後に次の局から続ける（止めた対局は、止めるとき保存せずに捨てる）。

世代：`gen_every` 回の更新ごとに、更新を終えた重みを RUN/generations/gen_<更新の番号8桁>.pt に残す（`generations.py`）。
更新の始めに、残した世代から `gens_per_update` 個を選び（設定の seed と更新の番号だけで決まる）、
その更新の間は変えない。

段階2は、設定の `mix_east`・`mix_half`（と `mix_single`）で対局の長さの割合を決める（既定は1局だけが100%で
段階1）。東風戦・半荘戦は対局の終わりまで続くが、学習のデータは終わった局の単位で集める。局の結果は、
局の前後の最終的なポイントの予測の差（予測のモデル RUN/outcome.pt は、先に
`python -m riichienv.ai.outcome --run RUN` で作る。段階2の間は固定）。

    python -m riichienv.ai.normalize --out RUN        # 先に、正規化の値を測る（1回だけ）
    python -m riichienv.ai.train --out RUN [--time-limit 600] [--resume] [--設定の名前 値 ...]

RUN の中のファイルと、止まり方（終了コード）は、docs/ai_runbook.md の3章。

画面の表示（設計メモ版161）：更新ごとは短い1行だけ。評価のたびに、report.py と同じ比べる表（評価の一覧と、
10回ずつの平均）を出し、RUN/report.txt に書く。ほかの値は log.jsonl にだけ残す。

作業場所の設定（config.py の WORKPLACE_FIELDS：device・rollout_device・torch_threads・n_envs・lock_timeout_min・
reads_workers）は、保存の中の値を使わない。`--resume` のときも、その端末で指定した値（なければ既定値）で
動く。始めるたびに、どの値で動いたかを log.jsonl に1行（event: start。端末の名前を含む）で残す。再開のときは、
保存のコードのコミット番号と今の番号を比べて、違えば警告する（event: commit_mismatch。止めない）。
別の端末が使っている印（lock.json）があれば、始めずに止まる（終了コード 4。`--take-over` で外して始める）。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import signal
import sys
import threading
import time

import numpy as np
import torch

from . import generations, memory, record, report
from .checkpoint import (
    TrainState,
    code_commit,
    load_checkpoint,
    prune_snapshots,
    resolve_device,
    resolve_rollout_device,
    restore,
    save_checkpoint,
)
from .config import (
    AiConfig,
    add_config_arguments,
    config_from_args,
    seed_ranges,
    train_seed_base,
    without_workplace,
)
from .evaluate import rank_growth, run_evaluation, run_evaluations
from .features import Normalizer
from .lock import EXIT_LOCKED, LockedError, RunLock, add_lock_argument, hostname
from .models import AiModels
from .monitor import summarize_segments
from .outcome import load_outcome
from .ppo import NonFiniteError, make_optimizer, ppo_update, set_learning_rates
from .runner import Actor, Runner, make_game_factory
from .seating import SeatContext

ENV_DECISIONS = 7.5  # 打ち終える段階で、1局あたり平均してこれだけ判断が増える（設計メモ版158の見積もり）
WARN_ENV_RATIO = 0.15  # n_envs × ENV_DECISIONS が目安のこの割合を超えたら警告する
EXIT_NON_FINITE = 2
EXIT_MEMORY = 3


class MemoryLimitError(RuntimeError):
    """メモリの使用量が上限（`max_memory_gb`）を超えた（保存してから止まった）。"""


def _append(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def truncate_jsonl(path: str, max_update: int) -> int:
    """記録のファイルから、更新の番号が `max_update` より後の行を取り除く。取り除いた行数を返す。"""
    if not os.path.exists(path):
        return 0
    kept, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                update = json.loads(line).get("update", 0)
            except json.JSONDecodeError:
                dropped += 1  # 書きかけの行
                continue
            if update > max_update:
                dropped += 1
            else:
                kept.append(line if line.endswith("\n") else line + "\n")
    if dropped:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(kept)
        os.replace(tmp, path)
    return dropped


def _describe(record: dict) -> str:
    """更新ごとの1行：更新の番号・学習中の素点・kl・clip・打ち切り・押し度・判断/秒・メモリ。
    ほかの値は log.jsonl にだけ残す。

    素点は、混ざった卓での最新の席の素点の増減÷1000（混ざった卓がなければ、全体の平均）。
    """
    nan = float("nan")
    score = record.get("delta_latest")
    if score is None:
        score = record["mean_score_delta"]
    mem = memory.total_gb(record)
    kl = f"{record.get('final_approx_kl', nan):.4f}".lstrip("0")
    clip = f"{record.get('final_clip_frac', nan):.2f}".lstrip("0")
    push = f"{record.get('push_mean', nan):.3f}".lstrip("0")
    stop = "あり" if record.get("early_stop") else "なし"
    return (
        f"更新{record['update']} 素点{score:+.2f} kl{kl} clip{clip} "
        f"打切{stop} 押{push} {record['decisions_per_sec']:.0f}判/秒 {mem:.1f}G"
    )


class StopSignals:
    """Ctrl-C（SIGINT）と SIGTERM を受けたら印を立てる。2回目は、すぐに終わる（SystemExit）。

    メインのスレッドでだけ働く（別のスレッドからは何もしない）。
    """

    def __init__(self, log):
        self.log = log
        self.requested = False
        self.count = 0
        self._old: dict[int, object] = {}

    def __enter__(self) -> StopSignals:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._old[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc) -> None:
        for sig, old in self._old.items():
            signal.signal(sig, old)  # type: ignore[arg-type]
        self._old.clear()

    def _handle(self, signum, frame) -> None:
        self.count += 1
        if self.count == 1:
            self.requested = True
            self.log("止める合図を受けた：今の更新が終わったところで保存して止まる（もう一度で、すぐに終わる）")
        else:
            self.__exit__()
            raise SystemExit(130)


def _setup(cfg: AiConfig, out: str, resume: bool, normalization: str | None, log):
    """フォルダ・正規化の値・モデルなどを用意する。再開なら、保存した状態に戻す。"""
    os.makedirs(out, exist_ok=True)
    norm_path = os.path.join(out, "normalization.json")
    if normalization:
        shutil.copyfile(normalization, norm_path)
    if not os.path.exists(norm_path) and not resume:
        raise SystemExit("正規化の値がない。先に `python -m riichienv.ai.normalize --out RUN` を実行する")

    payload = load_checkpoint(os.path.join(out, "checkpoint.pt")) if resume else None
    normalizer = Normalizer.from_dict(payload["normalizer"]) if payload else Normalizer.load(norm_path)
    if cfg.torch_threads > 0:
        torch.set_num_threads(cfg.torch_threads)
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    models = AiModels(cfg).to(device)
    optimizer = make_optimizer(models, cfg)
    generator = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    state = TrainState()
    if payload:
        state = restore(payload, models, optimizer, generator, rng)
        set_learning_rates(optimizer, cfg)  # 設定の学習率を使う（保存の中の値ではなく）
        log(f"再開：更新 {state.updates} 回、対局 {state.games} 局から")
        for name in ("log.jsonl", "eval.jsonl"):
            dropped = truncate_jsonl(os.path.join(out, name), state.updates)
            if dropped:
                log(f"  {name} から、更新 {state.updates} より後の {dropped} 行を取り除いた")
    else:
        normalizer.save(norm_path)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as f:
        f.write(cfg.to_json())  # 再開のときも、今の設定（引数で上書きした値を含む）を書く
    models.eval()
    saved_commit = payload.get("commit") if payload else None
    return normalizer, device, models, optimizer, generator, rng, state, saved_commit


def _weights(cfg: AiConfig) -> tuple[float, float, float] | None:
    """対局の長さの割合。東風戦・半荘戦が両方0なら None（設定の `game_mode` の1つの長さだけ）。"""
    if cfg.mix_east + cfg.mix_half <= 0:
        return None
    return (cfg.mix_single, cfg.mix_east, cfg.mix_half)


def _stage2(cfg: AiConfig, out: str, infer_device, log):
    """段階2の部品を用意する：(対局の長さの割合, 最終的なポイントの予測のモデル, 作ったときの検証の損失)。

    予測のモデルは、推論の場所（`infer_device`）に置く。
    """
    weights = _weights(cfg)
    if weights is None and ("east" in cfg.game_mode or "half" in cfg.game_mode):
        # 東風戦・半荘戦の割合が両方0のままだと、局の結果（Segment）が出ず、学習のデータが集まらない。
        raise SystemExit(
            f"game_mode が {cfg.game_mode} のときは、対局の長さの割合（--mix-east か --mix-half）も指定する"
            "（東風戦・半荘戦の学習は、局の結果に最終的なポイントの予測を使う）"
        )
    outcome = None
    if weights is not None:
        outcome_path = os.path.join(out, "outcome.pt")
        if not os.path.exists(outcome_path):
            raise SystemExit(
                "最終的なポイントの予測のモデルがない。先に `python -m riichienv.ai.outcome --run RUN` を実行する"
            )
        outcome, _, _ = load_outcome(outcome_path, infer_device)
    return weights, outcome, report.outcome_validation(out)


def _same_device(a: torch.device, b: torch.device) -> bool:
    return a.type == b.type and (a.index is None or b.index is None or a.index == b.index)


class Trainer:
    """学習の1回の実行。`run()` が更新を繰り返し、止まる条件で保存して終わる。"""

    def __init__(
        self, cfg: AiConfig, out: str, resume: bool, normalization: str | None, log, lock: RunLock | None = None
    ):
        self.cfg, self.out, self.log, self.lock = cfg, out, log, lock
        self.ckpt_path = os.path.join(out, "checkpoint.pt")
        self.log_path = os.path.join(out, "log.jsonl")
        self.eval_path = os.path.join(out, "eval.jsonl")
        self.significant: str | None = None  # 平均着順が有意に良いと確かめられたときの理由（止める）
        if cfg.train_opponents not in ("self", "machine"):
            raise SystemExit(f"train_opponents は self か machine（{cfg.train_opponents}）")
        self.snap_dir = os.path.join(out, "snapshots")
        (
            self.normalizer,
            self.device,
            self.models,
            self.optimizer,
            self.generator,
            self.rng,
            self.state,
            saved_commit,
        ) = _setup(cfg, out, resume, normalization, log)
        # 対局中の推論の場所。更新の場所と違うときは、重みの写しを置き、更新のたびに写し直す。
        self.infer_device = resolve_rollout_device(cfg, self.device)
        self.split = not _same_device(self.infer_device, self.device)
        self.infer_models = copy.deepcopy(self.models).to(self.infer_device).eval() if self.split else self.models
        weights, outcome, self.outcome_val = _stage2(cfg, out, self.infer_device, log)
        self.outcome_scale = cfg.outcome_scale
        # 世代：保存の更新より新しいものは使わない（続けて回したときと同じ世代だけを使う）。
        gone = generations.drop_generations_after(out, self.state.updates)
        if gone:
            log(f"保存の更新 {self.state.updates} より新しい世代 {gone} を消した")
        self.ctx = SeatContext()
        self.pool = generations.GenerationPool(
            out, lambda: AiModels(cfg).to(self.infer_device).eval(), cfg.gens_per_update
        )
        self.base = train_seed_base(cfg)
        ranges = seed_ranges(cfg)
        self.seed_limit = min(ranges[k][0] for k in ("eval_single", "eval_multi", "eval_confirm", "goal", "outcome"))
        self.runner = Runner(
            Actor(self.infer_models, self.infer_device, self.generator, greedy=False, outcome=outcome),
            cfg.n_envs,
            make_game_factory(
                cfg,
                self.normalizer,
                self.base,
                None,
                weights,
                need_outcome=weights is not None,
                keep_samples=False,
                mixed=cfg.train_opponents == "self",  # machine：学ぶ側1人と全ツッパの機械3人
                ctx=self.ctx,
                recorder=record.writer_from(cfg, out),
            ),
            start_index=self.state.games_started,
        )
        where = f"更新 {self.device}、推論 {self.infer_device}" if self.split else f"{self.device}"
        log(f"計算する場所：{where}、対局を同時に {cfg.n_envs} 局")
        if cfg.n_envs * ENV_DECISIONS > WARN_ENV_RATIO * cfg.batch_decisions:
            log(
                f"警告：同時に進める対局が多い（{cfg.n_envs} 局。1回の更新が目安の約 {ENV_DECISIONS} 判断×この数だけ"
                f"超える見込み）。目安（batch_decisions {cfg.batch_decisions}）の {WARN_ENV_RATIO:.0%} を超えるので、"
                f"--n-envs を {int(WARN_ENV_RATIO * cfg.batch_decisions / ENV_DECISIONS)} 以下にするとよい"
            )
        self._record_start(resume, saved_commit)

    def _record_start(self, resume: bool, saved_commit: str | None) -> None:
        """始めるたびに、どの値で動いたか（作業場所の設定・端末の名前など）を log.jsonl に1行残す。"""
        commit = code_commit()
        _append(
            self.log_path,
            {
                "update": self.state.updates,
                "event": "start",
                "host": hostname(),
                "pid": os.getpid(),
                "resume": resume,
                "workplace": self.cfg.workplace(),
                "device": str(self.device),
                "rollout_device": str(self.infer_device),
                "gpu": memory.gpu_kind(),
                "commit": commit,
            },
        )
        if resume and saved_commit != commit:
            msg = (
                f"警告：保存のコードの版（{saved_commit}）と、今のコードの版（{commit}）が違う。"
                "続きは動くが、同じコードで続けた学習とは言えない。同じ版で続けるなら、コードを合わせてやり直す"
            )
            self.log(msg)
            _append(
                self.log_path,
                {
                    "update": self.state.updates,
                    "event": "commit_mismatch",
                    "saved_commit": saved_commit,
                    "commit": commit,
                },
            )

    def save(self, path: str | None = None) -> None:
        save_checkpoint(
            path or self.ckpt_path,
            self.models,
            self.optimizer,
            self.cfg,
            self.normalizer,
            self.state,
            self.generator,
            self.rng,
        )

    def choose_generations(self) -> tuple[int, ...]:
        """この更新で使う世代を選び（更新の番号と seed だけで決まる）、重みを読んで、席の決め方と Actor に渡す。"""
        number = self.state.updates + 1
        chosen, gens = generations.select_generations(self.out, self.cfg, number, self.pool)
        self.runner.actor.set_gens(gens)
        self.ctx.update, self.ctx.gens = number, chosen
        return chosen

    def update_once(self, stop: StopSignals) -> dict:
        """データを集めて、1回更新して、その回の記録（log.jsonl の1行）を返す。評価の時期なら評価も打つ。"""
        cfg, state, runner = self.cfg, self.state, self.runner
        t0 = time.time()
        before = dict(runner.stats)
        chosen = self.choose_generations()
        games = runner.pump(learn_decisions=cfg.batch_decisions)  # 打ちかけの局は、今の重みで打ち終える
        t1 = time.time()
        finish_sec = runner.last_pump["finish_sec"]
        parked = runner.last_pump["parked"]
        try:
            metrics = ppo_update(self.models, self.optimizer, games, cfg, self.device, self.rng)
        except NonFiniteError as e:
            number = state.updates + 1
            _append(self.log_path, {"update": number, "event": "non_finite", "reason": str(e)})
            self.log(f"更新 {number}：{e}。保存せずに止める（保存は上書きしていない）")
            raise
        t2 = time.time()
        if self.split:
            self.infer_models.load_state_dict(self.models.state_dict())
        memory.empty_gpu_cache(memory.gpu_in_use(self.device, self.infer_device))
        watch = summarize_segments(games, self.outcome_scale)  # 見張りの値（最新の重みの席の集計）
        state.updates += 1
        state.games += watch["kyokus"]
        state.decisions += sum(g.n_decisions() for g in games)
        state.games_started = runner.index
        state.elapsed += t2 - t0
        collect = t1 - t0
        record = {
            "update": state.updates,
            "games_total": state.games,  # 学習に使った局の数の合計
            "decisions_total": state.decisions,
            "elapsed_sec": state.elapsed,  # 学習にかけた秒数の合計（評価を除く。再開をまたいだ合計）
            "gens": list(chosen),  # この更新で相手に混ぜた世代（更新の番号）
            # 記録した席の局の素点の増減÷1000 と、学習に使った局の結果（段階1では素点の増減、段階2では予測の差）。
            # 4席が最新の卓では、素点の増減の平均はほぼ0になる（強さの目安は delta_latest・delta_gen）。
            "mean_score_delta": float(np.mean([g.score_delta for g in games])) if games else 0.0,
            "mean_reward": float(np.mean([g.reward for g in games])) if games else 0.0,
            "decisions_per_sec": (runner.stats["decisions"] - before["decisions"]) / collect,
            "games_per_sec": (runner.stats["games"] - before["games"]) / collect,
            "collect_sec": collect,
            "finish_sec": finish_sec,  # 打ち終える段階（新しい局を始めず、打ちかけの局を打ち終える）の秒数
            "parked": parked,  # 局の区切りで止めて、次の更新に回した東風戦・半荘戦の対局の数
            "update_sec": t2 - t1,
            **watch,
            **metrics,
            **memory.usage(self.device, self.infer_device),
        }
        record["alerts"] = report.row_alerts(record, self.outcome_val)
        del games  # 学習のデータは捨てる
        evaluated = False
        if cfg.eval_every and state.updates % cfg.eval_every == 0 and not stop.requested:
            te = time.time()
            result = run_evaluations(self.infer_models, cfg, self.normalizer, self.infer_device)
            result["update"] = state.updates
            result["confirm"] = self.confirm_if_significant(result)
            if "half" in result:
                means = [r["half"]["rank_mean"] for r in report.read_jsonl(self.eval_path) if "half" in r]
                result["growth"] = rank_growth([*means, result["half"]["rank_mean"]], cfg.eval_multi_games)
            _append(self.eval_path, result)
            record["eval_sec"] = time.time() - te
            evaluated = True
        _append(self.log_path, record)
        self.log(_describe(record))
        for alert in record["alerts"]:
            self.log(f"  {alert}")
        if evaluated:
            self.show_tables()
        return record

    def confirm_if_significant(self, result: dict) -> dict | None:
        """半荘戦の評価の平均着順が水準を下回ったら、使っていない山で確かめ直す。k 回目は水準÷2^k で判定する。
        確かめ直しで下回ったら `self.significant` に理由を入れる（`run` が保存して止める）。"""
        cfg, half = self.cfg, result.get("half")
        if cfg.stop_alpha <= 0 or not half or half["rank_p"] >= cfg.stop_alpha:
            return None
        k = 1 + sum(1 for r in report.read_jsonl(self.eval_path) if r.get("confirm"))
        seed = seed_ranges(cfg)["eval_confirm"][0] + (k - 1) * cfg.confirm_games
        games = cfg.confirm_games
        out = run_evaluation(self.infer_models, cfg, self.normalizer, self.infer_device, games, seed, "half")
        level = cfg.stop_alpha / 2**k
        out.update(k=k, seed=seed, level=level, significant=out["rank_p"] < level)
        if out["significant"]:
            mean, p = out["rank_mean"], out["rank_p"]
            self.significant = f"半荘戦の平均着順 {mean:.3f}（p={p:.2g} < {level:.2g}、確かめ直し {k} 回目）"
        return out

    def show_tables(self) -> None:
        """評価のたびに、比べる表（report.py と同じ表）を出し、RUN/report.txt に書く（上書き）。"""
        text = report.run_tables(self.out)
        report.write_report_file(self.out, text)
        for line in text.splitlines():
            self.log(line)

    def touch_lock(self) -> None:
        """使用中の印の、最後に更新した時刻を新しくする。"""
        if self.lock is not None:
            self.lock.touch()

    def save_periodic(self) -> None:
        """設定の間隔で、世代・保存・番号つきの写しを残す。"""
        cfg, n = self.cfg, self.state.updates
        if cfg.gen_every and n % cfg.gen_every == 0:
            generations.save_generation(self.out, self.models, n, cfg)  # 次の更新から相手に混ざる
        if cfg.save_every and n % cfg.save_every == 0:
            self.save()
        if cfg.snapshot_every and n % cfg.snapshot_every == 0:
            os.makedirs(self.snap_dir, exist_ok=True)
            self.save(os.path.join(self.snap_dir, f"ckpt_{n:08d}.pt"))
            prune_snapshots(self.snap_dir, cfg.keep_snapshots)

    def check_seeds(self) -> None:
        if self.base + self.runner.index >= self.seed_limit:
            raise SystemExit(
                f"学習の山の番号（{self.base + self.runner.index}）が、評価などの山の範囲（{self.seed_limit}〜）に"
                "届いた。設定の seed を変えて、別のフォルダで学習し直す"
            )

    def run(self, time_limit: float | None, max_updates: int | None) -> TrainState:
        cfg, state = self.cfg, self.state
        began = time.time()
        done_updates = 0
        stop_reason = ""
        with StopSignals(self.log) as stop:
            while True:
                if stop.requested:
                    stop_reason = "止める合図"
                    break
                if self.significant:
                    stop_reason = self.significant
                    break
                if (time_limit is not None and time.time() - began >= time_limit) or (
                    max_updates is not None and done_updates >= max_updates
                ):
                    break
                self.check_seeds()
                self.touch_lock()
                record = self.update_once(stop)
                done_updates += 1
                self.save_periodic()
                self.touch_lock()
                if cfg.max_memory_gb > 0 and memory.total_gb(record) > cfg.max_memory_gb:
                    detail = f"プロセス {record['rss_gb']:.2f} GB"
                    if "footprint_gb" in record:  # macOS は物理フットプリントと比べている
                        detail = f"物理フットプリント {record['footprint_gb']:.2f} GB"
                    elif memory.gpu_of(record) == "mps":  # MPS は OS とメモリを分け合うので、足した量と比べている
                        detail += f" + MPS {memory.gpu_reserved_of(record):.2f} GB"
                    stop_reason = f"メモリの上限 {cfg.max_memory_gb} GB を超えた（{detail}）"
                    break
        dropped = self.runner.discard_parked()  # 局の区切りで止めた対局は、保存せずに捨てる
        _append(self.log_path, {"update": state.updates, "event": "parked_discarded", "count": dropped})
        if dropped:
            self.log(f"局の区切りで止めていた東風戦・半荘戦の対局 {dropped} 局は、保存せずに捨てた")
        self.save()
        self.log(f"保存した：{self.ckpt_path}（更新 {state.updates} 回）")
        if stop_reason.startswith("メモリ"):
            _append(self.log_path, {"update": state.updates, "event": "memory_limit", "reason": stop_reason})
            self.log(f"止めた：{stop_reason}。保存してある。メモリを空けるか、--n-envs を減らして --resume で再開する")
            raise MemoryLimitError(stop_reason)
        if stop_reason == self.significant:
            _append(self.log_path, {"update": state.updates, "event": "significant", "reason": stop_reason})
            self.log(f"止めた：{stop_reason}")
        elif stop_reason:
            _append(self.log_path, {"update": state.updates, "event": "stop_signal", "reason": stop_reason})
        return state


def train(
    cfg: AiConfig,
    out: str,
    resume: bool = False,
    time_limit: float | None = None,
    max_updates: int | None = None,
    normalization: str | None = None,
    log=print,
    take_over: bool = False,
) -> TrainState:
    """学習を回す。`time_limit`（秒）か `max_updates`（このプロセスでの更新の回数）、止める合図で止まり、保存する。

    損失か勾配のノルムが有限でなくなると `NonFiniteError`（保存せず）、メモリが上限を超えると
    `MemoryLimitError`（保存してから）を投げる。使用中の印（lock.json）で始められないときは `LockedError`。
    終わったとき（エラーを含む）は、印を外す。
    """
    with RunLock(out, cfg.lock_timeout_min, take_over, log) as lock:
        return Trainer(cfg, out, resume, normalization, log, lock).run(time_limit, max_updates)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="結果を置くフォルダ（リポジトリの外）")
    parser.add_argument("--resume", action="store_true", help="保存した続きから再開する")
    parser.add_argument("--time-limit", type=float, default=None, help="この秒数で止めて保存する")
    parser.add_argument("--max-updates", type=int, default=None, help="このプロセスでの更新の回数の上限")
    parser.add_argument(
        "--normalization", default=None, help="正規化の値のファイル（省略すると RUN の normalization.json）"
    )
    parser.add_argument("--config", default=None, help="設定の JSON ファイル")
    add_config_arguments(parser)
    add_lock_argument(parser)
    args = parser.parse_args(argv)
    base = None
    if args.resume:
        # 作業場所の設定（device など）は、保存の値を使わず、この端末で指定した値（なければ既定値）を使う
        base = without_workplace(load_checkpoint(os.path.join(args.out, "checkpoint.pt"))["config"])
    elif args.config:
        base = AiConfig.load(args.config)
    cfg = config_from_args(args, base)
    try:
        train(
            cfg, args.out, args.resume, args.time_limit, args.max_updates, args.normalization, take_over=args.take_over
        )
    except LockedError as e:
        print(f"始めずに止まる：{e}", file=sys.stderr)
        sys.exit(EXIT_LOCKED)
    except NonFiniteError:
        sys.exit(EXIT_NON_FINITE)
    except MemoryLimitError:
        sys.exit(EXIT_MEMORY)


if __name__ == "__main__":
    main()
