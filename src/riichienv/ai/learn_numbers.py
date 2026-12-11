"""打牌選択モデルの学習（learn.py）の、記録と、進み具合の画面の数字。

学習の処理は、成績を集計しない。判断の場面の材料と、学ぶ席の局ごとの結果を、更新ごとに記録し（`record_steps`。
RUN/steps/）、評価の対局の結果を、評価ごとに記録する（`record_eval`。RUN/eval/）。画面の数字は、この記録から計算する
（`report_data`）。だから、画面に出すものを変えても、学習を止めずに済み、前の更新の分も出し直せる。
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from . import agent as ag
from . import nets, publish
from . import play as pl


def rank_stats(ranks) -> dict:
    """平均着順・標準誤差と、片側の p 値（帰無仮説：平均着順は 2.5。対立仮説：2.5 より小さい。正規近似）。"""
    r = np.asarray(ranks, dtype=np.float64)
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else 0.0
    z = (2.5 - float(r.mean())) / se if se > 0 else 0.0
    return {"rank_mean": float(r.mean()), "rank_stderr": se, "rank_p": 0.5 * math.erfc(z / math.sqrt(2))}


def by_rank(segs: list[pl.Segment]) -> list[dict]:
    """局の始まりの着順（1〜4位）ごとの、局の数（kyokus）・めくり合いに入った率（both_riichi。自分と、ほかの
    だれかが、どちらもリーチした局の割合）・放銃率（deal_in）・局の成績の標準偏差（reward_std）。"""
    out = []
    for rank in (1, 2, 3, 4):
        group = [g for g in segs if g.start_rank == rank]
        n = max(len(group), 1)
        rewards = np.array([g.reward for g in group]) if group else np.zeros(1)
        out.append(
            {
                "kyokus": len(group),
                "both_riichi": sum(g.seat in g.reached and len(g.reached) > 1 for g in group) / n,
                "deal_in": sum(
                    any(e["type"] == "hora" and e["target"] == g.seat != e["actor"] for e in g.events) for g in group
                )
                / n,
                "reward_std": float(rewards.std()),
            }
        )
    return out


PUSH_BINS = 5  # 押しの度合いの分布の、刻みの数（0〜0.2、…、0.8〜1）


def push_share(steps: list[pl.Step]) -> dict:
    """相手への押し（1 − その相手への引く度合い）の分布（刻みごとの割合）。場面と相手の組ごとに数える：全体（all）と、
    自分がリーチしていない場面での、リーチしている相手（vs_riichi）と、リーチしていない相手（vs_quiet）。リーチして
    いる相手の組の数も出す。"""
    if not steps:
        return {"all": [], "vs_riichi": [], "vs_quiet": [], "vs_riichi_pairs": 0}
    push = 1.0 - np.stack([_pull(st.choice) for st in steps])  # (場面, 相手)
    riichi = np.stack([st.scene.players[:, nets.RIICHI] > 0.5 for st in steps])  # (場面, 4)
    free = ~riichi[:, :1]
    vs, quiet = riichi[:, 1:] & free, ~riichi[:, 1:] & free
    bins = lambda v: [round(float(c), 4) for c in np.histogram(v, PUSH_BINS, (0.0, 1.0))[0] / max(v.size, 1)]  # noqa: E731
    return {
        "all": bins(push),
        "vs_riichi": bins(push[vs]),
        "vs_quiet": bins(push[quiet]),
        "vs_riichi_pairs": int(vs.sum()),
    }


def _tiles(scene) -> np.ndarray:
    """候補ごとの切る牌（候補の数）。切らない候補は −1。"""
    disc = np.asarray(scene.cand[:, nets.CAND_DISCARD : nets.CAND_DISCARD + 34], np.float32)
    return np.where(disc.sum(-1) > 0, disc.argmax(-1), -1)


PUSH_LINE = 0.5  # 相手への押し（1 − 引く度合い）がこれより小さい組を「引き指示」、これ以上を「押し指示」とする


def _pull(c) -> np.ndarray:
    """選んだものの、相手ごとの引く度合い（3）。引く度合いを持たないもの（相手ごとの引く度合いを足す前）は、
    全部の相手に 1 − 押しの度合い。"""
    if c.pull is None:
        return np.full(nets.OPPONENTS, 1.0 - c.push, np.float32)
    return np.asarray(c.pull, np.float32)


STEPS = "steps"  # 判断の場面の材料を、更新ごとに記録するフォルダ（RUN/steps/更新の番号.npz）


class StepRows:
    """判断の場面の材料の行（学習の記録 `record_steps` と、評価の記録 `record_eval` で共通）。局が終わるたびに `add` で
    場面を行にして、場面そのもの（網の入力）は持たない（評価の対局の場面を全部持つと、メモリが足りなくなるため）。

    場面ごと：選んだ候補の、打牌選択の網の確率（prob）、押しの度合い（push）、相手ごとの引く度合い（pull）、
    選んだ候補が牌を切るか（discard）、選んだ候補の相手ごとの危険度（danger。相手の読みのモデルが出した、当たる確率）、
    牌を切る候補の中での危険度のいちばん小さい値（cand_min）と平均（cand_mean）、相手ごとのリーチ（riichi）、自分の
    リーチ（own_riichi）、局の番号（seg。`add` した順）。"""

    KEYS = ("push", "pull", "discard", "danger", "cand_min", "cand_mean", "riichi", "prob", "own_riichi", "seg")

    def __init__(self):
        self.rows: dict[str, list] = {k: [] for k in self.KEYS}
        self.segs = 0

    def add(self, seg: pl.Segment) -> None:
        rows, nan = self.rows, np.full(nets.OPPONENTS, np.nan, np.float32)
        for st in seg.steps:
            c = st.choice
            tiles = _tiles(st.scene)
            cut_ = tiles >= 0
            danger = np.asarray(c.danger, np.float32) if c.danger is not None else None
            rows["push"].append(float(c.push))
            rows["pull"].append(_pull(c))
            rows["prob"].append(c.prob)
            rows["discard"].append(bool(cut_[c.action]))
            rows["danger"].append(danger[c.action] if danger is not None else nan)
            some = danger is not None and cut_.any()
            rows["cand_min"].append(danger[cut_].min(0) if some else nan)
            rows["cand_mean"].append(danger[cut_].mean(0) if some else nan)
            rows["riichi"].append(st.scene.players[1:, nets.RIICHI] > 0.5)
            rows["own_riichi"].append(bool(st.scene.players[0, nets.RIICHI] > 0.5))
            rows["seg"].append(self.segs)
        self.segs += 1

    def arrays(self) -> dict[str, np.ndarray]:
        arrays = {k: np.asarray(v) for k, v in self.rows.items()}
        if not self.rows["push"]:  # 場面がない：形だけそろえる
            arrays.update(
                pull=np.zeros((0, nets.OPPONENTS)),
                danger=np.zeros((0, nets.OPPONENTS)),
                riichi=np.zeros((0, 3), bool),
            )
            for k in ("cand_min", "cand_mean"):
                arrays[k] = np.zeros((0, nets.OPPONENTS))
            arrays["discard"] = arrays["discard"].astype(bool)
        for k in ("push", "pull", "danger", "cand_min", "cand_mean"):
            arrays[k] = arrays[k].astype(np.float16)
        arrays["prob"] = arrays["prob"].astype(np.float32)
        return arrays


def record_steps(run: str, update: int, segs: list[pl.Segment]) -> None:
    """判断の場面の材料（`StepRows`）と、学ぶ席の局ごとの結果（`kyoku_arrays`）を、更新ごとのファイル
    （RUN/steps/<更新の番号>.npz）に記録する。学習の処理は集計しない。画面の数字は、画面の数字を作る側が、この記録
    から計算する（`follow`）。だから、画面に出すものを変えても、学習を止めずに済み、前の更新の分も出し直せる。"""
    rows = StepRows()
    for seg in segs:
        rows.add(seg)
    folder = os.path.join(run, STEPS)
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(
        os.path.join(folder, f"{update:06d}.npz"),
        **rows.arrays(),
        **kyoku_arrays([seg.end() for seg in segs]),
    )


def kyoku_arrays(ends: list[pl.KyokuEnd]) -> dict[str, np.ndarray]:
    """局の結果（席ごとの局1つずつ）を、記録の配列にする。局ごと：席（k_seat）、親の席（k_oya）、和了で払われる本場の
    点数（k_honba_paid）、リーチしたか（k_riichi）、鳴いたか（k_called）、牌山が尽きた流局でテンパイしていたか
    （k_tenpai）。局の和了（本体の記録のまま。局の番号 h_seg、和了った席 h_actor、放銃した席 h_target（ツモなら和了った
    席）、席ごとの点数の動き h_deltas）と、流局（局の番号 r_seg、牌山が尽きた流局か r_exhausted）。"""
    hora = [(i, ev) for i, k in enumerate(ends) for ev in k.events if ev["type"] == "hora"]
    draws = [(i, ev) for i, k in enumerate(ends) for ev in k.events if ev["type"] == "ryukyoku"]
    return {
        "k_seat": np.asarray([k.seat for k in ends], np.int8),
        "k_oya": np.asarray([k.oya for k in ends], np.int8),
        "k_honba_paid": np.asarray([k.honba_paid for k in ends], np.int32),
        "k_riichi": np.asarray([k.riichi for k in ends], bool),
        "k_called": np.asarray([k.called for k in ends], bool),
        "k_tenpai": np.asarray([k.tenpai for k in ends], bool),
        "h_seg": np.asarray([i for i, _ in hora], np.int32),
        "h_actor": np.asarray([ev["actor"] for _, ev in hora], np.int8),
        "h_target": np.asarray([ev["target"] for _, ev in hora], np.int8),
        "h_deltas": np.asarray([ev["deltas"] for _, ev in hora], np.int32).reshape(-1, 4),
        "r_seg": np.asarray([i for i, _ in draws], np.int32),
        "r_exhausted": np.asarray([ev.get("reason") == "exhaustive_draw" for _, ev in draws], bool),
    }


def _opponent_push(rec) -> np.ndarray:
    """記録 `rec` の、場面ごとの相手への押し（1 − その相手への引く度合い。場面, 相手）。相手ごとの引く度合いを足す前の
    記録なら、押しの度合いが、全部の相手への押し。"""
    if "pull" in rec:
        return 1.0 - rec["pull"].astype(np.float32)
    return np.repeat(rec["push"].astype(np.float32)[:, None], nets.OPPONENTS, 1)


def riichi_push(rec) -> dict:
    """相手が立直する前と後の、その相手への押しの平均（記録 `rec` から）：自分が立直していない場面の、相手ごとの組の
    うち、立直していない相手への押しの平均（push_quiet）と、立直している相手への押しの平均（push_riichi）。押し引きの
    モデルが、相手の立直を見て引くようになったかを見る。組がなければ None。場面の材料のない記録なら、どちらも None。"""
    if "push" not in rec or "riichi" not in rec:
        return dict.fromkeys(("push_quiet", "push_riichi"))
    push = _opponent_push(rec)
    riichi = rec["riichi"] > 0.5
    free = ~(rec["own_riichi"] > 0.5)[:, None] if "own_riichi" in rec else np.ones((len(push), 1), bool)
    mean = lambda m: float(push[m].mean()) if m.any() else None  # noqa: E731
    return {"push_quiet": mean(~riichi & free), "push_riichi": mean(riichi & free)}


def follow(rec) -> dict:
    """押し引きの指示に従えたか（記録 `rec` から。数のまま返し、率は `learn_series`）。

    - 選択牌の危険度（候補と比べた形）：牌を切る候補を選んだ場面の、相手ごとの組のうち、候補の危険度に差がある組
      （候補の平均 ＞ 最小）を、その相手への指示で引き指示（fold）と押し指示（push）に分け、組の数（`*_pairs`）と、
      選んだ牌の危険度 − 候補の最小の和（`*_above`）と、候補の平均 − 候補の最小の和（`*_spread`）を数える。
      `*_above` ÷ `*_spread` が、0なら危険度がいちばん低い候補を選んだ、1なら候補を無作為に選んだのと同じ。危険度は、
      相手の読みのモデルが出した、当たる確率。"""
    push = _opponent_push(rec)
    danger = rec["danger"].astype(np.float64)
    low, mean = rec["cand_min"].astype(np.float64), rec["cand_mean"].astype(np.float64)
    spread = mean - low
    usable = rec["discard"][:, None] & ~np.isnan(danger) & (spread > 0)
    out = {}
    for side, mask in (("fold", push < PUSH_LINE), ("push", push >= PUSH_LINE)):
        both = usable & mask
        out[f"{side}_pairs"] = int(both.sum())
        out[f"{side}_above"] = float((danger - low)[both].sum())
        out[f"{side}_spread"] = float(spread[both].sum())
    return out


def follow_rates(rec) -> dict:
    """押し引き指示別の選択牌の危険度（`follow` の above ÷ spread。比べる組がなければ None）と、組の数。場面の材料の
    ない記録（場面を残す前の評価）なら、どれも None。"""
    if "push" not in rec:
        return dict.fromkeys(("fold", "push", "fold_pairs", "push_pairs"))
    f = follow(rec)
    rates = {s: f[f"{s}_above"] / f[f"{s}_spread"] if f[f"{s}_spread"] > 0 else None for s in ("fold", "push")}
    return {**rates, "fold_pairs": f["fold_pairs"], "push_pairs": f["push_pairs"]}


KYOKU_COUNTS = ("kyokus", "win", "deal_in", "riichi", "called", "draws", "exhausted", "draw_tenpai")


def kyoku_counts(rec) -> dict | None:
    """記録 `rec` の局の結果（`kyoku_arrays`）の数（数のまま返し、率は `kyoku_rates`）。学習の記録も評価の記録も、
    このAIの席の局。局の結果（本場の点数まで）を残していない記録なら None。

    局の数（kyokus。席ごとに1局）、和了・放銃・リーチ・鳴いた・流局（途中流局を含む）・牌山が尽きた流局・そのうち
    テンパイしていた局の数、和了・放銃した手の点数の合計（win_points・deal_in_points。払われた点数の合計から本場の分を
    除く。供託は入れない）、和了・放銃の、点数の区分ごとの数（win_classes・deal_in_classes。play.py の `hand_class`。
    同じ手の点数で決める）。"""
    if "k_honba_paid" not in rec:
        return None
    seat, oya = rec["k_seat"].astype(int), rec["k_oya"].astype(int)
    honba_paid = rec["k_honba_paid"].astype(int)
    out = {"kyokus": len(seat), "riichi": int(rec["k_riichi"].sum()), "called": int(rec["k_called"].sum())}
    out.update(win=0, deal_in=0, win_points=0, deal_in_points=0, win_classes=[0] * 5, deal_in_classes=[0] * 5)
    for g, actor, target, deltas in zip(rec["h_seg"], rec["h_actor"], rec["h_target"], rec["h_deltas"]):
        me = seat[g]
        side = "win" if actor == me else "deal_in" if target == me else None
        if side is None:
            continue
        out[side] += 1
        out[f"{side}_points"] += -int(sum(d for d in deltas if d < 0)) - int(honba_paid[g])  # 手の点数
        out[f"{side}_classes"][
            ag.hand_class({"actor": int(actor), "deltas": deltas.tolist()}, oya[g], honba_paid[g])
        ] += 1
    exhausted = rec["r_seg"][rec["r_exhausted"]]
    out["draws"] = len(np.unique(rec["r_seg"]))
    out["exhausted"] = len(np.unique(exhausted))
    out["draw_tenpai"] = int(rec["k_tenpai"][np.unique(exhausted)].sum())
    return out


EVALS = "eval"  # 評価の対局の結果を、評価ごとに記録するフォルダ（RUN/eval/更新の番号.npz）
TRIALS = "trials"  # 性能試験の結果を、試験ごと・評価ごとに記録するフォルダ（RUN/trials/試験/更新の番号.npz）
GENS = "gens"  # 残した世代の重みのフォルダ（RUN/gens/世代の番号.pt。learn.py の「世代」）
GENS_LOG = "gens.jsonl"  # 世代を残すたびの行（世代の番号、更新の回数、その評価の相手と平均着順）
MACHINE_GEN = -1  # 評価の相手が全ツッパの機械であることを表す番号（記録の against）


def gens_log(run: str) -> list[dict]:
    """世代を残すたびの行（RUN/gens.jsonl）。"""
    return _rows(os.path.join(run, GENS_LOG))


def record_eval(
    run: str,
    update: int,
    results: list[pl.Result],
    against: int = MACHINE_GEN,
    steps: StepRows | None = None,
    folder: str = EVALS,
) -> str:
    """評価の対局の結果を、評価ごとのファイル（RUN/<folder>/<更新の番号>.npz。既定は RUN/eval/）に記録し、その場所を
    返す。集計はしない。
    対局ごと：このAIの着順（g_rank）と成績（g_payoff）。局ごと：このAIの席から見た局の結果（`kyoku_arrays`）。
    評価の相手（against）：残した世代の番号（全ツッパの機械なら `MACHINE_GEN`）。場面ごと：このAIの席の判断の場面の
    材料（`steps`。`StepRows`）。評価の対局は、いちばん選びやすい候補を選ぶので、押し引きの指示に従えたか（`follow`）
    を、学習の対局（網の確率で選び、わざと選ぶ場面も混ざる）より、選び方の乱数を混ぜずに測れる。"""
    folder = os.path.join(run, folder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{update:06d}.npz")
    np.savez_compressed(
        path,
        g_rank=np.asarray([r.ranks[r.learner] for r in results], np.int8),
        g_payoff=np.asarray([r.payoff[r.learner] for r in results], np.float64),
        against=np.asarray(against, np.int64),
        **(steps.arrays() if steps is not None else {}),
        **kyoku_arrays([k for r in results for k in r.kyoku_log]),
    )
    return path


def eval_numbers(rec) -> dict:
    """評価の記録 `rec` から出す数字：評価の相手（against。記録にない古い評価は全ツッパの機械）、対局の数（games）、
    平均の成績と95%の幅（payoff・ci95）、平均着順と片側の p 値（`rank_stats`）、着順の分布（ranks）、局の結果の率
    （`kyoku_rates`。このAIの席の局）。"""
    pay, ranks = rec["g_payoff"], rec["g_rank"].astype(int)
    return {
        **follow_rates(rec),
        **riichi_push(rec),
        "against": int(rec["against"]) if "against" in rec else MACHINE_GEN,
        "games": len(ranks),
        "payoff": float(pay.mean()),
        "ci95": float(1.96 * pay.std(ddof=1) / math.sqrt(len(pay))) if len(pay) > 1 else 0.0,
        **rank_stats(ranks),
        "ranks": [float((ranks == k).mean()) for k in (1, 2, 3, 4)],
        **kyoku_rates([kyoku_counts(rec)]),
    }


def last_trial(run: str) -> int | None:
    """最後に性能試験を打った更新の回数（RUN/trials/ の記録から）。まだ打っていなければ None。"""
    folder = os.path.join(run, TRIALS)
    done = [
        int(name[:-4])
        for key in (os.listdir(folder) if os.path.isdir(folder) else ())
        for name in os.listdir(os.path.join(folder, key))
        if name.endswith(".npz")
    ]
    return max(done) if done else None


def trial_numbers(rec) -> dict:
    """性能試験（reward.py の `TRIALS`）で比べる、実際の結果（記録 `rec` のこのAIの席の局から）：局の数（kyokus）、
    和了率（win）、放銃率（deal_in）、和了の平均の点数（win_points）。"""
    r = kyoku_rates([kyoku_counts(rec)])
    return {
        "kyokus": r["kyokus"],
        "win": round(r["win"], 4),
        "deal_in": round(r["deal_in"], 4),
        "win_points": round(r["win_points"]),
    }


def eval_series(run: str) -> list[dict]:
    """評価ごとの、画面に出す数字（`REPORT_KEYS`）。評価の記録（RUN/eval/）から計算する。記録を残す前の評価は、
    評価の行（RUN/learn_eval.jsonl）に書いた数字を使う。"""
    folder = os.path.join(run, EVALS)
    out = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".npz"):
                with np.load(os.path.join(folder, name)) as rec:
                    out[int(name[:-4])] = {"update": int(name[:-4]), **eval_numbers(rec)}
    for row in _rows(os.path.join(run, "learn_eval.jsonl")):
        if row["update"] not in out and "rank_mean" in row:
            out[row["update"]] = {"against": MACHINE_GEN, **row}
    return [{k: out[u].get(k) for k in REPORT_KEYS} for u in sorted(out)]  # 古い評価の行にない数字は None


EVAL_SECONDS = 300.0  # 評価1回にかかる時間の目安（評価の行に時間が残っていないときに使う）


REPORT_KEYS = ("update", "against", "rank_mean", "ranks", "win", "deal_in", "win_points", "deal_in_points", "riichi")
REPORT_KEYS += ("call_rate", "fold", "push", "fold_pairs", "push_pairs")
REPORT_KEYS += ("push_quiet", "push_riichi")


def _rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def state(run: str, log: list[dict], evals: list[dict]) -> list[tuple[str, str, str]]:
    """画面の上の段：項目と、値と、添え書き。数字をいつ出したか、今どこにいるか、次の評価がいつごろか、PC が
    どれだけ使われているか（solo_report.py の `state` と同じ並び）。"""
    with open(os.path.join(run, "learn_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    every = cfg["learn_eval_every"]
    now = log[-1]["update"]
    per = float(np.mean([r["seconds"] for r in log[-5:]]))
    nxt = every * (now // every + 1)
    spent = evals[-1].get("seconds", EVAL_SECONDS) if evals else EVAL_SECONDS  # 評価そのものにかかる時間
    gens = gens_log(run)
    bench = f"世代{gens[-1]['gen']}" if gens else "全ツッパの機械"
    return [
        ("数字の時刻", time.strftime("%m/%d %H:%M"), ""),
        ("いま", f"更新{now}回", publish.moving(run, "learn_log.jsonl", per)),
        ("次の評価", f"更新{nxt}回", publish.when((nxt - now) * per + spent)),
        ("評価の相手", bench, f"残した世代 {len(gens)}個"),
        ("学習の対局", f"{sum(r['games'] for r in log):,}回", ""),
        ("更新1回", f"{per:.0f}秒", ""),
        *publish.machine(f"{log[-1]['footprint_gb']:.1f}GB"),
    ]


def learn_series(run: str) -> list[dict]:
    """学習の対局の記録（RUN/steps/）から、更新1回ごとに出す数字。局の結果（本場の点数まで）を残している記録だけ。

    - 押し引きの指示に従えたか（`follow`）：引き指示・押し指示それぞれの、選択牌の危険度を候補と比べた値（fold・push。
      選んだ牌の危険度 − 候補の最小 の和 ÷ 候補の平均 − 候補の最小 の和。0なら危険度がいちばん低い候補、1なら無作為と
      同じ。比べる組がなければ None）と組の数。
    - 局の結果（`kyoku_rates`。学ぶ席の局）。"""
    folder = os.path.join(run, STEPS)
    if not os.path.isdir(folder):
        return []
    out = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".npz"):
            continue
        with np.load(os.path.join(folder, name)) as rec:
            counts = kyoku_counts(rec)
            if counts is None:
                continue
            f = {**follow_rates(rec), **riichi_push(rec)}
        out.append({"update": int(name[:-4]), **f, **kyoku_rates([counts])})
    return out


def kyoku_rates(parts: list[dict | None]) -> dict:
    """局の結果の数（`kyoku_counts`）を合わせて、率にする。局の結果を残していない記録が1つでもあれば、どれも None。"""
    keys = ("win", "deal_in", "riichi", "call_rate", "draw", "draw_tenpai", "win_points", "deal_in_points")
    keys += ("win_classes", "deal_in_classes", "kyokus")
    if not parts or any(c is None for c in parts):
        return dict.fromkeys(keys)
    t = {k: sum(c[k] for c in parts) for k in (*KYOKU_COUNTS, "win_points", "deal_in_points")}
    n = max(t["kyokus"], 1)

    share = lambda name, d: [round(sum(c[name][i] for c in parts) / max(d, 1), 4) for i in range(5)]  # noqa: E731

    return {
        "win": t["win"] / n,
        "deal_in": t["deal_in"] / n,
        "riichi": t["riichi"] / n,
        "call_rate": t["called"] / n,
        "draw": t["draws"] / n,
        "draw_tenpai": t["draw_tenpai"] / max(t["exhausted"], 1),
        "win_points": t["win_points"] / max(t["win"], 1),
        "deal_in_points": t["deal_in_points"] / max(t["deal_in"], 1),
        "win_classes": share("win_classes", n),
        "deal_in_classes": share("deal_in_classes", n),
        "kyokus": t["kyokus"],
    }


def report_data(run: str) -> dict:
    """進み具合の画面（learn_report.html）に出す数字：上の段（`state`）、評価ごとの数字（`eval_series`）、残した世代
    （`gens_log`）、学習の対局の更新ごとの数字（`learn_series`）。見た目は、画面の側に書く。"""
    log, evals = _rows(os.path.join(run, "learn_log.jsonl")), _rows(os.path.join(run, "learn_eval.jsonl"))
    return {
        "state": state(run, log, evals) if log else [],
        "evals": eval_series(run),
        "gens": gens_log(run),
        "learn": learn_series(run),
    }
