"""記録する数字（docs/sanma_zan_ai_design.md 6章）。学習の対局と評価の対局の、最新の重みの席（評価では、
新しい世代の席）の客観的な数字を集める。

日本語の名前で、数字だけを載せる。
"""

from __future__ import annotations

from collections import Counter

from riichienv import SanmaRule

from .play import Table

ROUND_NAMES = ("東1局", "東2局", "東3局", "南1局", "南2局", "南3局")

NAMES = {
    "games": "半荘の数（最新の重みの席の数）",
    "chips": "1半荘あたりのチップ",
    "score": "1半荘あたりの最終持ち点",
    "rank1": "1着の割合",
    "rank2": "2着の割合",
    "rank3": "3着の割合",
    "tobi": "トビの回数（1半荘あたり）",
    "win": "アガリ率（1局あたり）",
    "deal_in": "放銃率（1局あたり）",
    "riichi": "リーチ率（1局あたり）",
    "open_riichi": "オープンリーチ率（1局あたり）",
    "call": "副露率（1局あたり。ポン・大明槓をした局の割合）",
    "tenpai": "テンパイ率（1局あたり。アガった局と、流局でテンパイだった局。4人打ちの記録と同じ取り方）",
    "ippatsu_n": "一発の回数（1半荘あたり）",
    "ippatsu_chips": "一発のチップ（1半荘あたり）",
    "ura_n": "裏ドラの枚数（1半荘あたり）",
    "ura_chips": "裏ドラのチップ（1半荘あたり）",
    "pocchi_n": "白ポッチの回数（1半荘あたり）",
    "pocchi_chips": "白ポッチのチップ（1半荘あたり）",
    "yakuman_n": "役満の回数（1半荘あたり。役満祝儀の付くもの）",
    "yakuman_chips": "役満のチップ（1半荘あたり）",
    "flowers4_n": "華牌4枚の回数（1半荘あたり）",
    "flowers4_chips": "華牌4枚のチップ（1半荘あたり）",
    "tobi_chips": "飛び賞のチップ（1半荘あたり）",
    **{f"call_r{r}": f"副露率（{n}）" for r, n in enumerate(ROUND_NAMES)},
    **{f"win_r{r}": f"アガリ率（{n}）" for r, n in enumerate(ROUND_NAMES)},
    "settle_chips": "精算のチップ（1半荘あたり）",
}


NAGASHI = 60  # 流し（役の番号）


def _wins(s: Counter, wins: list[dict], pid: int, rule: SanmaRule) -> None:
    deal_in_rounds = {w["round"] for w in wins if w["loser"] == pid}
    s["deal_in"] += len(deal_in_rounds)  # ダブロンでも、1局に1回
    for w in wins:
        if w["winner"] != pid:
            continue
        nagashi = NAGASHI in w["yaku"]
        if not nagashi:  # 流しはアガリ率に入れない（役満祝儀は数える）
            s["win"] += 1
        payers = 1 if w["loser"] is not None else 2
        if w["ippatsu"]:
            s["ippatsu_n"] += 1
            s["ippatsu_chips"] += rule.chip_ippatsu * payers
        s["ura_n"] += w["ura"]
        s["ura_chips"] += w["ura"] * rule.chip_ura * payers
        if w["pocchi"]:
            s["pocchi_n"] += 1
            s["pocchi_chips"] += rule.chip_pocchi * payers
        if w["yakuman"]:
            s["yakuman_n"] += 1
            s["yakuman_chips"] += rule.chip_yakuman_ron if payers == 1 else rule.chip_yakuman_tsumo_each * 2
        if w["flowers"] == 4 and not nagashi:  # 流しには華牌4枚の祝儀は付かない
            s["flowers4_n"] += 1
            s["flowers4_chips"] += rule.chip_four_flowers_ron if payers == 1 else rule.chip_four_flowers_tsumo_each * 2


def _round_index(log: list[dict]) -> list[int]:
    """局（start_kyoku の順）ごとの、半荘の何局目か（0：東1局 … 5：南3局。連荘は同じ番号）。"""
    starts = [e for e in log if e["type"] == "start_kyoku"]
    if not starts:
        return []
    so = starts[0]["oya"]
    wind = {"E": 0, "S": 1, "W": 2, "N": 3}
    return [min(5, wind[e["bakaze"]] * 3 + (e["oya"] - so) % 3) for e in starts]


def _tenpai(s: Counter, log: list[dict], wins: list[dict], pid: int) -> None:
    """テンパイだった局の数（4人打ちの記録と同じ取り方：アガった局と、流局のときにテンパイだった局）。"""
    drawn = set()
    k = -1
    for e in log:
        if e["type"] == "start_kyoku":
            k += 1
        elif e["type"] == "ryukyoku" and e["tenpais"][pid]:
            drawn.add(k)
    won = {w["round"] for w in wins if w["winner"] == pid and NAGASHI not in w["yaku"]}
    s["tenpai"] += len(drawn | won)


def _per_round(s: Counter, log: list[dict], wins: list[dict], pid: int) -> None:
    """局（東1局〜南3局）ごとの、局の数・副露した局の数・アガった局の数。"""
    idx = _round_index(log)
    called = set()
    k = -1
    for e in log:
        if e["type"] == "start_kyoku":
            k += 1
        elif e.get("actor") == pid and e["type"] in ("pon", "daiminkan"):
            called.add(k)
    won = {w["round"] for w in wins if w["winner"] == pid and NAGASHI not in w["yaku"]}
    for k, r in enumerate(idx):
        s[f"kyoku_r{r}"] += 1
        s[f"call_r{r}"] += int(k in called)
        s[f"win_r{r}"] += int(k in won)


def _actions(s: Counter, log: list[dict], pid: int) -> None:
    kinds = {"reach_accepted": "riichi", "open_reach": "open_riichi", "pon": "call", "daiminkan": "call"}
    seen: dict[str, set] = {"riichi": set(), "open_riichi": set(), "call": set()}
    k = -1
    for e in log:
        if e["type"] == "start_kyoku":
            k += 1
        elif e.get("actor") == pid and e["type"] in kinds:
            seen[kinds[e["type"]]].add(k)
    for name, ks in seen.items():
        s[name] += len(ks)


def collect(tables: list[Table], rule: SanmaRule) -> dict:
    s: Counter = Counter()
    for t in tables:
        env = t.env
        log = env.mjai_log
        kyoku = sum(1 for e in log if e["type"] == "start_kyoku")
        ranks, scores, chips = env.ranks(), env.scores(), env.zan_chips()
        wins = env.zan_wins()
        for pid in range(3):
            if t.seats[pid] != 0:
                continue
            s["games"] += 1
            s["kyoku"] += kyoku
            s["chips"] += chips["total"][pid]
            s["score"] += scores[pid]
            s[f"rank{ranks[pid]}"] += 1
            s["tobi"] += int(scores[pid] <= 0)
            s["tobi_chips"] += chips["tobi"][pid]
            s["settle_chips"] += chips["settle"][pid]
            _wins(s, wins, pid, rule)
            _actions(s, log, pid)
            _per_round(s, log, wins, pid)
            _tenpai(s, log, wins, pid)
    g, k = max(1, s["games"]), max(1, s["kyoku"])
    out = {"games": s["games"]}
    for name in ("chips", "score", "tobi", "tobi_chips", "settle_chips"):
        out[name] = s[name] / g
    for r in (1, 2, 3):
        out[f"rank{r}"] = s[f"rank{r}"] / g
    for name in ("win", "deal_in", "riichi", "open_riichi", "call", "tenpai"):
        out[name] = s[name] / k
    for r in range(6):
        n = max(1, s[f"kyoku_r{r}"])
        out[f"call_r{r}"] = s[f"call_r{r}"] / n
        out[f"win_r{r}"] = s[f"win_r{r}"] / n
    for b in ("ippatsu", "ura", "pocchi", "yakuman", "flowers4"):
        out[b + "_n"] = s[b + "_n"] / g
        out[b + "_chips"] = s[b + "_chips"] / g
    return out


def table(row: dict) -> str:
    """日本語の名前と数字の表（報告用）。"""
    lines = []
    for k, name in NAMES.items():
        if k in row:
            v = row[k]
            lines.append(f"{name}\t{v:.4f}" if isinstance(v, float) else f"{name}\t{v}")
    return "\n".join(lines)
