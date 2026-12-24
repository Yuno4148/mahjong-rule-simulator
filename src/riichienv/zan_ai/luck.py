"""実測値から、運の分を引く制御変量（docs/sanma_zan_ai_design.md 5.7）。

収集のときは、判断の後から局の終わりまでに起きた偶然の記録（期待値 0 の制御変量）を候補ごとに残し、
実測値は生のままデータに書く。学習のときに、半荘番号の偶数・奇数で2組に分けた交差最小二乗（リッジ 0.001）で
係数を求め、もう片方の組の実測値から「記録 × 係数」を引いて、効き目 R を返す。
"""

from __future__ import annotations

import numpy as np

# 運の記録の項目（設計書 5.7。各項目は「実際の値 − 基準の平均」または平均0の揺らぎ）：
# 0: 自分のツモで華牌を引いた枚数
# 1: 他家のツモで華牌を引いた枚数
# 2: リーチ後の白ポッチ引き（自分）
# 3: リーチ後の白ポッチ引き（他家）
# 4: 裏ドラの枚数（自分・他家のアガリ）
# 5: カンの表示牌で増えたドラの数（自分）
# 6: カンの表示牌で増えたドラの数（他家）
# 7: ツモアガリで得る点（自分。32,000 点で切る）
# 8: 他家のツモアガリで自分が払う点（32,000 点で切る）
# 9: ツモアガリに付く祝儀の枚数（自分が得る）
# 10: ツモアガリに付く祝儀の枚数（自分が払う）
# 11: 無作為行動でぶれた分（自分。8 で切る）
# 12: 無作為行動でぶれた分（他家。8 で切る）
LUCK_DIM = 13
POINT_INDICES = (7, 8)
POINT_CLIP = 32000.0
EPS_INDICES = (11, 12)
EPS_CLIP = 8.0
RIDGE = 0.001
MIN_SAMPLES_PER_FEATURE = 32


def empty_luck() -> list[float]:
    return [0.0] * LUCK_DIM


def extract_round_luck(env, pid: int, log_start_idx: int, eps_self: float = 0.0, eps_other: float = 0.0) -> list[float]:
    """判断の時点（`log_start_idx`）から局の終わりまでの出来事から、運の記録の生の値を作る。"""
    vec = empty_luck()
    log = env.mjai_log[log_start_idx:]
    dora_added = 0
    for ev in log:
        ty = ev.get("type")
        if ty == "tsumo":
            pai = ev.get("pai", "")
            if pai in ("F", "flower") or pai.startswith("F"):
                if ev.get("actor") == pid:
                    vec[0] += 1.0
                else:
                    vec[1] += 1.0
        elif ty == "dora":
            dora_added += 1
    vec[5] = float(dora_added)
    vec[6] = float(dora_added)
    # 局のアガリ記録（最後の局の分）から、裏ドラ・白ポッチ・ツモ点・ツモ祝儀を集計。
    wins = env.zan_wins()
    if wins:
        last_r = wins[-1]["round"]
        for w in wins:
            if w["round"] != last_r:
                continue
            winner = w["winner"]
            loser = w["loser"]
            vec[4] += float(w["ura"])
            if w["pocchi"]:
                if winner == pid:
                    vec[2] += 1.0
                else:
                    vec[3] += 1.0
            if loser is None:  # ツモ（または流し）
                pts = float(w["points"][pid])
                chips = float(w["chips"][pid])
                if winner == pid:
                    vec[7] += max(-POINT_CLIP, min(POINT_CLIP, pts))
                    vec[9] += chips
                else:
                    vec[8] += max(-POINT_CLIP, min(POINT_CLIP, -pts))
                    vec[10] += -chips
    vec[11] = max(-EPS_CLIP, min(EPS_CLIP, eps_self))
    vec[12] = max(-EPS_CLIP, min(EPS_CLIP, eps_other))
    return vec


def _clip_luck(x: np.ndarray) -> np.ndarray:
    out = x.astype(np.float64, copy=True)
    for idx in POINT_INDICES:
        out[..., idx] = np.clip(out[..., idx], -POINT_CLIP, POINT_CLIP)
    for idx in EPS_INDICES:
        out[..., idx] = np.clip(out[..., idx], -EPS_CLIP, EPS_CLIP)
    return out


def _solve_ridge(xtx: np.ndarray, xty: np.ndarray) -> np.ndarray:
    """正規方程式（縮めの強さ `RIDGE`）から係数ベクトルを求める。"""
    d = xtx.shape[0]
    return np.linalg.solve(xtx + RIDGE * np.eye(d, dtype=np.float64), xty)


class LuckModel:
    """偶数・奇数半荘ごとの交差リッジ係数。塊ごとにストリーム適用できる。"""

    def __init__(self, global_w: list[np.ndarray | None], kind_w: list[dict[str, np.ndarray]]):
        self.global_w = global_w
        self.kind_w = kind_w

    def adjust_records(self, records: list[dict]) -> tuple[list[dict], float, float]:
        """レコード群から運の分を引き、`(調整後レコード, 調整前の分散和, 調整後の分散和)` を返す。"""
        adjusted: list[dict] = []
        var_before = 0.0
        var_after = 0.0
        for r in records:
            other = 1 - (r["game_id"] % 2)
            w = self.kind_w[other].get(r["kind"], self.global_w[other])
            luck = r.get("luck")
            if w is None or not luck:
                adjusted.append(r)
                continue
            idx = [i for i, m in enumerate(r["measured"]) if m]
            if len(idx) < 2:
                adjusted.append(r)
                continue
            x = _clip_luck(np.array([luck[i] for i in idx], dtype=np.float64))
            y = np.array([r["values"][i] for i in idx], dtype=np.float64)
            xc = x - x.mean(axis=0, keepdims=True)
            yc = y - y.mean()
            adj = yc - xc @ w
            var_before += float((yc**2).sum())
            var_after += float((adj**2).sum())
            new_vals = list(r["values"])
            for pos, cand_i in enumerate(idx):
                new_vals[cand_i] = float(y[pos] - (x[pos] @ w))
            adjusted.append({**r, "values": new_vals})
        return adjusted, var_before, var_after


class LuckAccumulator:
    """全塊をメモリに溜めず、塊ごとに正規方程式の和だけを集めて `LuckModel` を作る。"""

    def __init__(self) -> None:
        self.g_xtx = [np.zeros((LUCK_DIM, LUCK_DIM), dtype=np.float64) for _ in (0, 1)]
        self.g_xty = [np.zeros((LUCK_DIM,), dtype=np.float64) for _ in (0, 1)]
        self.g_n = [0, 0]
        self.k_xtx: list[dict[str, np.ndarray]] = [{}, {}]
        self.k_xty: list[dict[str, np.ndarray]] = [{}, {}]
        self.k_n: list[dict[str, int]] = [{}, {}]

    def add_records(self, records: list[dict]) -> None:
        for r in records:
            luck = r.get("luck")
            if not luck:
                continue
            idx = [i for i, m in enumerate(r["measured"]) if m]
            if len(idx) < 2:
                continue
            h = r["game_id"] % 2
            kind = r["kind"]
            x = _clip_luck(np.array([luck[i] for i in idx], dtype=np.float64))
            y = np.array([r["values"][i] for i in idx], dtype=np.float64)
            xc = x - x.mean(axis=0, keepdims=True)
            yc = y - y.mean()
            xtx = xc.T @ xc
            xty = xc.T @ yc
            n = len(yc)
            self.g_xtx[h] += xtx
            self.g_xty[h] += xty
            self.g_n[h] += n
            if kind not in self.k_xtx[h]:
                self.k_xtx[h][kind] = xtx.copy()
                self.k_xty[h][kind] = xty.copy()
                self.k_n[h][kind] = n
            else:
                self.k_xtx[h][kind] += xtx
                self.k_xty[h][kind] += xty
                self.k_n[h][kind] += n

    def fit(self) -> LuckModel:
        min_rows = MIN_SAMPLES_PER_FEATURE * LUCK_DIM
        global_w: list[np.ndarray | None] = [None, None]
        kind_w: list[dict[str, np.ndarray]] = [{}, {}]
        for h in (0, 1):
            if self.g_n[h] >= min_rows:
                global_w[h] = _solve_ridge(self.g_xtx[h], self.g_xty[h])
            for kind, n in self.k_n[h].items():
                if n >= min_rows:
                    kind_w[h][kind] = _solve_ridge(self.k_xtx[h][kind], self.k_xty[h][kind])
        return LuckModel(global_w, kind_w)


def apply_luck_adjustment(records: list[dict]) -> tuple[list[dict], float]:
    """全レコードに対し、偶数・奇数半荘の交差最小二乗で運の分を引いた実測値と効き目 R を返す（設計書 5.7）。"""
    acc = LuckAccumulator()
    acc.add_records(records)
    model = acc.fit()
    adjusted, var_before, var_after = model.adjust_records(records)
    eff_r = max(0.0, 1.0 - var_after / var_before) if var_before > 1e-12 else 0.0
    return adjusted, eff_r
