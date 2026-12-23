"""学習中だけの補助出力の正解と誤差（docs/sanma_zan_ai_design.md 5.9）。

打つときは使わない。学習のときだけ、次の2つを当てる出力を全体の誤差に足す：
  K ×［ 0.01 ×（相手の手の読みの誤差の和）＋ 0.01 ×（候補を打った後の結果の誤差の平均）］
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from riichienv import calculate_shanten_3p

from . import model as zm

# 相手1人あたりの補助出力の幅：テンパイ1 + 向聴数クラス4 + 待ち34 = 39。
OPP_OUT_DIM = 1 + 4 + 34
# 候補1つあたりの結果の補助出力の幅：局の終わり方8 + テンパイ1 + アガリ点1 + 放銃点1 + 持ち点増減1 + 祝儀飛び賞1 = 13。
OUTCOME_OUT_DIM = 8 + 1 + 4
AUX_WEIGHT = 0.01
WIN_KINDS = (zm.TSUMO, zm.RON, zm.POCCHI)
VALID_3P_KINDS = (0, *range(8, 34))


def extract_opp_targets(env, pid: int) -> list[dict]:
    """判断の時点の相手2人（下家・上家）の手の読みの正解を作る（打つときの入力には使わない）。"""
    hands = env.hands
    out = []
    for o in (1, 2):
        seat = (pid + o) % 3
        raw = [t for t in hands[seat] if t < 136]
        has_flower = len(raw) != len(hands[seat])
        sh = int(calculate_shanten_3p(raw)) if raw else 6
        tenpai = (not has_flower) and sh == 0
        sh_cls = min(3, max(0, sh))
        waits = [0.0] * 34
        if tenpai and len(raw) < 14:
            counts = [0] * 34
            for t in raw:
                counts[t // 4] += 1
            for k in VALID_3P_KINDS:
                if counts[k] < 4 and calculate_shanten_3p([*raw, k * 4]) == -1:
                    waits[k] = 1.0
        out.append({"tenpai": 1.0 if tenpai else 0.0, "shanten_cls": sh_cls, "waits": waits})
    return out


def extract_outcome_target(env, pid: int, score_before: int, bonus_before: int, log_start_idx: int) -> dict:
    """本線か打ち直しの局の結果から、候補を打った後の結果の正解を作る（設計書 5.9）。"""
    scores = env.scores()
    chips = env.zan_chips()
    bonus_after = int(chips["bonus"][pid] + chips["tobi"][pid])
    score_diff = (int(scores[pid]) - score_before) / 10000.0
    bonus_diff = (bonus_after - bonus_before) / 20.0

    # 局の終わり方（0:自分ツモ 1:自分ロン 2:放銃 3:他家ツモ 4:他家どうしロン 5:流局テンパイ 6:流局ノーテン 7:流し）
    end_type = 6
    tenpai_reached = 0.0
    win_pts = 0.0
    deal_in_pts = 0.0

    wins = env.zan_wins()
    last_round_wins = []
    if wins:
        last_r = wins[-1]["round"]
        seg = env.mjai_log[log_start_idx:]
        has_hora = any(e.get("type") == "hora" for e in seg)
        has_ryukyoku = any(e.get("type") == "ryukyoku" for e in seg)
        if has_hora:
            last_round_wins = [w for w in wins if w["round"] == last_r]
        elif has_ryukyoku:
            for e in reversed(seg):
                if e.get("type") == "ryukyoku":
                    tenpais = e.get("tenpais") or [False, False, False]
                    if tenpais[pid]:
                        end_type = 5
                        tenpai_reached = 1.0
                    else:
                        end_type = 6
                    break

    if last_round_wins:
        nagashi = any(60 in w["yaku"] for w in last_round_wins)
        if nagashi:
            end_type = 7
        else:
            my_win = next((w for w in last_round_wins if w["winner"] == pid), None)
            my_deal = next((w for w in last_round_wins if w["loser"] == pid), None)
            if my_win is not None:
                tenpai_reached = 1.0
                win_pts = max(0.0, float(my_win["points"][pid])) / 48000.0
                end_type = 0 if my_win["loser"] is None else 1
            elif my_deal is not None:
                deal_in_pts = max(0.0, float(-my_deal["points"][pid])) / 48000.0
                end_type = 2
            elif any(w["loser"] is None for w in last_round_wins):
                end_type = 3
            else:
                end_type = 4

    return {
        "end_type": end_type,
        "tenpai": tenpai_reached,
        "win_pts": win_pts,
        "deal_in_pts": deal_in_pts,
        "score_diff": score_diff,
        "bonus_diff": bonus_diff,
    }


def aux_loss(
    opp_pred: Tensor,
    outcome_pred: Tensor,
    recs: list[dict],
    measured: Tensor,
    kind: Tensor,
    device: torch.device,
) -> Tensor:
    """補助出力の誤差：0.01 ×（相手の手の読みの誤差の和）＋ 0.01 ×（候補を打った後の結果の誤差の平均）。"""
    b = len(recs)
    opp_loss = torch.zeros((), device=device)
    has_opp = [i for i, r in enumerate(recs) if r.get("opp")]
    if has_opp:
        p = opp_pred[has_opp]
        t_tenpai = torch.tensor(
            [[recs[i]["opp"][o]["tenpai"] for o in (0, 1)] for i in has_opp], dtype=torch.float32, device=device
        )
        t_sh = torch.tensor(
            [[recs[i]["opp"][o]["shanten_cls"] for o in (0, 1)] for i in has_opp], dtype=torch.long, device=device
        )
        t_waits = torch.tensor(
            [[recs[i]["opp"][o]["waits"] for o in (0, 1)] for i in has_opp], dtype=torch.float32, device=device
        )
        l_tenpai = F.binary_cross_entropy_with_logits(p[..., 0], t_tenpai)
        l_sh = F.cross_entropy(p[..., 1:5].reshape(-1, 4), t_sh.reshape(-1))
        l_waits = F.binary_cross_entropy_with_logits(p[..., 5:39], t_waits)
        opp_loss = l_tenpai + l_sh + l_waits

    outcome_loss = torch.zeros((), device=device)
    rows_p, t_end, t_ten, t_reg = [], [], [], []
    is_win_kind = torch.isin(kind, torch.tensor(WIN_KINDS, device=device))
    for i in range(b):
        outs = recs[i].get("outcomes")
        if not outs:
            continue
        for c, oc in outs.items():
            ci = int(c)
            if ci < measured.shape[1] and bool(measured[i, ci]) and not bool(is_win_kind[i, ci]):
                rows_p.append(outcome_pred[i, ci])
                t_end.append(oc["end_type"])
                t_ten.append(oc["tenpai"])
                t_reg.append([oc["win_pts"], oc["deal_in_pts"], oc["score_diff"], oc["bonus_diff"]])
    if rows_p:
        op = torch.stack(rows_p, dim=0)
        l_end = F.cross_entropy(op[:, :8], torch.tensor(t_end, dtype=torch.long, device=device))
        l_ten = F.binary_cross_entropy_with_logits(op[:, 8], torch.tensor(t_ten, dtype=torch.float32, device=device))
        l_reg = F.mse_loss(op[:, 9:13], torch.tensor(t_reg, dtype=torch.float32, device=device))
        outcome_loss = (l_end + l_ten + l_reg) / 3.0

    return AUX_WEIGHT * opp_loss + AUX_WEIGHT * outcome_loss
