"""打牌選択モデルを学ばせる側が作るもの（モデルの外。設計書9章「打牌選択だけを学ばせる段階」「5. 打牌の選択」）：
押し引きのお題（`PushOrders`）、打牌選択モデルの報酬関数（`candidate_scores`）、相手の読みのモデルの局の結末の
見込みの正解（`end_labels`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from . import agent as ag
from . import nets

if TYPE_CHECKING:
    from .play import Segment


MELD_OWNER = 0  # 副露のトークンの、だれの副露か（自分から見た4人の印）の始まり（inputs.rs の `meld_tokens`）
MELD_ANKAN = 4 + 3  # 副露のトークンの、暗槓の印
THREAT_PER_MELD = 0.25  # 押し引きのお題で、副露1つごとに上げる相手の脅威


class PushOrders:
    """押し引きのお題（agent.py の `choose` に渡す。押し引きのモデルを学ばせるまで、仮に決める）：押しの度合い（B）と、
    相手ごとの引く度合い（B, 3）。卓が席ごとに持つ乱数（`draws` で局の始まりに引き、`walk` で1巡ごとに動かす）から作る。

    - 押しの度合い：自分の手を和了に向けてどれくらい押し進めるか（0〜1）。押しは相手に向けてするものではないので、
      自分の手について1つ。リーチしている相手の人数（0人、1人、2人以上）ごとに、決まった値か、その席の乱数
      （`push_rule`。既定は 0人なら1、1人なら乱数、2人以上なら0。乱数は局の始まりに引く）。
    - 相手ごとの引く度合い：その相手への放銃をどれくらい避けるか（0〜1）。相手ごとに、その場面の相手の様子で決める
      （`pulls`）。リーチしている相手には1（`riichi_pull`。性能試験の全ツッパでは0）。副露のない相手には0（ダマテンは
      警戒しない）。副露のある相手には、
      副露1つ（暗槓は数えない）ごとに脅威を0.25上げ（4つで1）、脅威 ×（1 − 自分の手の良さ）。自分の手の良さは、
      手牌価値モデルの狙い（速度、3900以上、7700以上、跳満以上）ごとの届く見込み（狙いを満たして和了する確率の、
      全部の候補の平均）の平均。手が良いほど、副露した相手にも押せる。
    - 足し引きで作る押しと引き（`push_rule` が `WALK`。2026-12-06。上の押しの度合いと引く度合いの決め方の代わり）：
      押しの度合いは局の始まりを1、相手ごとの引く度合いは局の始まりを0にし、そこから乱数で引いた量を足し引きする。
      その席が牌を1枚切るたび（1巡ごと）に、押しから引き、相手ごとの引きに足す（中心 `turn`）。相手がリーチしている
      と、リーチしている相手1人ごとに押しから引き（中心は、今の決まりでリーチ1人ごとに押しが下がる平均 0.5 の
      `scale` 倍）、その相手への引きに足す（中心は、今の決まりのリーチの値1の `scale` 倍）。相手が副露していると、
      副露1つごとに、その相手への引きに足す（中心は、今の決まりの副露1つの脅威 0.25 の `scale` 倍）。足し引きした
      結果は0〜1に収める。量はどれもラプラス分布（正規分布より裾が広く、たまに大きく外れる）で引き、幅は、量が
      逆向き（押しが上がる、引きが下がる）になる割合が `reverse` になるように、中心から決める（中心 ÷ ln(0.5 ÷
      `reverse`)）。リーチと副露のときの量は局の始まりに引いておき、場面ごとに、そのときのリーチと副露の数だけ使う。
      決まった値に固定せず、たいていは今の決まりに近い向きに、ときどき外れた値になるので、打牌選択モデルは、場面の
      様子からではなく、度合いを読んで打つことを学ぶ（固定の値だと、指示を読まなくても場面の様子から分かるので、
      度合いに従う打ち方を学ばなかった）。"""

    # 押しの度合いの決め方の既定：リーチしている相手が0人、1人、2人以上のときの値（None は、その席の乱数。
    # 設定の `learn_push_rule` で変えられる）
    PUSH_RULE = (1.0, None, 0.0)
    WALK = "walk"  # 押しと引きを、局の始まりから足し引きで作る（`learn_push_rule` の walk）

    # 足し引きで作る押しと引きの既定（設定の `learn_order_scale`・`learn_order_turn`・`learn_order_reverse`）。
    # 2026-12-06 に利用者と決めた。scale：今の決まりの値の 0.7 倍を中心にする。turn：1局でその席が切る牌は
    # およそ12〜18枚なので、リーチも副露もない相手への引きが、局の終わりに 0.25〜0.35 ほどになる。reverse：相手の
    # リーチで押しから引く量（中心 0.35）の幅を 0.2 にしたときの、逆向きになる割合
    SCALE = 0.7
    TURN = 0.02
    REVERSE = 0.087
    # 今の決まりの値：リーチしている相手への引き、副露1つの脅威、リーチしている相手1人ごとの押しの下がり（平均）
    RIICHI_PULL, MELD_PULL, RIICHI_PUSH = 1.0, THREAT_PER_MELD, 0.5

    # 席ごとの乱数の並び（`draws`）：押しの度合いの乱数（1）に続けて、1巡ごとに足し引きした量の合計（押し1と相手ごとの
    # 引き3）、リーチしている相手1人目・2人目・3人目で押しから引く量（3）、相手ごとのリーチで引きに足す量（3）、相手
    # ごとの副露1つ目〜4つ目で引きに足す量（3 × 4）
    AT_TURN = 1
    AT_DROP = AT_TURN + 1 + nets.OPPONENTS
    AT_RIICHI = AT_DROP + nets.OPPONENTS
    AT_MELD = AT_RIICHI + nets.OPPONENTS
    WIDTH = AT_MELD + nets.OPPONENTS * 4

    def __init__(
        self,
        push_rule: tuple[float | None, ...] | str = PUSH_RULE,
        scale: float = SCALE,
        turn: float = TURN,
        reverse: float = REVERSE,
        riichi_pull: float = RIICHI_PULL,
    ):
        if not (0.0 < scale and 0.0 <= turn and 0.0 < reverse < 0.5):
            raise ValueError("足し引きの量の倍率は正、1巡ごとの量は0以上、逆向きになる割合は0〜0.5")
        if push_rule != self.WALK and (
            len(push_rule) != 3 or any(v is not None and not 0.0 <= v <= 1.0 for v in push_rule)
        ):
            raise ValueError(
                "押しの度合いの決め方は、リーチしている相手が0人、1人、2人以上のときの値（0〜1か rand）を3つ"
            )
        if not 0.0 <= riichi_pull <= 1.0:
            raise ValueError("リーチしている相手への引く度合いは0〜1")
        self.push_rule = push_rule if push_rule == self.WALK else tuple(push_rule)
        self.scale, self.turn, self.reverse = scale, turn, reverse
        self.riichi_pull = riichi_pull

    @classmethod
    def parse_rule(cls, text: str) -> tuple[float | None, ...] | str:
        """設定の `learn_push_rule`（"1,rand,0" の形か walk）を、押しの度合いの決め方にする（rand は None。walk は、
        押しと引きを足し引きで作る `WALK`）。"""
        if text.strip() == cls.WALK:
            return cls.WALK
        return tuple(None if v.strip() == "rand" else float(v) for v in text.split(","))

    def _laplace(self, rng: np.random.Generator, center: float, n: int) -> np.ndarray:
        """足し引きする量：中心 `center` のラプラス分布から `n` 個。幅は、逆向きになる割合が `reverse` になるように
        決める。"""
        return rng.laplace(center, center / np.log(0.5 / self.reverse), n)

    @classmethod
    def from_config(cls, cfg, evaluation: bool = False, trial: Trial | None = None) -> PushOrders:
        """設定（config.py の `AiConfig`）から作る。`evaluation` なら、評価の対局の押しの決め方。`trial`（性能試験。
        `TRIALS`）を渡すと、評価の対局のお題のうち、その試験が決めるものだけを替える。"""
        rule = cfg.learn_eval_push_rule if evaluation else cfg.learn_push_rule
        pull = cls.RIICHI_PULL
        if trial is not None:
            rule = trial.push_rule or rule
            pull = trial.riichi_pull
        return cls(cls.parse_rule(rule), cfg.learn_order_scale, cfg.learn_order_turn, cfg.learn_order_reverse, pull)

    def draws(self, rng: np.random.Generator) -> list[np.ndarray]:
        """卓が局の始まり（と、同じ局を打ち直すとき）に席ごとに引く乱数（席4つ × WIDTH）：押しの度合いの乱数（0〜1に
        均等）と、足し引きする量（`WALK`）。"""
        out = []
        for _ in range(4):
            o = nets.OPPONENTS
            walked = [
                np.zeros(1 + o),  # 1巡ごとに足し引きした量の合計（局の始まりは0）
                self._laplace(rng, self.scale * self.RIICHI_PUSH, o),
                self._laplace(rng, self.scale * self.RIICHI_PULL, o),
                self._laplace(rng, self.scale * self.MELD_PULL, o * 4),
            ]
            out.append(np.concatenate([[rng.random()], *walked]).astype(np.float32))
        return out

    def walk(self, draw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """その席が牌を1枚切った（1巡進んだ）ときの、その席の乱数（`draws` の1席分）：1巡ごとに足し引きする量を足す。"""
        out = draw.astype(np.float32).copy()
        if len(out) >= self.WIDTH:
            out[self.AT_TURN : self.AT_DROP] += self._laplace(rng, self.turn, 1 + nets.OPPONENTS)
        return out

    def __call__(self, x: dict, u: Tensor, odds: Tensor, **_) -> tuple[Tensor, Tensor]:
        """`u`（B, WIDTH）は場面ごとの、その席の乱数（`draws`・`walk`）。`odds`（B, C, ODDS_DIM）は手牌価値モデルの
        候補ごとの確率（agent.py の `solo_odds`。詰め物の候補は0）。ほかのキーワード（網・相手の読み）は使わない。"""
        if self.push_rule == self.WALK:
            return self._walked(x, u)
        riichi = (x["players"][:, 1:4, nets.RIICHI].float() > 0.5).sum(-1)  # (B,)
        rand = u[:, 0]
        by = [rand if v is None else torch.full_like(rand, v) for v in self.push_rule]  # 人数ごとの押しの度合い
        g = torch.where(riichi == 0, by[0], torch.where(riichi == 1, by[1], by[2]))
        return g, pulls(x, odds, self.riichi_pull)

    def _walked(self, x: dict, u: Tensor) -> tuple[Tensor, Tensor]:
        """足し引きで作る押しと引き（`WALK`）。乱数の並びが足りない（足し引きの量を持たない）場面は、局の始まりと同じ
        （押し1、引き0）として扱う。"""
        o = nets.OPPONENTS
        if u.shape[1] < self.WIDTH:
            u = torch.nn.functional.pad(u, (0, self.WIDTH - u.shape[1]))
        u = u.float()
        riichi = (x["players"][:, 1:4, nets.RIICHI].float() > 0.5).float()  # (B, 3)
        turn = u[:, self.AT_TURN : self.AT_DROP]  # (B, 1 + 3)
        nth = torch.arange(o, device=u.device)
        drop = (u[:, self.AT_DROP : self.AT_RIICHI] * (nth < riichi.sum(-1, keepdim=True)).float()).sum(-1)
        g = (1.0 - turn[:, 0] - drop).clamp(0.0, 1.0)
        melds = u[:, self.AT_MELD : self.WIDTH].reshape(-1, o, 4)  # (B, 3, 4)
        made = (torch.arange(4, device=u.device) < meld_counts(x)[..., None]).float()  # (B, 3, 4)
        pull = turn[:, 1:] + riichi * u[:, self.AT_RIICHI : self.AT_MELD] + (melds * made).sum(-1)
        return g, pull.clamp(0.0, 1.0)


@dataclass(frozen=True)
class Trial:
    """性能試験の1つ（learn.py の `record_evaluation`）：評価の対局と同じ配牌と山（同じ乱数の種）で、学ぶ席のお題の
    一部を固定して打ち、実際の結果（和了・放銃）を数える。決めないもの（None）は、評価の対局のお題のまま。`key` は
    記録のフォルダの名前（RUN/trials/key/）。"""

    key: str
    name: str
    push_rule: str | None = None  # 押しの度合いの決め方（`learn_push_rule` の形。"1,1,1" など）
    riichi_pull: float = PushOrders.RIICHI_PULL  # リーチしている相手への引く度合い


# 性能試験（2026-12-08。利用者と決めた）：押し引きが効いているかは、網が選んだ牌を手牌価値モデルや相手の読みの
# モデルの見込みで採点しても分からない（打牌選択の網が受け取る数字と、報酬関数が使う数字が同じで、実際に和了れたか、
# 放銃したかを見ていない）。お題を固定して実際に打ち、評価の対局と比べる。リーチしている相手への全ツッパ（押し1・
# 引き0）とベタオリ（押し0・引き1）で、放銃と和了がどれだけ変わるか
TRIALS = (
    Trial("zentsuppa", "全ツッパ", push_rule="1,1,1", riichi_pull=0.0),
    Trial("betaori", "ベタオリ", push_rule="1,0,0", riichi_pull=1.0),
)


def meld_counts(x: dict) -> Tensor:
    """相手ごとの副露の数（B, 3。暗槓は数えない）。"""
    melds, mask = x["melds"].float(), x["melds_mask"].float()  # (B, M, MELD_DIM)、(B, M)
    owner = melds[..., MELD_OWNER + 1 : MELD_OWNER + 4]  # (B, M, 3)：相手3人
    opened = mask * (1.0 - melds[..., MELD_ANKAN])  # (B, M)：暗槓でない本物の副露
    return (owner * opened[..., None]).sum(1)


def pulls(x: dict, odds: Tensor, riichi_pull: float = PushOrders.RIICHI_PULL) -> Tensor:
    """押し引きのお題の、相手ごとの引く度合い（B, 3）。今の決まり（`push_rule` が値の組のとき）。決め方は
    `PushOrders`。リーチしている相手には `riichi_pull`。"""
    riichi = x["players"][:, 1:4, nets.RIICHI].float() > 0.5  # (B, 3)
    count = meld_counts(x)  # (B, 3)
    threat = (THREAT_PER_MELD * count).clamp(max=1.0)
    real = x["cand_mask"].float().sum(-1, keepdim=True).clamp_min(1.0)  # (B, 1)
    reach = odds[..., : nets.AIMS].float().sum(1) / real  # (B, AIMS)：狙いごとの届く見込み
    good = reach.mean(-1, keepdim=True)  # (B, 1)：自分の手の良さ
    return torch.where(riichi, torch.full_like(threat, riichi_pull), threat * (1.0 - good))


# 押しと引きの度合いが1のときの、和了の得と放銃の損に掛ける重み（度合い0で1倍、度合いに比例して上がる）。設定の
# `learn_order_weight`。2026-12-06 に利用者と決めた：2倍では、指示で正解の牌が入れ替わる場面が、リーチしている
# 相手への引きで 6.7%（4倍 14.1%、8倍 22.1%、16倍 25.6%）しかなく、押し引きの指示がひっくり返った。8倍を超えると
# 増え方が鈍る
ORDER_WEIGHT = 8.0


def candidate_scores(
    parts: Tensor,
    orders: Tensor,
    mask: Tensor,
    weight: float = ORDER_WEIGHT,
) -> Tensor:
    """打牌選択モデルの報酬関数：候補ごとの点数 S(c)（B, C）。打牌選択モデルは、全部の候補の点数を受け取り、
    損失 −Σ 候補（選ぶ確率 × S(c)）が小さくなるように学ぶ。`parts` は候補ごとの点数の材料（agent.py の
    `score_parts`）、`orders` は押し引きの決定（押しの度合い g と、相手ごとの引く度合い f_o）。狙い k は、手牌価値
    モデルの狙い（速度、3900以上、7700以上、跳満以上）。

    - S(c) ＝ R(c) ＋ C_1(c) ＋ C_2(c) ＋ C_3(c)
    - 候補のリターン R(c) ＝（1 ＋（w − 1）× g）×［P_1(c) ×（W_1 − B(c)）＋ Σ_{k=2..4} min(P_k(c), P_1(c))
      ×（W_k − W_{k−1}）］。1つ目の項は和了することの価値。2つ目からの項は、狙い k−1 から狙い k へ上がることで
      最終成績が良くなる分。min を取るのは、狙い k を満たす和了は、和了の一部だから。
    - 和了することの価値 W_1 − B(c) が負の場面（3.4〜5%。多くはラスの場面で、安い和了で対局が終わるとラスが決まる、
      など）は、正しい打ち方（安い和了は避け、高い和了なら目指す）を表すので、そのまま使う（2026-12-06。利用者の
      決定）。上がり幅 W_k − W_{k−1} が負の場面（局の分析モデルの値で、高い狙いの和了のほうが最終成績が悪い。
      0.8〜2% の場面）も、負のまま使う（2026-12-10。利用者の決定）。
    - 相手 o へのコスト C_o(c) ＝（1 ＋（w − 1）× f_o）× H_o(c) × L_o(c)。f_o は相手 o への引く度合い。
    押しと引きの値は「1 ＋（w − 1）× 度合い」の倍率で掛ける（度合いが0でも、和了の価値と放銃の危険は残す。度合いが
    1で w 倍。w は `weight`）。押しは和了の得だけに、相手 o への引きはその相手への放銃の損だけに掛け、ほかの相手への
    損には掛けない。"""
    a = nets.AIMS
    chance, gap = parts[..., :a], parts[..., a : 2 * a]
    hit, lose = parts[..., 2 * a : 2 * a + nets.OPPONENTS], parts[..., 2 * a + nets.OPPONENTS :]
    orders = orders.float()
    g, pull = orders[:, :1], orders[:, nets.ORDER_PULL :]
    win = chance[..., :1]  # (B, C, 1)：P_1
    step = gap[..., 1:] - gap[..., :-1]  # (B, C, AIMS − 1)：W_k − W_{k−1}（B(c) は打ち消し合う）
    ret = win[..., 0] * gap[..., 0] + (torch.minimum(chance[..., 1:], win) * step).sum(-1)
    k = weight - 1.0
    ret = (1.0 + k * g) * ret  # (B, C)
    cost = ((1.0 + k * pull[:, None, :]) * hit * lose).sum(-1)  # (B, C)
    return (ret + cost) * mask.float()


def end_labels(seg: Segment) -> tuple[np.ndarray, np.ndarray, float]:
    """相手の読みのモデルの局の結末の見込み（`OpponentNet.ends`）の正解：相手ごとの、その局で和了したか（3）と、
    和了したときの区分（3。和了していなければ −1）と、その局が牌山が尽きた流局で終わったか。"""
    won = np.zeros(nets.OPPONENTS, np.float32)
    klass = np.full(nets.OPPONENTS, -1, np.int64)
    for ev in seg.events:
        if ev["type"] == "hora" and ev["actor"] != seg.seat:
            o = (ev["actor"] - seg.seat - 1) % 4
            won[o] = 1.0
            klass[o] = ag.hand_class(ev, seg.oya, seg.honba_paid)
    drawn = any(ev["type"] == "ryukyoku" and ev.get("reason") == "exhaustive_draw" for ev in seg.events)
    return won, klass, float(drawn)
