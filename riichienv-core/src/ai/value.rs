//! 役の判定と点数の計算。
//!
//! テンパイしている候補（切った後の13枚）について、待ちの牌ごとに、アガったときの点数を数える
//! （[`tenpai_values`]）。待ちごとに、ロンとツモ、リーチする場合としない場合の4通りを出す。
//! 役・飜・符・支払いは本体の点数の計算（[`HandEvaluator::calc_with_rule`]）で、点数の段は
//! 条件計算機の当てはめ（[`ConditionTable::fit`]）で求める。
//!
//! 点数に含めないもの：裏ドラ、一発・海底・河底・嶺上・槍槓などの偶然の役、本場、供託。
//! アガリ牌は、赤5でない写し（種類の番号 × 4 + 1）で数える。
//!
//! 役ありに変化する牌（[`draw_yaku`]）は、手の形の計算の「1枚引いて変わる範囲」
//! （[`crate::ai::shape::draw_report`]）の各牌について、引いて切った後に、リーチしないロンで
//! 役のある待ちができるかを見る。

use std::cell::OnceCell;

use crate::ai::candidates::CandidateBase;
use crate::ai::conditions::{ConditionTable, Situation};
use crate::ai::shape::{DrawReport, ShapeCache};
use crate::hand_evaluator::HandEvaluator;
use crate::rule::GameRule;
use crate::types::{Conditions, Meld, TILE_MAX, Wind};

/// 点数の4通り（[`WaitValue::ways`] の並び）：ロンでリーチしない・ロンでリーチする・
/// ツモでリーチしない・ツモでリーチする。各要素は（ツモか、リーチか）。
pub const WAYS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// 1通りのアガリの点数。役がないとき（`yaku` が偽）は、ほかの値はすべて0（`tier` は None）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Way {
    /// 役があるか（ドラだけでは役にならない）。
    pub yaku: bool,
    pub han: u32,
    pub fu: u32,
    /// 役満の倍数（役満でなければ0）。
    pub yakuman: u32,
    pub ron: u32,
    pub tsumo_ko: u32,
    pub tsumo_oya: u32,
    pub tsumo_total: u32,
    /// 条件計算機の一覧の、点数の段（その「誰が、誰から」の中で、点数の小さい方から何番目か）。
    pub tier: Option<u16>,
}

/// 待ちの牌の種類1つの点数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitValue {
    pub kind: u8,
    /// その牌の残り枚数。
    pub remaining: u8,
    /// フリテン（ロンできない。ツモはできる）。
    pub furiten: bool,
    /// [`WAYS`] の4通り。その手でできない通り（副露のある手や、リーチ済みの手の、リーチしない
    /// 通りなど）は None。
    pub ways: [Option<Way>; 4],
}

/// 点数の計算に必要な、局と自分の情報。
pub struct ValueContext<'a> {
    pub rule: &'a GameRule,
    pub me: u8,
    pub seat_wind: Wind,
    pub round_wind: Wind,
    pub dora_indicators: Vec<u8>,
    /// すでにリーチしているか。
    pub riichi: bool,
    pub double_riichi: bool,
    situation: Situation,
    table: OnceCell<ConditionTable>,
}

impl<'a> ValueContext<'a> {
    pub fn new(base: &CandidateBase<'a>, game_mode: u8) -> Self {
        let obs = base.obs;
        let me = base.me;
        ValueContext {
            rule: base.rule,
            me: me as u8,
            seat_wind: Wind::from((me as u8 + 4 - obs.oya) % 4),
            round_wind: Wind::from(obs.round_wind),
            dora_indicators: base.dora_indicators.clone(),
            riichi: obs.riichi_declared[me],
            double_riichi: obs.riichi_declared[me] && declared_double_riichi(obs),
            situation: Situation {
                scores: obs.scores,
                oya: obs.oya,
                round_wind: obs.round_wind,
                honba: obs.honba,
                sticks: obs.riichi_sticks,
                game_mode,
            },
            table: OnceCell::new(),
        }
    }

    fn conditions(&self, tsumo: bool, riichi: bool) -> Conditions {
        Conditions {
            tsumo,
            riichi,
            double_riichi: riichi && self.double_riichi,
            player_wind: self.seat_wind,
            round_wind: self.round_wind,
            ..Default::default()
        }
    }

    fn way(&self, ev: &HandEvaluator, wait: u8, (tsumo, riichi): (bool, bool)) -> Way {
        let dora = self.dora_indicators.clone();
        let r = ev.calc_with_rule(
            wait * 4 + 1,
            dora,
            vec![],
            Some(self.conditions(tsumo, riichi)),
            self.rule,
        );
        if !r.is_win {
            return Way::default();
        }
        let table = self
            .table
            .get_or_init(|| ConditionTable::new(self.situation, self.rule));
        // ロンの点数の段は誰から出ても同じなので、下家からとして当てはめる。
        let target = if tsumo { self.me } else { (self.me + 1) % 4 };
        let row = table.fit(self.rule, (self.me, target), r.han, r.fu as u8, r.yakuman);
        let ko_count = if self.seat_wind == Wind::East { 3 } else { 2 };
        Way {
            yaku: true,
            han: r.han,
            fu: r.fu,
            yakuman: if r.yakuman { r.han / 13 } else { 0 },
            ron: r.ron_agari,
            tsumo_ko: r.tsumo_agari_ko,
            tsumo_oya: r.tsumo_agari_oya,
            tsumo_total: r.tsumo_agari_oya + r.tsumo_agari_ko * ko_count,
            tier: row.map(|i| table.rows[i].tier),
        }
    }

    /// リーチしないロンで、`wait` に役があるか。
    fn plain_ron_yaku(&self, ev: &HandEvaluator, wait: u8) -> bool {
        let cond = self.conditions(false, false);
        let r = ev.calc_with_rule(wait * 4 + 1, vec![], vec![], Some(cond), self.rule);
        r.is_win
    }
}

/// ダブルリーチを宣言したか。自分の宣言牌が自分の最初の切り牌で、その時までに全員が席の順どおりに
/// 切っている（誰も鳴いていない）とき。暗槓は見分けられない。
fn declared_double_riichi(obs: &crate::observation::Observation) -> bool {
    let (me, oya) = (obs.player_id as usize, obs.oya as usize);
    let Some(counts) = obs.riichi_discard_counts[me] else {
        return false;
    };
    let order = |s: usize| (s + 4 - oya) % 4;
    counts[me] == 1 && (0..4).all(|s| counts[s] == usize::from(order(s) <= order(me)))
}

/// テンパイしている13枚の手の、待ちの牌ごとの点数。テンパイでなければ空。`remaining` は牌の種類
/// ごとの残り枚数、`furiten` は自分がフリテンになる牌の種類（切る牌を含める）、`riichi_possible`
/// はこの手でリーチできるか。待ちは、自分の手牌と副露で4枚使い切った牌を除く。
pub fn tenpai_values(
    hand: &[u8],
    melds: &[Meld],
    remaining: &[u8; TILE_MAX],
    furiten: &[bool; TILE_MAX],
    riichi_possible: bool,
    vc: &ValueContext,
) -> Vec<WaitValue> {
    let ev = HandEvaluator::new(hand.to_vec(), melds.to_vec());
    let own = crate::ai::hand_state::tile_counts(
        hand.iter()
            .copied()
            .chain(melds.iter().flat_map(|m| m.tiles.iter().copied())),
    );
    let riichi_choices: &[bool] = match (vc.riichi, riichi_possible) {
        (true, _) => &[true],
        (false, true) => &[false, true],
        (false, false) => &[false],
    };
    ev.get_waits_u8()
        .into_iter()
        .filter(|&w| own[w as usize] < 4)
        .map(|w| {
            let mut ways = [None; 4];
            for (slot, &mode) in ways.iter_mut().zip(&WAYS) {
                if riichi_choices.contains(&mode.1) {
                    *slot = Some(vc.way(&ev, w, mode));
                }
            }
            WaitValue {
                kind: w,
                remaining: remaining[w as usize],
                furiten: furiten[w as usize],
                ways,
            }
        })
        .collect()
}

/// 役ありに変化する牌。`best` は手の形の計算と同じ切り方（向聴数が最小で受け入れが最大）で、
/// `keep` はテンパイを保つ切り方のどれかで、引いて切った後に、リーチしないロンで役のある待ち
/// （残り枚数が1枚以上）ができる牌。テンパイにならない牌と、アガリになる牌は偽。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YakuDraws {
    /// 今の13枚が、役のあるテンパイか。
    pub now: bool,
    pub best: [bool; TILE_MAX],
    pub keep: [bool; TILE_MAX],
    /// `best`・`keep` のそれぞれで、役のあるテンパイになる牌（今が役のあるテンパイなら、数えない）の、
    /// 種類の数と残り枚数の合計。
    pub summary: [(u8, u16); 2],
}

/// 13枚（`counts`。副露は `melds`）が、リーチしないロンで役のある待ちを持つか。`drawn` は、
/// 引いた牌の種類（その1枚は残りから引く）。
fn has_yaku_wait(
    counts: &[u8; TILE_MAX],
    melds: &[Meld],
    remaining: &[u8; TILE_MAX],
    drawn: Option<usize>,
    vc: &ValueContext,
) -> bool {
    // 牌の番号は、赤5を避けて並べる（役の有無には関係しない）。
    let tiles: Vec<u8> = (0..TILE_MAX)
        .flat_map(|k| (0..counts[k]).map(move |j| (k * 4 + (j as usize + 1) % 4) as u8))
        .collect();
    let ev = HandEvaluator::new(tiles, melds.to_vec());
    ev.get_waits_u8().into_iter().any(|w| {
        remaining[w as usize] > u8::from(drawn == Some(w as usize)) && vc.plain_ron_yaku(&ev, w)
    })
}

/// 手の形の計算の `report`（13枚 `counts` の、1枚引いて変わる範囲）に、役の有無を足す。
pub fn draw_yaku(
    counts: &[u8; TILE_MAX],
    melds: &[Meld],
    remaining: &[u8; TILE_MAX],
    report: &DrawReport,
    cache: &mut ShapeCache,
    vc: &ValueContext,
) -> YakuDraws {
    let now = cache.eval(counts).shanten == 0 && has_yaku_wait(counts, melds, remaining, None, vc);
    let mut out = YakuDraws {
        now,
        best: [false; TILE_MAX],
        keep: [false; TILE_MAX],
        summary: [(0, 0); 2],
    };
    for e in report.entries.iter().filter(|e| e.tenpai) {
        let (t, chosen) = (e.tile as usize, e.discard.unwrap() as usize);
        let mut c14 = *counts;
        c14[t] += 1;
        let mut after_cut = |u: usize| {
            let mut c13 = c14;
            c13[u] -= 1;
            (cache.eval(&c13).shanten == 0)
                .then(|| has_yaku_wait(&c13, melds, remaining, Some(t), vc))
        };
        out.best[t] = after_cut(chosen) == Some(true);
        out.keep[t] =
            out.best[t] || (0..TILE_MAX).any(|u| c14[u] > 0 && after_cut(u) == Some(true));
        for (flags, sum) in [&out.best, &out.keep].into_iter().zip(&mut out.summary) {
            if flags[t] && !now {
                sum.0 += 1;
                sum.1 += u16::from(e.remaining);
            }
        }
    }
    out
}
