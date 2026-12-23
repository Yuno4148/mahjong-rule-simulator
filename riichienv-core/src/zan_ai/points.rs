//! テンパイしているときの打点（docs/sanma_zan_ai_design.md 3.6）。
//!
//! 待ちの牌ごとに、ツモとロンのそれぞれの翻数と点数（ザンルールの点数表）。翻数は、本体の役の判定から、裏ドラと、
//! アガる時点で決まる役（一発・海底撈月・河底撈魚・嶺上開花・搶槓・天和・地和・人和）を除いたもの。点数は、誰から
//! 何点入るかを分ける。本場の分を含め、供託は含めない。

use crate::observation_3p::Observation3P;
use crate::rule_3p::SanmaRule;
use crate::types::Meld;
use crate::zan_ai::view::{KINDS, seat_wind_kind};
use crate::zan_eval::{self, ZanContext, ZanWin};

/// どのリーチの状態で数えるか。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiichiCase {
    /// いまの状態のまま（リーチしていればそのリーチ）。
    AsIs,
    /// 通常のリーチをした場合。
    Riichi,
    /// オープンリーチをした場合。
    OpenRiichi,
}

/// 1つのアガリ（ツモかロン）の値。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WinPoints {
    /// アガれる（役がある）か。役がなければ、翻数と点数は0。
    pub win: bool,
    pub han: u32,
    pub yakuman: bool,
    /// 席ごと（席の番号順）に入る点数。ロンは、放銃者の席に入れる前の額として、自分以外の席に同じ額を入れる。
    pub from: [i32; 3],
}

/// 待ちの牌1つの値。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaitValue {
    pub kind: u8,
    /// アガったときに、この牌でアガる確率（この牌の n ÷ 待ちの牌すべての n の和）。
    pub prob: f32,
    pub tsumo: WinPoints,
    pub ron: WinPoints,
}

fn context(obs: &Observation3P, tsumo: bool, case: RiichiCase) -> ZanContext {
    let me = obs.player_id as usize;
    let already = obs.riichi_declared[me];
    let first_turn = obs.discards[me].is_empty() && obs.melds.iter().all(|m| m.is_empty());
    let (riichi, open, double) = match case {
        RiichiCase::AsIs => (
            already,
            already && !obs.open_hands[me].is_empty(),
            already && obs.double_riichi[me],
        ),
        RiichiCase::Riichi => (true, false, first_turn),
        RiichiCase::OpenRiichi => (true, true, first_turn),
    };
    ZanContext {
        tsumo,
        riichi: riichi && !double,
        double_riichi: double,
        open_riichi: open,
        seat_wind: seat_wind_kind(obs, me),
        round_wind: 27 + obs.round_wind,
        dora_indicators: obs.dora_indicators.iter().map(|&t| t as u8).collect(),
        flowers: obs.flowers[me].len() as u8,
        ..Default::default()
    }
}

/// 翻数と点数。
pub fn points_of(obs: &Observation3P, rule: &SanmaRule, r: &ZanWin, tsumo: bool) -> WinPoints {
    let me = obs.player_id as usize;
    if !r.is_win {
        return WinPoints::default();
    }
    let dealer = me == obs.oya as usize;
    let (ron, ko, oya_pay) = zan_eval::table_points(rule, r.han, dealer);
    let honba = obs.honba as i32;
    let mut from = [0i32; 3];
    for (q, f) in from.iter_mut().enumerate() {
        if q == me {
            continue;
        }
        *f = if tsumo {
            let base = if !dealer && q == obs.oya as usize {
                oya_pay
            } else {
                ko
            };
            base + honba * rule.honba_tsumo_each
        } else {
            ron + honba * rule.honba_ron
        };
    }
    WinPoints {
        win: true,
        han: r.han,
        yakuman: r.yakuman,
        from,
    }
}

/// テンパイしている手（13枚・10枚…。華牌なし）の、待ちの牌ごとの値。`n` は見えていない枚数。
pub fn wait_values(
    obs: &Observation3P,
    rule: &SanmaRule,
    hand: &[u8],
    melds: &[Meld],
    waits: &[u8],
    n: &[u8; KINDS],
    case: RiichiCase,
) -> Vec<WaitValue> {
    let total: u32 = waits.iter().map(|&w| n[w as usize] as u32).sum();
    waits
        .iter()
        .map(|&w| {
            let tile = w * 4;
            let eval = |tsumo: bool| {
                let ctx = context(obs, tsumo, case);
                let r = zan_eval::evaluate(hand, melds, tile, &ctx, rule);
                points_of(obs, rule, &r, tsumo)
            };
            WaitValue {
                kind: w,
                prob: if total == 0 {
                    0.0
                } else {
                    n[w as usize] as f32 / total as f32
                },
                tsumo: eval(true),
                ron: eval(false),
            }
        })
        .collect()
}

/// 1つのアガリの判定（アガる時点で決まる役を含めない場面の判定に、裏ドラを足すときに使う）。
pub fn evaluate_case(
    obs: &Observation3P,
    rule: &SanmaRule,
    hand: &[u8],
    melds: &[Meld],
    tile: u8,
    tsumo: bool,
    case: RiichiCase,
) -> ZanWin {
    zan_eval::evaluate(hand, melds, tile, &context(obs, tsumo, case), rule)
}
