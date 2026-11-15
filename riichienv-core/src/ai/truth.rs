//! 正解を数える入口：読みのモデルの正解のうち、相手の本当の手に関わるものを、対局の状態から数える。
//!
//! **見えない情報（全員の手牌・山・裏ドラ）を読む。読みのモデルの正解を作るときだけ呼ぶもので、
//! 打つときの入力には使わない。**
//!
//! - 席ごと：向聴数、手牌の枚数、ロンできる牌と点数の段、ツモの点数の段、安全な牌の数。
//! - 席に依らない：王牌を除いた山に残っている牌の枚数。
//! - ロンの判定は、本体の判定（`_get_claim_actions_for_player`）を呼ぶ。危険は `danger_combos`、
//!   点数の段は条件計算機の `fit` を呼ぶ。
//! - 点数の段は、条件計算機のその「誰が、誰から」の組の中での、点数の小さい方からの番号。
//!   本場と供託は段に影響しない。裏ドラは、リーチしている席だけ含める。
//! - ロンとツモの正解は、手牌が3n+1枚の席だけ数える（3n+2枚の席は、向聴数と手牌の枚数だけ）。

use crate::action::ActionType;
use crate::ai::conditions::{ConditionTable, Situation};
use crate::ai::danger::danger_combos;
use crate::ai::hand_state::seen_counts;
use crate::hand_evaluator::HandEvaluator;
use crate::shanten::{calc_chitoi, calc_kokushi, calc_normal};
use crate::state::GameState;
use crate::state::legal_actions::GameStateLegalActions;
use crate::types::{Conditions, Meld, TILE_MAX, WinResult, Wind, is_red_five};

/// 席ごとの正解。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeatTruth {
    /// 向聴数（一般手・七対子・国士無双の最小。副露のある手は一般手。アガリの形は -1）。
    pub shanten: i8,
    /// 手牌の、種類ごとの枚数（副露した牌は含めない）。
    pub hand_counts: [u8; TILE_MAX],
    /// 牌の種類ごとに、いま他の席がその牌を切ったら、この席がロンできるか。
    pub ron: [bool; TILE_MAX],
    /// ロンの点数の段（一発を含める）。ロンできない牌は None。
    pub ron_tier: [Option<u16>; TILE_MAX],
    /// ロンの点数の段（一発を含めない）。
    pub ron_tier_no_ippatsu: [Option<u16>; TILE_MAX],
    /// 待ちの牌ごとの、ツモの点数の段（一発・海底・嶺上は含めない）。ツモでアガれない牌は None。
    pub tsumo_tier: [Option<u16>; TILE_MAX],
    /// 手牌のうち、ほかの3人全員に対して安全な牌の枚数と、そうでない牌の枚数。
    pub safe_tiles: u8,
    pub unsafe_tiles: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Truth {
    pub seats: [SeatTruth; 4],
    /// 王牌を除いた山に残っている牌の、種類ごとの枚数。
    pub wall_counts: [u8; TILE_MAX],
}

/// 種類 `kind` の、赤でない牌の番号（手牌にある牌は避ける）。
fn plain_tile(kind: usize, hand: &[u8], aka: bool) -> u8 {
    (0..4u8)
        .map(|i| kind as u8 * 4 + i)
        .find(|&t| !is_red_five(t, aka) && !hand.contains(&t))
        .unwrap_or(kind as u8 * 4)
}

/// 点数の段。アガリでなければ None。
fn tier_of(
    table: &ConditionTable,
    state: &GameState,
    pair: (u8, u8),
    res: &WinResult,
) -> Option<u16> {
    if !res.is_win {
        return None;
    }
    let i = table.fit(&state.rule, pair, res.han, res.fu as u8, res.yakuman)?;
    Some(table.rows[i].tier)
}

fn seat_truth(
    state: &GameState,
    table: Option<&ConditionTable>,
    probe: &mut GameState,
    ura: &[u8],
    seat: u8,
) -> SeatTruth {
    let p = &state.players[seat as usize];
    let rule = &state.rule;
    let none = std::iter::empty::<u8>;
    let hand_counts = seen_counts(
        p.hand.iter().copied(),
        none(),
        std::iter::empty::<&Meld>(),
        none(),
    );

    let mut shanten = calc_normal(&hand_counts, (p.hand.len() / 3) as u8);
    if p.melds.is_empty() {
        shanten = shanten
            .min(calc_chitoi(&hand_counts))
            .min(calc_kokushi(&hand_counts));
    }

    let obs = probe.get_observation(seat);
    let danger = danger_combos(&obs, rule);
    let safe = |kind: usize| danger[kind].iter().all(|c| c.to_array() == [0; 5]);
    let safe_tiles = p.hand.iter().filter(|&&t| safe((t / 4) as usize)).count() as u8;

    let mut truth = SeatTruth {
        shanten,
        hand_counts,
        ron: [false; TILE_MAX],
        ron_tier: [None; TILE_MAX],
        ron_tier_no_ippatsu: [None; TILE_MAX],
        tsumo_tier: [None; TILE_MAX],
        safe_tiles,
        unsafe_tiles: p.hand.len() as u8 - safe_tiles,
    };
    // 表がないとき（ロンとツモの正解を数えないとき）と、手牌が3n+1枚でないときは、ここまで。
    let Some(table) = table.filter(|_| p.hand.len() % 3 == 1) else {
        return truth;
    };

    let eval = HandEvaluator::new(p.hand.clone(), p.melds.clone());
    let wind = Wind::from((seat + 4 - state.oya) % 4);
    let base = Conditions {
        riichi: p.riichi_declared,
        double_riichi: p.double_riichi_declared,
        player_wind: wind,
        round_wind: Wind::from(state.round_wind),
        riichi_sticks: state.riichi_sticks,
        honba: state.honba as u32,
        ..Default::default()
    };
    let ura = if p.riichi_declared {
        ura.to_vec()
    } else {
        Vec::new()
    };
    let calc = |tile: u8, cond: Conditions| {
        eval.calc_with_rule(
            tile,
            state.wall.dora_indicators.clone(),
            ura.clone(),
            Some(cond),
            rule,
        )
    };
    let discarder = (seat + 1) % 4;
    for kind in 0..TILE_MAX {
        let tile = plain_tile(kind, &p.hand, rule.aka_dora);
        let (claims, _) = state._get_claim_actions_for_player(seat, discarder, tile);
        if !claims.iter().any(|a| a.action_type == ActionType::Ron) {
            continue;
        }
        truth.ron[kind] = true;
        let ron_cond = |ippatsu| Conditions {
            ippatsu,
            houtei: state.wall.drawable_count == 0 && !state.is_rinshan_flag,
            renhou: state.renhou_context(seat),
            ..base.clone()
        };
        let pair = (seat, discarder);
        truth.ron_tier_no_ippatsu[kind] = tier_of(table, state, pair, &calc(tile, ron_cond(false)));
        truth.ron_tier[kind] = if p.ippatsu_cycle {
            tier_of(table, state, pair, &calc(tile, ron_cond(true)))
        } else {
            truth.ron_tier_no_ippatsu[kind]
        };
    }
    for wait in eval.get_waits_u8() {
        let kind = wait as usize;
        let tile = plain_tile(kind, &p.hand, rule.aka_dora);
        let cond = Conditions {
            tsumo: true,
            ..base.clone()
        };
        truth.tsumo_tier[kind] = tier_of(table, state, (seat, seat), &calc(tile, cond));
    }
    truth
}

/// 対局の状態の、4つの席の正解と、山に残っている牌。
///
/// 見えない情報を読むので、読みのモデルの正解を作るときだけ呼ぶ（打つときの入力には使わない）。
/// 状態は変えない（観測を作る副作用は、複製の方に起こす）。
pub fn truth(state: &GameState) -> Truth {
    truth_with(state, true)
}

/// `truth` の、ロンとツモの正解を数えるかを選べるもの。`full` が偽なら、ロンとツモの正解（`ron`・
/// `ron_tier`・`ron_tier_no_ippatsu`・`tsumo_tier`）は数えず、ロンできない・段なしのまま返す（向聴数、
/// 手牌の枚数、安全な牌の数、山の牌は、`full` によらず同じ）。
pub fn truth_with(state: &GameState, full: bool) -> Truth {
    let sit = Situation {
        scores: std::array::from_fn(|i| state.players[i].score),
        oya: state.oya,
        round_wind: state.round_wind,
        honba: state.honba,
        sticks: state.riichi_sticks,
        game_mode: state.game_mode,
    };
    let table = full.then(|| ConditionTable::new(sit, &state.rule));
    // 裏ドラ表示牌は、牌の番号のまま取る（文字列を経ると、字牌が読めずに落ちる）。
    let ura: Vec<u8> = state._get_ura_indicators();
    let mut probe = state.clone();
    let seats =
        std::array::from_fn(|s| seat_truth(state, table.as_ref(), &mut probe, &ura, s as u8));

    let live = &state.wall.tiles[state.wall.tiles.len() - state.wall.drawable_count as usize..];
    let mut wall_counts = [0u8; TILE_MAX];
    for &t in live {
        wall_counts[(t / 4) as usize] += 1;
    }
    Truth { seats, wall_counts }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_hand_internal;
    use crate::parser::parse_tile;
    use crate::rule::GameRule;

    fn kind(text: &str) -> usize {
        (parse_tile(text).unwrap() / 4) as usize
    }

    /// 東1局で、席1に手牌を与える（親は席0）。誰も鳴いていない。
    fn state_with(hand: &str) -> GameState {
        let mut state = GameState::new(2, true, Some(1), 0, GameRule::default_tenhou());
        state.reset();
        state._initialize_round(0, 0, 0, 0, None, None);
        state.is_first_turn = false;
        state.players[1].hand = parse_hand_internal(hand).unwrap().0;
        state
    }

    /// 1pと4pの両面待ち。4pは断么九、1pは刻子があって平和にならず、役がない。
    const TANYAO: &str = "222m44s567p23p678s";

    #[test]
    fn a_tenpai_hand_without_yaku_on_one_wait() {
        let t = truth(&state_with(TANYAO)).seats[1].clone();
        assert_eq!(t.shanten, 0);
        // 4pの断么九でロンできる。1pは役がなく、ロンできない（ツモなら門前ツモで役がある）。
        assert!(t.ron[kind("4p")] && !t.ron[kind("1p")]);
        assert_eq!(t.ron.iter().filter(|&&r| r).count(), 1);
        assert!(t.tsumo_tier[kind("4p")].is_some() && t.tsumo_tier[kind("1p")].is_some());
        assert_eq!(t.tsumo_tier.iter().flatten().count(), 2);
        assert_eq!(t.hand_counts.iter().sum::<u8>(), 13);
        assert_eq!(t.safe_tiles + t.unsafe_tiles, 13);
        // 一発も裏ドラもなければ、段は同じ。
        assert_eq!(t.ron_tier, t.ron_tier_no_ippatsu);
    }

    #[test]
    fn a_furiten_hand_cannot_ron_but_can_tsumo() {
        let mut state = state_with(TANYAO);
        state.players[1].discards.push(parse_tile("1p").unwrap());
        let t = truth(&state).seats[1].clone();
        assert!(t.ron.iter().all(|&r| !r));
        assert!(t.tsumo_tier[kind("4p")].is_some());
    }

    #[test]
    fn riichi_adds_the_ura_dora_and_ippatsu_to_the_tiers() {
        let mut state = state_with(TANYAO);
        let ura_at = 5; // 表ドラが1枚のときの、裏ドラ表示牌の位置
        // 裏ドラ表示牌が1m：2mがドラになり、手牌の2mの3枚が裏ドラになる。
        let plain = |state: &mut GameState, ura: &str| {
            state.wall.tiles[ura_at] = parse_tile(ura).unwrap();
            truth(state).seats[1].clone()
        };
        state.players[1].riichi_declared = true;
        let miss = plain(&mut state, "9s");
        let hit = plain(&mut state, "1m");
        // リーチだけなら1pでもロンできる。
        assert!(miss.ron[kind("1p")] && miss.ron[kind("4p")]);
        assert!(hit.ron_tier[kind("4p")] > miss.ron_tier[kind("4p")]);
        assert!(hit.tsumo_tier[kind("4p")] > miss.tsumo_tier[kind("4p")]);
        // 一発の権利があれば、含めた段が上がる。
        state.players[1].ippatsu_cycle = true;
        let ippatsu = plain(&mut state, "9s");
        assert!(ippatsu.ron_tier[kind("4p")] > ippatsu.ron_tier_no_ippatsu[kind("4p")]);
        assert_eq!(ippatsu.ron_tier_no_ippatsu, miss.ron_tier);
        // 一発は、ツモの段に入らない。
        assert_eq!(ippatsu.tsumo_tier, miss.tsumo_tier);
    }

    #[test]
    fn the_light_truth_matches_the_full_one_except_ron_and_tsumo() {
        let mut state = state_with(TANYAO);
        state.players[1].riichi_declared = true;
        let (full, light) = (truth(&state), truth_with(&state, false));
        assert!(full.seats[1].ron.iter().any(|&r| r));
        assert_eq!(full.wall_counts, light.wall_counts);
        for (f, l) in full.seats.iter().zip(&light.seats) {
            assert_eq!((f.shanten, f.hand_counts), (l.shanten, l.hand_counts));
            assert_eq!(
                (f.safe_tiles, f.unsafe_tiles),
                (l.safe_tiles, l.unsafe_tiles)
            );
            assert!(l.ron.iter().all(|&r| !r));
            assert!(
                l.ron_tier
                    .iter()
                    .chain(&l.ron_tier_no_ippatsu)
                    .chain(&l.tsumo_tier)
                    .all(Option::is_none)
            );
        }
    }

    #[test]
    fn shanten_is_the_minimum_of_the_three_shapes_and_the_wall_is_counted() {
        let state = state_with("19m19p19s1234567z");
        let t = truth(&state);
        assert_eq!(t.seats[1].shanten, 0); // 国士無双の13面待ち
        let chiitoi = state_with("1122m3344p5566s7z");
        assert_eq!(truth(&chiitoi).seats[1].shanten, 0);
        assert_eq!(
            t.wall_counts.iter().map(|&c| c as u32).sum::<u32>(),
            state.wall.drawable_count as u32
        );
    }
}
