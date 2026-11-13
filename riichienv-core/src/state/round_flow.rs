//! What follows the end of a round: the next round, or the end of the game.
//!
//! Pure functions of the scores and the round position, shared by the game
//! state and by the AI's condition calculator.

use super::game_mode::last_round_wind;
use crate::rule::GameRule;

const NP: u8 = 4;

/// Where a round sits in the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundPosition {
    pub round_wind: u8,
    pub oya: u8,
    pub honba: u8,
    /// Riichi sticks on the table when the round ends.
    pub sticks: u32,
}

/// How a round ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundEnd {
    pub is_renchan: bool,
    pub is_draw: bool,
    pub is_abortive_draw: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NextStep {
    NextRound(RoundPosition),
    /// Final scores (after the leftover riichi sticks went to the top) and the
    /// sticks still unclaimed.
    GameEnd {
        scores: [i32; 4],
        sticks: u32,
    },
}

/// Draw reasons that end a round without any payment.
pub fn is_abortive_reason(reason: &str) -> bool {
    matches!(
        reason,
        "kyushu_kyuhai" | "sufuurenta" | "suukansansen" | "suucha_riichi" | "sanchaho"
    )
}

/// Whether the dealer stays after a draw: tenpai after an exhaustive draw,
/// the rule's setting after an abortive draw, always for other reasons.
pub fn draw_is_renchan(rule: &GameRule, reason: &str, oya_tenpai: bool) -> bool {
    if reason == "exhaustive_draw" {
        oya_tenpai
    } else if is_abortive_reason(reason) {
        rule.renchan_on_abortive_draw
    } else {
        true
    }
}

/// Final scores: a completed match awards the leftover riichi sticks to the
/// top-ranked seat when the rule says so. Single-round games leave them.
pub fn final_scores(
    scores: &[i32; 4],
    sticks: u32,
    game_mode: u8,
    rule: &GameRule,
) -> ([i32; 4], u32) {
    let mut scores = *scores;
    if matches!(game_mode, 0 | 3) || sticks == 0 || !rule.leftover_deposit_to_top {
        return (scores, sticks);
    }
    let top = (0..4)
        .max_by_key(|&seat| (scores[seat], std::cmp::Reverse(seat)))
        .expect("a game has players");
    scores[top] += sticks as i32 * 1000;
    (scores, 0)
}

/// The step after a round, in the order: bankruptcy, agari-yame, honba and
/// dealer, the end of the scheduled rounds (with the sudden-death extension).
pub fn next_step(
    scores: &[i32; 4],
    pos: RoundPosition,
    game_mode: u8,
    rule: &GameRule,
    end: RoundEnd,
) -> NextStep {
    let game_end = || {
        let (scores, sticks) = final_scores(scores, pos.sticks, game_mode, rule);
        NextStep::GameEnd { scores, sticks }
    };
    if rule.tobi && scores.iter().any(|&s| s < 0) {
        return game_end();
    }

    let oya = pos.oya as usize;
    let dealer_score = scores[oya];
    let dealer_is_top = (0..4).all(|seat| {
        seat == oya || dealer_score > scores[seat] || (dealer_score == scores[seat] && oya <= seat)
    });
    // Round wind of the last scheduled round (East for tonpuusen, South for hanchan).
    let last_wind = last_round_wind(game_mode);
    let is_all_last_or_later =
        last_wind.is_some_and(|w| pos.round_wind > w || (pos.round_wind == w && pos.oya == NP - 1));
    // Abortive draws repeat without applying agari-yame or tenpai-yame.
    if rule.agari_yame
        && !end.is_abortive_draw
        && end.is_renchan
        && is_all_last_or_later
        && dealer_is_top
        && dealer_score >= rule.return_score
    {
        return game_end();
    }

    let mut next = pos;
    if end.is_renchan {
        next.honba = next.honba.saturating_add(1);
    } else {
        next.honba = if end.is_draw {
            next.honba.saturating_add(1)
        } else {
            0
        };
        next.oya = (next.oya + 1) % NP;
        if next.oya == 0 {
            next.round_wind += 1;
        }
    }

    match last_wind {
        Some(last_wind) => {
            // After the last scheduled round the game ends, unless the
            // sudden-death extension continues it while nobody has reached
            // the return score (for at most one extra round wind).
            let max_score = scores.iter().copied().max().unwrap_or(0);
            if !end.is_renchan
                && next.round_wind > last_wind
                && (!rule.nishi_iri
                    || max_score >= rule.return_score
                    || next.round_wind > last_wind + 1)
            {
                return game_end();
            }
        }
        None => {
            if matches!(game_mode, 0 | 3) || next.round_wind >= 1 {
                return game_end();
            }
        }
    }
    NextStep::NextRound(next)
}
