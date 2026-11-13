//! 局の予定：場風・親・対局の長さから、この局より後に続く局を数える。
//!
//! 対局の途中の観測がなくても、点数状況の値だけで作れる。親が流れ続けるものと置いて数え、
//! 延長（東風戦の南入、半荘戦の西入）は、規則に入るときだけ数える。

use crate::ai::tokens::future_dealers;
use crate::rule::GameRule;
use crate::state::game_mode::last_round_wind;

/// 局の予定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundSchedule {
    /// この局より後に、予定どおりなら続く局の数（延長は数えない）。
    pub remaining: u8,
    /// 4人それぞれの残りの親番の数（今の局を含む）。
    pub dealer_turns: [u8; 4],
    /// 延長に入っているか。
    pub in_extension: bool,
    /// 延長に入っているとき、延長で残っている局の数（今の局を除く）。
    pub extension_left: Option<u8>,
}

pub fn round_schedule(game_mode: u8, round_wind: u8, oya: u8, rule: &GameRule) -> RoundSchedule {
    let future = future_dealers(game_mode, round_wind, oya);
    let dealer_turns = std::array::from_fn(|seat| {
        let current = u8::from(seat as u8 == oya);
        current + future.iter().filter(|&&d| d as usize == seat).count() as u8
    });
    let in_extension = rule.nishi_iri && last_round_wind(game_mode).is_some_and(|w| round_wind > w);
    RoundSchedule {
        remaining: future.len() as u8,
        dealer_turns,
        in_extension,
        extension_left: in_extension.then(|| 3 - oya),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(game_mode: u8, round_wind: u8, oya: u8) -> RoundSchedule {
        round_schedule(game_mode, round_wind, oya, &GameRule::default_tenhou())
    }

    #[test]
    fn schedule_follows_the_game_length() {
        // 東風戦の東1局：残り3局、各席の親番は1回ずつ。
        let s = at(1, 0, 0);
        assert_eq!(
            (s.remaining, s.dealer_turns, s.in_extension),
            (3, [1; 4], false)
        );
        // 東風戦のオーラス：残り0局、残りの親番は今の親だけ。
        let s = at(1, 0, 3);
        assert_eq!((s.remaining, s.dealer_turns), (0, [0, 0, 0, 1]));
        // 半荘戦の東1局：残り7局、各席2回ずつ。オーラスは南4局。
        let s = at(2, 0, 0);
        assert_eq!((s.remaining, s.dealer_turns), (7, [2; 4]));
        let s = at(2, 1, 3);
        assert_eq!(
            (s.remaining, s.dealer_turns, s.extension_left),
            (0, [0, 0, 0, 1], None)
        );
        // 1局だけの対局：今の局だけ。
        let s = at(0, 0, 2);
        assert_eq!((s.remaining, s.dealer_turns), (0, [0, 0, 1, 0]));
    }

    #[test]
    fn extension_counts_the_rounds_left_after_this_one() {
        // 東風戦の南入（南1局の親は席0）：残りは3局。半荘戦の西入も同じ。
        for (mode, wind) in [(1, 1), (2, 2)] {
            let first = at(mode, wind, 0);
            assert_eq!(
                (first.remaining, first.in_extension, first.extension_left),
                (0, true, Some(3))
            );
            assert_eq!(first.dealer_turns, [1, 0, 0, 0]);
            assert_eq!(at(mode, wind, 3).extension_left, Some(0));
        }
        // 延長のない規則では、延長に入らない。
        let mut rule = GameRule::default_tenhou();
        rule.nishi_iri = false;
        assert!(!round_schedule(1, 1, 0, &rule).in_extension);
    }
}
