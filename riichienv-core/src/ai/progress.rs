//! 局の進みの計算：この局があとどれだけ続くか。
//!
//! 残りの牌山の数・一発の権利・海底を引く人は、観測にある。ここでは、それらに
//! 4人それぞれの残りのツモの数を足して、1つにまとめて返す。数え方は、この先
//! 誰も鳴かず、カンもしないと置く。

use crate::observation::Observation;

/// 局の進み。席の番号は、観測の席（絶対の席）のとおり。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundProgress {
    /// 残りの牌山の枚数（王牌を除く）。流局までの近さ。
    pub wall_remaining: u8,
    /// 4人それぞれの残りのツモの数。
    pub remaining_draws: [u8; 4],
    /// 一発の権利が残っている人。
    pub ippatsu: [bool; 4],
    /// このまま進むと、最後の牌を引く人。
    pub haitei_seat: u8,
}

/// 次にツモる人：手番の人が自分でツモった後は、その下家。他家が切った後は、
/// 切った人の下家。どちらも、手番の人の下家である。
fn next_drawer(current_player: u8) -> u8 {
    (current_player + 1) % 4
}

/// 残りの牌山を、次にツモる人から順に1枚ずつ配ったときの、人ごとの枚数。
pub fn remaining_draws(wall_remaining: u8, current_player: u8) -> [u8; 4] {
    let first = next_drawer(current_player);
    std::array::from_fn(|seat| {
        let turn = (seat as u8 + 4 - first) % 4;
        wall_remaining / 4 + u8::from(turn < wall_remaining % 4)
    })
}

/// 最後の牌を引く人。
pub fn haitei_seat(wall_remaining: u8, current_player: u8) -> u8 {
    (current_player + wall_remaining) % 4
}

pub fn round_progress(obs: &Observation) -> RoundProgress {
    RoundProgress {
        wall_remaining: obs.wall_remaining,
        remaining_draws: remaining_draws(obs.wall_remaining, obs.current_player),
        ippatsu: obs.ippatsu,
        haitei_seat: haitei_seat(obs.wall_remaining, obs.current_player),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_are_dealt_from_the_next_drawer() {
        // 自分（席0）がツモった後：次は席1。割り切れるとき。
        assert_eq!(remaining_draws(8, 0), [2, 2, 2, 2]);
        // 割り切れないとき：余りの3枚は、席1・2・3の順。
        assert_eq!(remaining_draws(7, 0), [1, 2, 2, 2]);
        // 他家（席2）が捨てた後：次は席3。余りの2枚は、席3・0。
        assert_eq!(remaining_draws(6, 2), [2, 1, 1, 2]);
        assert_eq!(remaining_draws(1, 3), [1, 0, 0, 0]);
        assert_eq!(remaining_draws(0, 1), [0, 0, 0, 0]);
        // 最後の牌を引く席は、残りが多い席のうち、順番が最後の席。
        for current in 0..4u8 {
            for wall in 1..=70u8 {
                let draws = remaining_draws(wall, current);
                assert_eq!(draws.iter().map(|&d| d as u32).sum::<u32>(), wall as u32);
                let last = haitei_seat(wall, current) as usize;
                assert!(draws[last] >= 1);
            }
        }
    }
}
