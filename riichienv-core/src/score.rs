#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg_attr(feature = "python", pyclass(get_all, from_py_object))]
#[derive(Debug, Clone)]
pub struct Score {
    pub total: u32,
    pub pay_ron: u32,
    pub pay_tsumo_oya: u32,
    pub pay_tsumo_ko: u32,
}

/// Scoring settings taken from the game rule.
#[derive(Debug, Clone, Copy)]
pub struct ScoreOptions {
    /// Round 4 han 30 fu and 3 han 60 fu up to mangan.
    pub kiriage_mangan: bool,
    /// Points per honba: the ron total, split evenly between payers on tsumo.
    pub honba_points: u32,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self {
            kiriage_mangan: false,
            honba_points: 300,
        }
    }
}

/// Basic points (fu * 2^(han + 2), or the limit hand value) for a hand.
/// `han` of 13 or more means yakuman multiples (13, 26, 39, ...).
pub fn base_points(han: u8, fu: u8, kiriage_mangan: bool) -> u32 {
    if han >= 5 {
        return match han {
            5 => 2000,                     // Mangan
            6 | 7 => 3000,                 // Haneman
            8..=10 => 4000,                // Baiman
            11 | 12 => 6000,               // Sanbaiman
            _ => 8000 * (han as u32 / 13), // Yakuman (13, 26, 39, ...)
        };
    }
    let fu = round_up_fu(fu);
    if kiriage_mangan && ((han == 4 && fu == 30) || (han == 3 && fu == 60)) {
        return 2000;
    }
    let bp = (fu as u32) * (2u32.pow(2 + han as u32));
    bp.min(2000)
}

pub fn calculate_score(
    han: u8,
    fu: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba: u32,
    num_players: u8,
) -> Score {
    let np = num_players as u32;
    let mut s = make_score_result(base_points(han, fu, false), is_oya, is_tsumo, np);

    // Add Honba
    if is_tsumo {
        s.pay_tsumo_oya += honba * 100;
        s.pay_tsumo_ko += honba * 100;
        s.total += honba * 100 * (np - 1);
    } else {
        let honba_ron = honba * 100 * (np - 1);
        s.pay_ron += honba_ron;
        s.total += honba_ron;
    }
    s
}

/// Same as [`calculate_score`], with kiriage mangan and the honba value from the rule.
pub fn calculate_score_with_options(
    han: u8,
    fu: u8,
    is_oya: bool,
    is_tsumo: bool,
    honba: u32,
    num_players: u8,
    options: ScoreOptions,
) -> Score {
    let np = num_players as u32;
    let mut s = make_score_result(
        base_points(han, fu, options.kiriage_mangan),
        is_oya,
        is_tsumo,
        np,
    );

    let honba_total = honba * options.honba_points;
    if is_tsumo {
        let per_payer = honba_total / (np - 1);
        s.pay_tsumo_oya += per_payer;
        s.pay_tsumo_ko += per_payer;
        s.total += per_payer * (np - 1);
    } else {
        s.pay_ron += honba_total;
        s.total += honba_total;
    }
    s
}

fn make_score_result(base_points: u32, is_oya: bool, is_tsumo: bool, np: u32) -> Score {
    let total_ron = if is_oya {
        ceil_100(base_points * 6)
    } else {
        ceil_100(base_points * 4)
    };

    let (pay_oya, pay_ko) = if is_oya {
        (0, ceil_100(base_points * 2))
    } else {
        (ceil_100(base_points * 2), ceil_100(base_points))
    };

    let total_tsumo = if is_oya {
        pay_ko * (np - 1)
    } else {
        pay_oya + pay_ko * (np - 2)
    };

    if is_tsumo {
        Score {
            total: total_tsumo,
            pay_ron: 0,
            pay_tsumo_oya: pay_oya,
            pay_tsumo_ko: pay_ko,
        }
    } else {
        Score {
            total: total_ron,
            pay_ron: total_ron,
            pay_tsumo_oya: 0,
            pay_tsumo_ko: 0,
        }
    }
}

fn round_up_fu(fu: u8) -> u8 {
    if fu == 25 {
        return 25; // Chiitoitsu fixed
    }
    fu.div_ceil(10) * 10
}

fn ceil_100(val: u32) -> u32 {
    val.div_ceil(100) * 100
}
