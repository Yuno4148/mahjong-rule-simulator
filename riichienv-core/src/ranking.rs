//! Final places and points (score difference plus rank points) of a game.

use crate::rule::GameRule;

/// Seats ordered from first to last place: higher score first, then the
/// earlier seat (closer to the first dealer).
pub fn seat_order(scores: &[i32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then(a.cmp(&b)));
    order
}

/// 1-based places. When `split_ties` is set, tied seats share the best of the
/// places they occupy; otherwise the earlier seat ranks higher.
pub fn places(scores: &[i32], split_ties: bool) -> Vec<usize> {
    let mut result = vec![0; scores.len()];
    for (pos, &seat) in seat_order(scores).iter().enumerate() {
        result[seat] = if split_ties {
            1 + scores.iter().filter(|&&s| s > scores[seat]).count()
        } else {
            pos + 1
        };
    }
    result
}

/// Rank points of each seat. Tied seats either split the rank points of the
/// places they occupy or take them in seat order.
pub fn rank_points(scores: &[i32], uma: &[i32], split_ties: bool) -> Vec<f64> {
    let order = seat_order(scores);
    let mut result = vec![0.0; scores.len()];
    let mut pos = 0;
    while pos < order.len() {
        let mut end = pos + 1;
        if split_ties {
            while end < order.len() && scores[order[end]] == scores[order[pos]] {
                end += 1;
            }
        }
        let shared = uma[pos..end].iter().map(|&u| u as f64).sum::<f64>() / (end - pos) as f64;
        for &seat in &order[pos..end] {
            result[seat] = shared;
        }
        pos = end;
    }
    result
}

/// Rank point table for the final scores: fixed, or chosen by the number of
/// players at or above the starting score (floating).
pub fn uma_table(scores: &[i32], rule: &GameRule) -> [i32; 4] {
    match rule.floating_uma {
        Some(table) => {
            let floating = scores.iter().filter(|&&s| s >= rule.starting_score).count();
            table[floating.min(4)]
        }
        None => rule.uma,
    }
}

/// 4-player places under the rule's tie handling.
pub fn ranks(scores: &[i32], rule: &GameRule) -> Vec<usize> {
    places(scores, rule.uma_tie_split)
}

/// 4-player points: (score - return score) / 1,000 + rank points.
pub fn points(scores: &[i32], rule: &GameRule) -> Vec<f64> {
    let uma = uma_table(scores, rule);
    rank_points(scores, &uma, rule.uma_tie_split)
        .into_iter()
        .zip(scores)
        .map(|(rp, &s)| (s - rule.return_score) as f64 / 1000.0 + rp)
        .collect()
}

/// 3-player points until 3-player rule settings exist: RiichiEnv's "basic"
/// (35,000 return, +40 / 0 / -40, ties in seat order).
pub fn points_3p(scores: &[i32]) -> Vec<f64> {
    rank_points(scores, &[40, 0, -40], false)
        .into_iter()
        .zip(scores)
        .map(|(rp, &s)| (s - 35000) as f64 / 1000.0 + rp)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seat_order_breaks_ties() {
        assert_eq!(
            places(&[30000, 20000, 40000, 10000], false),
            vec![2, 3, 1, 4]
        );
        assert_eq!(
            places(&[30000, 30000, 20000, 20000], false),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            places(&[30000, 30000, 20000, 20000], true),
            vec![1, 1, 3, 3]
        );
    }

    #[test]
    fn fixed_uma_points() {
        let rule = GameRule::default_saikouisen();
        let pts = points(&[45000, 32000, 25000, 18000], &rule);
        assert_eq!(pts, vec![45.0, 12.0, -15.0, -42.0]);
    }

    #[test]
    fn tied_players_split_rank_points() {
        let rule = GameRule::default_wrc();
        // 2nd and 3rd tie: (+5 - 5) / 2 = 0 each.
        let pts = points(&[40000, 30000, 30000, 20000], &rule);
        assert_eq!(pts, vec![25.0, 0.0, 0.0, -25.0]);
        let tenhou = GameRule::default_tenhou();
        assert_eq!(
            ranks(&[30000, 30000, 30000, 30000], &tenhou),
            vec![1, 2, 3, 4]
        );
    }

    #[test]
    fn floating_uma_depends_on_players_above_start() {
        let rule = GameRule::default_renmei();
        // One player floats: +12 / -1 / -3 / -8.
        let pts = points(&[45000, 29000, 26000, 20000], &rule);
        assert_eq!(pts, vec![27.0, -2.0, -7.0, -18.0]);
        // Two float: +8 / +4 / -4 / -8. Exactly 30,000 counts as floating.
        let pts = points(&[40000, 30000, 26000, 24000], &rule);
        assert_eq!(pts, vec![18.0, 4.0, -8.0, -14.0]);
        // Three float: +8 / +3 / +1 / -12.
        let pts = points(&[35000, 33000, 31000, 21000], &rule);
        assert_eq!(pts, vec![13.0, 6.0, 2.0, -21.0]);
        // Nobody floats (deposits left on the table): no rank points.
        let pts = points(&[29000, 29000, 29000, 29000], &rule);
        assert_eq!(pts, vec![-1.0; 4]);
    }

    #[test]
    fn kyoukai_oka_is_part_of_uma() {
        let rule = GameRule::default_kyoukai();
        let pts = points(&[40000, 30000, 20000, 10000], &rule);
        assert_eq!(pts, vec![60.0, 10.0, -20.0, -50.0]);
        assert_eq!(pts.iter().sum::<f64>(), 0.0);
    }

    #[test]
    fn three_player_basic_points() {
        assert_eq!(points_3p(&[45000, 35000, 25000]), vec![50.0, 0.0, -50.0]);
    }
}
