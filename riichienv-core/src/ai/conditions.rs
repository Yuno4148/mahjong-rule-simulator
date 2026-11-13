//! 条件計算機：この局で起こりうる結果ごとに、点数の動き・着順・点差・次の局を、
//! 規則で正確に出す。
//!
//! - 結果の一覧は、アガリ16通り（誰が×誰から。自分から＝ツモ）×実際に出る点数
//!   すべてと、流局のテンパイの組み合わせ16通り。値だけを受け取るので、リーチ棒を
//!   出した後の点数や、局の途中で変わった供託も渡せる。
//! - 2人以上の同時のロン、途中流局、流し満貫、包、チョンボは一覧に入れない。
//! - 局の後は、本体と同じ関数を呼ぶ：支払い（score.rs）、着順（ranking.rs）、
//!   次の局と対局の終わり（state/round_flow.rs）。

use crate::ranking::{points, ranks, seat_order};
use crate::rule::GameRule;
use crate::score::{Score, ScoreOptions, base_points, calculate_score_with_options};
use crate::state::round_flow::{NextStep, RoundEnd, RoundPosition, draw_is_renchan, next_step};

/// 局の前の状況。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Situation {
    pub scores: [i32; 4],
    pub oya: u8,
    pub round_wind: u8,
    pub honba: u8,
    pub sticks: u32,
    /// 対局の長さ（0・3：1局だけ、1・4：東風戦、2・5：半荘戦）。
    pub game_mode: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Ron,
    Tsumo,
    Draw,
}

/// 対局が終わる行の、終了時の値。
#[derive(Debug, Clone, PartialEq)]
pub struct GameEnd {
    /// 終了時の点数（終了時の供託をトップに渡した後）。
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    /// 持ち点（`starting_score`）以上の人数。
    pub over_start: u8,
    /// 本体の `points()` の値。
    pub points: [f64; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub kind: Kind,
    pub winner: Option<u8>,
    pub loser: Option<u8>,
    /// 点数の段（その「誰が、誰から」の中で、点数の小さい方から何番目か）。流局では0。
    pub tier: u16,
    /// 点数の段の飜と符。役満は13の倍数、満貫以上の符は0。流局では0。
    pub han: u8,
    pub fu: u8,
    /// 流局のテンパイの人。アガリでは全員 false。
    pub tenpai: [bool; 4],
    /// 局の点数の動き（供託・本場を含む。対局の終わりの供託の分は含まない）。
    pub deltas: [i32; 4],
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    pub renchan: bool,
    pub next: NextStep,
    pub end: Option<GameEnd>,
}

/// 「誰が、誰から」の組の番号。アガリは `winner * 4 + target`（`target == winner` はツモ）、
/// 流局は [`DRAW_GROUP`]。
pub const DRAW_GROUP: usize = 16;

/// ある席から見た値。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeatView {
    /// 行ごとの、その席の着順（1〜4）。
    pub ranks: Vec<u8>,
    /// 行ごとの、その席の点数から各着順（1〜4着）の人の点数を引いた値。
    pub gaps: Vec<[i32; 4]>,
    /// 組ごとの、着順が上がる最小の点数の行。
    pub up: [Option<usize>; 17],
    /// 組ごとの、着順が下がる最小の点数の行。
    pub down: [Option<usize>; 17],
}

#[derive(Debug, Clone)]
pub struct ConditionTable {
    pub situation: Situation,
    pub rows: Vec<Row>,
    /// 組ごとの（最初の行, 行の数）。組の中は点数の小さい順（流局はテンパイの組み合わせの番号順）。
    pub groups: [(usize, usize); 17],
    /// 局の前の点数で決めた、いまの着順。
    pub current_ranks: [u8; 4],
}

fn pay(rule: &GameRule, han: u8, fu: u8, is_oya: bool, is_tsumo: bool, honba: u8) -> Score {
    let options = ScoreOptions {
        kiriage_mangan: rule.kiriage_mangan,
        honba_points: rule.honba_points.max(0) as u32,
    };
    calculate_score_with_options(han, fu, is_oya, is_tsumo, honba as u32, 4, options)
}

fn pay_key(s: &Score) -> (u32, u32, u32, u32) {
    (s.total, s.pay_ron, s.pay_tsumo_oya, s.pay_tsumo_ko)
}

/// 実際に出る飜と符。満貫未満は飜と符の組み合わせのうち出るものだけ（符20はツモの2飜から、
/// 符25はロンの2飜・ツモの3飜から）、満貫以上は満貫・跳満・倍満・三倍満・役満の倍数
/// （上限のないルールは2倍まで）。支払いが同じものは、飜の小さい方1つにまとめる。
/// 満貫になる組み合わせは、満貫にまとめる。
fn tiers(rule: &GameRule, is_oya: bool, is_tsumo: bool) -> Vec<(u8, u8)> {
    let mut found = Vec::new();
    for han in 1..=4u8 {
        for fu in [20u8, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110] {
            let exists = match fu {
                20 => is_tsumo && han >= 2,
                25 => han >= if is_tsumo { 3 } else { 2 },
                _ => true,
            };
            if exists && base_points(han, fu, rule.kiriage_mangan) < 2000 {
                found.push((han, fu));
            }
        }
    }
    let limit = if rule.yakuman_limit > 0 {
        rule.yakuman_limit
    } else {
        2
    };
    found.extend([5u8, 6, 8, 11].map(|han| (han, 0)));
    found.extend((1..=limit).map(|k| (13 * k, 0)));
    let key = |&(han, fu): &(u8, u8)| pay_key(&pay(rule, han, fu, is_oya, is_tsumo, 0));
    found.sort_by_key(key);
    found.dedup_by_key(|t| key(t));
    found
}

/// アガリの点数の動き。`target == winner` はツモ。供託はアガった人に入る。
fn agari_deltas(
    rule: &GameRule,
    sit: &Situation,
    (winner, target): (u8, u8),
    (han, fu): (u8, u8),
) -> [i32; 4] {
    let tsumo = winner == target;
    let s = pay(rule, han, fu, winner == sit.oya, tsumo, sit.honba);
    let mut deltas = [0i32; 4];
    for seat in 0..4u8 {
        let paid = match (tsumo, seat) {
            (_, w) if w == winner => 0,
            (true, o) if o == sit.oya => s.pay_tsumo_oya,
            (true, _) => s.pay_tsumo_ko,
            (false, t) if t == target => s.pay_ron,
            _ => 0,
        } as i32;
        deltas[seat as usize] -= paid;
        deltas[winner as usize] += paid;
    }
    deltas[winner as usize] += sit.sticks as i32 * 1000;
    deltas
}

/// 流局の点数の動き（ノーテン罰符）。テンパイとノーテンの人数が混ざるときだけ動く。
fn draw_deltas(rule: &GameRule, tenpai: [bool; 4]) -> [i32; 4] {
    let n = tenpai.iter().filter(|&&t| t).count() as i32;
    if n == 0 || n == 4 {
        return [0; 4];
    }
    tenpai.map(|t| {
        if t {
            rule.noten_penalty / n
        } else {
            -(rule.noten_penalty / (4 - n))
        }
    })
}

fn to_places(v: Vec<usize>) -> [u8; 4] {
    std::array::from_fn(|i| v[i] as u8)
}

impl ConditionTable {
    pub fn new(sit: Situation, rule: &GameRule) -> Self {
        let mut table = ConditionTable {
            situation: sit,
            rows: Vec::new(),
            groups: [(0, 0); 17],
            current_ranks: to_places(ranks(&sit.scores, rule)),
        };
        for winner in 0..4u8 {
            for target in 0..4u8 {
                let tsumo = winner == target;
                let group = table.rows.len();
                for (tier, (han, fu)) in tiers(rule, winner == sit.oya, tsumo)
                    .into_iter()
                    .enumerate()
                {
                    let deltas = agari_deltas(rule, &sit, (winner, target), (han, fu));
                    let kind = if tsumo { Kind::Tsumo } else { Kind::Ron };
                    let renchan = winner == sit.oya;
                    let mut row = table.row(rule, kind, deltas, 0, renchan, false);
                    (row.winner, row.loser) = (Some(winner), (!tsumo).then_some(target));
                    (row.tier, row.han, row.fu) = (tier as u16, han, fu);
                    table.rows.push(row);
                }
                table.groups[(winner * 4 + target) as usize] = (group, table.rows.len() - group);
            }
        }
        let group = table.rows.len();
        for mask in 0..16u8 {
            let tenpai: [bool; 4] = std::array::from_fn(|i| mask >> i & 1 == 1);
            let renchan = draw_is_renchan(rule, "exhaustive_draw", tenpai[sit.oya as usize]);
            let mut row = table.row(
                rule,
                Kind::Draw,
                draw_deltas(rule, tenpai),
                sit.sticks,
                renchan,
                true,
            );
            row.tenpai = tenpai;
            table.rows.push(row);
        }
        table.groups[DRAW_GROUP] = (group, 16);
        table
    }

    /// 局の後の値を埋めた行（結果の中身は呼ぶ側が足す）。
    fn row(
        &self,
        rule: &GameRule,
        kind: Kind,
        deltas: [i32; 4],
        sticks: u32,
        renchan: bool,
        is_draw: bool,
    ) -> Row {
        let sit = &self.situation;
        let scores: [i32; 4] = std::array::from_fn(|i| sit.scores[i] + deltas[i]);
        let pos = RoundPosition {
            round_wind: sit.round_wind,
            oya: sit.oya,
            honba: sit.honba,
            sticks,
        };
        let end = RoundEnd {
            is_renchan: renchan,
            is_draw,
            is_abortive_draw: false,
        };
        let next = next_step(&scores, pos, sit.game_mode, rule, end);
        let game_end = match next {
            NextStep::GameEnd { scores, .. } => Some(GameEnd {
                scores,
                ranks: to_places(ranks(&scores, rule)),
                over_start: scores.iter().filter(|&&s| s >= rule.starting_score).count() as u8,
                points: points(&scores, rule).try_into().expect("four players"),
            }),
            NextStep::NextRound(_) => None,
        };
        Row {
            kind,
            winner: None,
            loser: None,
            tier: 0,
            han: 0,
            fu: 0,
            tenpai: [false; 4],
            deltas,
            scores,
            ranks: to_places(ranks(&scores, rule)),
            renchan,
            next,
            end: game_end,
        }
    }

    /// 「誰が、誰から、何飜何符」にあたる行の番号。`target == winner` はツモ。`han` と `fu`
    /// は点数の計算の結果のとおり（役満は `yakuman` を立て、`han` は13の倍数）。一覧にない
    /// 点数（出ない組み合わせ）では None。
    pub fn fit(
        &self,
        rule: &GameRule,
        (winner, target): (u8, u8),
        han: u32,
        fu: u8,
        yakuman: bool,
    ) -> Option<usize> {
        let han = rule.scoring_han(han, yakuman) as u8;
        let want = agari_deltas(rule, &self.situation, (winner, target), (han, fu));
        let (start, len) = self.groups[(winner * 4 + target) as usize];
        (start..start + len).find(|&i| self.rows[i].deltas == want)
    }

    pub fn seat_view(&self, seat: u8) -> SeatView {
        let seat = seat as usize;
        let mut view = SeatView {
            ranks: self.rows.iter().map(|r| r.ranks[seat]).collect(),
            gaps: self
                .rows
                .iter()
                .map(|r| {
                    let order = seat_order(&r.scores);
                    std::array::from_fn(|k| r.scores[seat] - r.scores[order[k]])
                })
                .collect(),
            up: [None; 17],
            down: [None; 17],
        };
        let current = self.current_ranks[seat];
        for (g, &(start, len)) in self.groups.iter().enumerate() {
            let rows = start..start + len;
            view.up[g] = rows.clone().find(|&i| view.ranks[i] < current);
            view.down[g] = rows.into_iter().find(|&i| view.ranks[i] > current);
        }
        view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KO_RON: [i32; 22] = [
        1000, 1300, 1600, 2000, 2300, 2600, 2900, 3200, 3600, 3900, 4500, 5200, 5800, 6400, 7100,
        7700, 8000, 12000, 16000, 24000, 32000, 64000,
    ];
    const OYA_RON: [i32; 22] = [
        1500, 2000, 2400, 2900, 3400, 3900, 4400, 4800, 5300, 5800, 6800, 7700, 8700, 9600, 10600,
        11600, 12000, 18000, 24000, 36000, 48000, 96000,
    ];
    /// Payment of each non-dealer on a dealer tsumo.
    const OYA_TSUMO: [i32; 22] = [
        500, 700, 800, 1000, 1200, 1300, 1500, 1600, 1800, 2000, 2300, 2600, 2900, 3200, 3600,
        3900, 4000, 6000, 8000, 12000, 16000, 32000,
    ];

    fn sit(scores: [i32; 4], oya: u8, round_wind: u8, game_mode: u8) -> Situation {
        Situation {
            scores,
            oya,
            round_wind,
            honba: 0,
            sticks: 0,
            game_mode,
        }
    }

    fn rows(t: &ConditionTable, winner: usize, target: usize) -> &[Row] {
        let (start, len) = t.groups[winner * 4 + target];
        &t.rows[start..start + len]
    }

    fn table(s: Situation, preset: &str) -> (ConditionTable, GameRule) {
        let rule = GameRule::preset(preset).unwrap();
        (ConditionTable::new(s, &rule), rule)
    }

    #[test]
    fn payments_match_the_pay_chart() {
        let (t, _) = table(sit([25000; 4], 0, 0, 2), "tenhou");
        let ron = |w, l, d: usize| {
            rows(&t, w, l)
                .iter()
                .map(|r| r.deltas[d])
                .collect::<Vec<_>>()
        };
        assert_eq!(ron(1, 2, 1), KO_RON);
        assert_eq!(ron(1, 2, 2), KO_RON.map(|p| -p));
        assert_eq!(ron(0, 3, 0), OYA_RON);
        // Non-dealer tsumo: the dealer pays 2x the other payers (rounded up to 100).
        let tsumo = rows(&t, 1, 1);
        assert_eq!(tsumo.len(), 22);
        assert_eq!((tsumo[0].deltas[0], tsumo[0].deltas[2]), (-500, -300));
        assert_eq!((tsumo[9].deltas[0], tsumo[9].deltas[2]), (-2000, -1000));
        assert_eq!((tsumo[21].deltas[0], tsumo[21].deltas[2]), (-32000, -16000));
        let oya_tsumo: Vec<i32> = rows(&t, 0, 0).iter().map(|r| -r.deltas[1]).collect();
        assert_eq!(oya_tsumo, OYA_TSUMO);
        // 16 winner-target pairs, 16 draws, and the tiers carry the han and fu.
        assert_eq!(t.groups.iter().map(|g| g.1).sum::<usize>(), t.rows.len());
        assert_eq!((rows(&t, 1, 2)[0].han, rows(&t, 1, 2)[0].fu), (1, 30));
        assert_eq!(t.groups[DRAW_GROUP].1, 16);
    }

    #[test]
    fn rule_settings_shape_the_tiers() {
        let sit = sit([25000; 4], 0, 0, 2);
        let ron = |rule: &GameRule| -> Vec<i32> {
            let t = ConditionTable::new(sit, rule);
            rows(&t, 1, 2).iter().map(|r| r.deltas[1]).collect()
        };
        // Kiriage mangan: 4 han 30 fu and 3 han 60 fu are mangan.
        let kiriage = ron(&GameRule::preset("saikouisen").unwrap());
        assert!(!kiriage.contains(&7700) && kiriage.contains(&8000));
        let mut rule = GameRule::default_tenhou();
        rule.yakuman_limit = 3;
        assert_eq!(ron(&rule).last(), Some(&96000));
        rule.yakuman_limit = 0;
        assert_eq!(ron(&rule).last(), Some(&64000));
    }

    #[test]
    fn honba_and_sticks_go_to_the_winner() {
        let mut s = sit([25000; 4], 0, 0, 2);
        (s.honba, s.sticks) = (2, 3);
        let (t, _) = table(s, "tenhou");
        // Ron 1000: +600 honba, +3000 sticks to the winner; the loser pays 1600.
        assert_eq!(rows(&t, 1, 2)[0].deltas, [0, 4600, -1600, 0]);
        // Tsumo 500/300: +200 honba from each payer.
        assert_eq!(rows(&t, 1, 1)[0].deltas, [-700, 4700, -500, -500]);
        assert_eq!(
            rows(&t, 1, 2)[0].next,
            NextStep::NextRound(RoundPosition {
                round_wind: 0,
                oya: 1,
                honba: 0,
                sticks: 0
            })
        );
    }

    #[test]
    fn draws_split_the_noten_penalty() {
        let (t, _) = table(sit([25000; 4], 2, 0, 2), "tenhou");
        let draws = &t.rows[t.groups[DRAW_GROUP].0..];
        let one = &draws[0b0010];
        assert_eq!(
            (one.deltas, one.renchan),
            ([-1000, 3000, -1000, -1000], false)
        );
        let two = &draws[0b0101];
        assert_eq!(
            (two.deltas, two.renchan),
            ([1500, -1500, 1500, -1500], true)
        );
        assert_eq!(draws[0].deltas, [0; 4]);
        assert_eq!(draws[15].deltas, [0; 4]);
        // The dealer stays on tenpai: honba grows, the seat stays.
        assert_eq!(
            two.next,
            NextStep::NextRound(RoundPosition {
                round_wind: 0,
                oya: 2,
                honba: 1,
                sticks: 0
            })
        );
    }

    #[test]
    fn every_row_balances() {
        let cases = [
            (sit([25000; 4], 0, 0, 2), 0, 2),
            (sit([43000, 31000, 22000, 4000], 3, 1, 2), 1, 3),
            (sit([-1000, 38000, 31000, 32000], 3, 1, 2), 2, 0),
            (sit([20000, 20000, 24000, 36000], 3, 0, 1), 0, 4),
            (sit([30000, 20000, 25000, 25000], 3, 2, 2), 1, 1),
            (sit([30000, 20000, 25000, 25000], 0, 0, 0), 2, 3),
        ];
        for preset in ["tenhou", "mjsoul", "saikouisen", "wrc", "renmei"] {
            for (mut s, honba, sticks) in cases {
                (s.honba, s.sticks) = (honba, sticks);
                let (t, _) = table(s, preset);
                let before = s.scores.iter().sum::<i32>() + s.sticks as i32 * 1000;
                for r in &t.rows {
                    let (scores, sticks) = match &r.next {
                        NextStep::NextRound(p) => (r.scores, p.sticks),
                        NextStep::GameEnd { scores, sticks } => (*scores, *sticks),
                    };
                    assert_eq!(scores.iter().sum::<i32>() + sticks as i32 * 1000, before);
                    assert_eq!(
                        r.end.as_ref().map(|e| e.scores),
                        match r.next {
                            NextStep::GameEnd { scores, .. } => Some(scores),
                            _ => None,
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn ranks_move_past_the_players_in_between() {
        let mut s = sit([20000, 37000, 25000, 18000], 3, 0, 2);
        s.honba = 0;
        let (t, rule) = table(s, "tenhou");
        assert_eq!(t.current_ranks, [3, 1, 2, 4]);
        // 8000 from the player 17000 ahead: no overtaking of him, but of the one between.
        let i = t.fit(&rule, (0, 1), 5, 0, false).unwrap();
        let view = t.seat_view(0);
        assert_eq!((t.rows[i].ranks[0], t.rows[i].ranks[1]), (2, 1));
        assert_eq!(view.gaps[i], [-1000, 0, 3000, 10000]);
        // The smallest ron that lifts him one place is 5200 (2 han 80 fu).
        let up = view.up[1].unwrap();
        assert_eq!((t.rows[up].deltas[0], view.ranks[up]), (5200, 2));
        // A loss only moves the rank down; a win never does.
        assert!(view.down[2 * 4].is_some());
        assert_eq!(view.down[1], None);
    }

    #[test]
    fn sideways_moves_change_a_rank_either_way() {
        // Seat 1 is second; seats 0 and 2/3 trade points around it.
        let (t, _) = table(sit([30000, 26000, 24000, 20000], 1, 0, 2), "tenhou");
        let v = t.seat_view(1);
        // Seat 3 wins from seat 0: seat 0 drops below seat 1 first (up).
        let up = v.up[3 * 4].unwrap();
        assert_eq!((t.rows[up].deltas[3], v.ranks[up]), (4500, 1));
        assert_eq!(v.down[3 * 4], None);
        // Seat 2 wins from seat 0: seat 2 climbs past seat 1 while seat 0 is still above (down).
        let down = v.down[2 * 4].unwrap();
        assert_eq!((t.rows[down].deltas[2], v.ranks[down]), (2300, 3));
    }

    #[test]
    fn game_end_conditions() {
        let step = |t: &ConditionTable, i: usize| t.rows[i].next;
        // Bankruptcy: exactly 0 continues, below 0 ends.
        let (t, rule) = table(sit([3900, 41000, 30000, 25100], 2, 0, 2), "tenhou");
        let exact = t.fit(&rule, (1, 0), 2, 60, false).unwrap();
        let below = t.fit(&rule, (1, 0), 2, 70, false).unwrap();
        assert!(matches!(step(&t, exact), NextStep::NextRound(_)));
        assert!(matches!(step(&t, below), NextStep::GameEnd { .. }));
        // All-last, dealer on top with at least the return score: agari-yame and tenpai-yame.
        let (t, rule) = table(sit([20000, 20000, 24000, 36000], 3, 1, 2), "tenhou");
        let win = t.fit(&rule, (3, 0), 1, 30, false).unwrap();
        assert!(matches!(step(&t, win), NextStep::GameEnd { .. }));
        let draw = t.groups[DRAW_GROUP].0;
        assert!(matches!(step(&t, draw + 0b1000), NextStep::GameEnd { .. }));
        // A tie for the top with an earlier seat does not make the dealer the top.
        let (t, _) = table(sit([20000, 30000, 20000, 30000], 3, 1, 2), "tenhou");
        let draw = t.groups[DRAW_GROUP].0;
        let both = step(&t, draw + 0b1010);
        assert!(matches!(both, NextStep::NextRound(p) if p.honba == 1 && p.oya == 3));
        // Extension: nobody at 30,000 continues into the west round; the west round ends.
        let (t, _) = table(sit([25000; 4], 3, 1, 2), "tenhou");
        let draw = t.groups[DRAW_GROUP].0;
        assert!(
            matches!(step(&t, draw), NextStep::NextRound(p) if p.round_wind == 2 && p.oya == 0)
        );
        // The dealer on tenpai stays, and the game goes on while he is not the top.
        assert!(
            matches!(step(&t, draw + 0b1000), NextStep::NextRound(p) if p.round_wind == 1 && p.oya == 3)
        );
        let (t, _) = table(sit([25000; 4], 3, 2, 2), "tenhou");
        assert!(matches!(
            step(&t, t.groups[DRAW_GROUP].0 + 1),
            NextStep::GameEnd { .. }
        ));
        // Professional presets have no agari-yame, bankruptcy or extension.
        for name in ["renmei", "saikouisen", "kyoukai", "wrc"] {
            let (t, rule) = table(sit([-1000, 20000, 24000, 57000], 3, 1, 2), name);
            let win = t.fit(&rule, (3, 0), 1, 30, false).unwrap();
            assert!(matches!(step(&t, win), NextStep::NextRound(_)), "{name}");
            let (t, _) = table(sit([25000; 4], 3, 1, 2), name);
            let draw = t.groups[DRAW_GROUP].0;
            assert!(matches!(step(&t, draw), NextStep::GameEnd { .. }), "{name}");
        }
    }

    #[test]
    fn game_end_rows_carry_the_final_values() {
        let mut s = sit([20000, 20000, 24000, 36000], 3, 1, 2);
        s.sticks = 2;
        let (t, rule) = table(s, "tenhou");
        let win = t.fit(&rule, (3, 0), 1, 30, false).unwrap();
        let end = t.rows[win].end.clone().unwrap();
        assert_eq!(end.scores.iter().sum::<i32>(), 102000);
        assert_eq!(end.ranks, [4, 3, 2, 1]);
        assert_eq!(end.over_start, 1);
        assert_eq!(end.points.to_vec(), points(&end.scores, &rule));
    }

    #[test]
    fn fit_follows_the_rule_settings() {
        let (t, rule) = table(sit([25000; 4], 0, 0, 2), "tenhou");
        let at = |han, fu, yakuman| {
            t.fit(&rule, (1, 2), han, fu, yakuman)
                .map(|i| t.rows[i].han)
        };
        assert_eq!(at(2, 30, false), Some(1)); // 2 han 30 fu pays as 1 han 60 fu
        assert_eq!(at(1, 20, false), None);
        assert_eq!(at(1, 25, false), None);
        assert_eq!(at(14, 30, false), Some(13)); // kazoe yakuman
        assert_eq!(at(26, 0, true), Some(26));
        let (t, rule) = table(sit([25000; 4], 0, 0, 2), "saikouisen");
        // No kazoe yakuman: 13 han counts are sanbaiman.
        let i = t.fit(&rule, (1, 2), 14, 30, false).unwrap();
        assert_eq!(t.rows[i].han, 11);
        assert_eq!(t.fit(&rule, (1, 2), 1, 25, false), None);
    }
}
