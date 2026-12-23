//! 点差（docs/sanma_zan_ai_design.md 3.2）：着順が入れ替わる最小の点数と、精算の帯が変わる最小の点数。

use crate::observation_3p::Observation3P;
use crate::rule_3p::SanmaRule;
use crate::zan_eval::table_points;

/// 着順（席の番号順に、1〜3）。同点は起親に近い人が上。
pub fn places(scores: &[i32; 3], start_oya: u8) -> [u8; 3] {
    let mut seats = [0usize, 1, 2];
    seats.sort_by_key(|&s| (-scores[s], (s + 3 - start_oya as usize) % 3));
    let mut out = [0u8; 3];
    for (place, &s) in seats.iter().enumerate() {
        out[s] = place as u8 + 1;
    }
    out
}

/// `a` が `b` より上の着順か。
fn above(scores: &[i32; 3], start_oya: u8, a: usize, b: usize) -> bool {
    let p = places(scores, start_oya);
    p[a] < p[b]
}

/// 席 `w` のアガリの点数（翻数ごと）：ツモなら各席の払い、ロンなら放銃者の払い。本場を含む。
fn pays(obs: &Observation3P, rule: &SanmaRule, w: usize, han: u32) -> ([i32; 3], i32) {
    let dealer = w == obs.oya as usize;
    let (ron, ko, oya_pay) = table_points(rule, han, dealer);
    let honba = obs.honba as i32;
    let mut tsumo = [0i32; 3];
    for (q, t) in tsumo.iter_mut().enumerate() {
        if q != w {
            let base = if !dealer && q == obs.oya as usize {
                oya_pay
            } else {
                ko
            };
            *t = base + honba * rule.honba_tsumo_each;
        }
    }
    (tsumo, ron + honba * rule.honba_ron)
}

/// 相手1人に対する、着順が入れ替わる最小の点数。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankSwap {
    /// 上がる：自分のアガリで入る合計の点数（ツモ、その相手からの直撃、もう1人からのロン）。
    pub up: [Option<i32>; 3],
    /// 下がる：その相手のツモで自分が払う点数、その相手への放銃で払う点数、もう1人がその相手に放銃したときにその相手が
    /// 受け取る点数。
    pub down: [Option<i32>; 3],
}

/// 相手 `j` に対する、着順が入れ替わる最小の点数。
pub fn rank_swap(obs: &Observation3P, rule: &SanmaRule, j: usize) -> RankSwap {
    let me = obs.player_id as usize;
    let k = 3 - me - j;
    let s = obs.scores;
    let so = obs.start_oya;
    let mut out = RankSwap::default();
    let me_above = above(&s, so, me, j);
    for han in 1..=13u32 {
        let (mt, mr) = pays(obs, rule, me, han);
        let (jt, jr) = pays(obs, rule, j, han);
        if !me_above {
            let gain: i32 = mt.iter().sum();
            let after = [s[0] - mt[0], s[1] - mt[1], s[2] - mt[2]];
            let mut after = after;
            after[me] = s[me] + gain;
            if out.up[0].is_none() && above(&after, so, me, j) {
                out.up[0] = Some(gain);
            }
            let mut a = s;
            a[me] += mr;
            a[j] -= mr;
            if out.up[1].is_none() && above(&a, so, me, j) {
                out.up[1] = Some(mr);
            }
            let mut a = s;
            a[me] += mr;
            a[k] -= mr;
            if out.up[2].is_none() && above(&a, so, me, j) {
                out.up[2] = Some(mr);
            }
        } else {
            let mut a = s;
            for q in 0..3 {
                a[q] -= jt[q];
            }
            a[j] = s[j] + jt.iter().sum::<i32>();
            if out.down[0].is_none() && !above(&a, so, me, j) {
                out.down[0] = Some(jt[me]);
            }
            let mut a = s;
            a[j] += jr;
            a[me] -= jr;
            if out.down[1].is_none() && !above(&a, so, me, j) {
                out.down[1] = Some(jr);
            }
            let mut a = s;
            a[j] += jr;
            a[k] -= jr;
            if out.down[2].is_none() && !above(&a, so, me, j) {
                out.down[2] = Some(jr);
            }
        }
    }
    out
}

/// 精算の帯（0：0点以下、1：千点台、2：1万点台 … 10：9万点台以上）。
pub fn band(score: i32) -> usize {
    if score <= 0 {
        0
    } else {
        ((score / 10000 + 1) as usize).min(10)
    }
}

/// いまの着順での精算の帯と、帯が上がる・下がる最小の点数（自分の持ち点の増減。1,000点刻み）。1着は None。
pub fn settlement_band(obs: &Observation3P) -> Option<(usize, Option<i32>, Option<i32>)> {
    let me = obs.player_id as usize;
    let p = places(&obs.scores, obs.start_oya)[me];
    if p == 1 {
        return None;
    }
    let s = obs.scores[me];
    let b = band(s);
    let up = (1..=200).map(|i| i * 1000).find(|&d| band(s + d) > b);
    let down = (1..=200).map(|i| i * 1000).find(|&d| band(s - d) < b);
    Some((b, up, down))
}

/// いまの持ち点で半荘が終わったとしたときの、各席の精算のチップ。表にない帯なら None。
pub fn settlement_from_scores(
    scores: &[i32; 3],
    start_oya: u8,
    rule: &SanmaRule,
) -> Option<[i32; 3]> {
    let p = places(scores, start_oya);
    let mut out = [0i32; 3];
    let mut first = 0;
    for q in 0..3 {
        match p[q] {
            1 => first = q,
            place => out[q] = rule.chip_end(place, scores[q]).ok()?,
        }
    }
    out[first] = -(out.iter().sum::<i32>());
    Some(out)
}

/// いまの持ち点で半荘が終わったとしたときの、各席の精算のチップ。表にない帯なら None。
pub fn settlement_now(obs: &Observation3P, rule: &SanmaRule) -> Option<[i32; 3]> {
    settlement_from_scores(&obs.scores, obs.start_oya, rule)
}
