//! 手の値（docs/sanma_zan_ai_design.md 3.0・3.6）：向聴数、受け入れ、テンパイと待ち、フリテン、好形、好形テンパイ率。
//!
//! 向聴数・受け入れ・待ち・好形テンパイ率は、どれも同じ表引き（萬子・筒子・索子・字牌の4色の番号）から出るため、
//! 枚数の並びと4色の番号を1回だけ作り、牌を足し引きした1色だけ番号を更新してまとめて出す（[`evaluate`]）。

use crate::rule_3p::SanmaRule;
use crate::shanten::{
    calc_chitoi, calc_chitoi_four, calc_kokushi, calc_shanten_from_counts_zan, combine_normal,
    suit_key,
};
use crate::state_3p::wall::is_flower;
use crate::types::{Meld, TILE_MAX};
use crate::zan_ai::profile::{self, timed};
use crate::zan_ai::view::{KINDS, is_absent_kind};
use crate::zan_eval;

/// 三人打ちにある牌の種類（萬子の2〜8を除いた27種類）。
const VALID_KINDS: [usize; 27] = [
    0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33,
];

#[inline]
fn suit_of(kind: usize) -> usize {
    if kind >= 27 { 3 } else { kind / 9 }
}

#[inline]
fn suit_keys(c: &[u8; TILE_MAX]) -> [usize; 4] {
    [
        suit_key(c, 0),
        suit_key(c, 1),
        suit_key(c, 2),
        suit_key(c, 3),
    ]
}

#[inline]
fn shanten_with_keys(c: &[u8; TILE_MAX], keys: &[usize; 4], len_div3: u8) -> i8 {
    let mut sh = combine_normal(keys, len_div3);
    if sh <= 0 || len_div3 < 4 {
        return sh;
    }
    sh = sh.min(calc_chitoi_four(c));
    if sh > 0 {
        sh.min(calc_kokushi(c))
    } else {
        sh
    }
}

#[inline]
fn is_chiitoi_tenpai_13(c: &[u8; TILE_MAX], four_of_a_kind: bool) -> bool {
    if four_of_a_kind {
        calc_chitoi_four(c) == 0
    } else {
        calc_chitoi(c) == 0
    }
}

#[inline]
fn is_chiitoi_agari_14(c: &[u8; TILE_MAX], four_of_a_kind: bool) -> bool {
    if four_of_a_kind {
        c.iter().all(|&x| (x & 1) == 0)
    } else {
        c.iter().all(|&x| x == 0 || x == 2)
    }
}

/// 通常形のアガリ牌になり得るか（その種類か、数牌なら同じ色の隣を1枚以上持っているときだけ、面子か雀頭を作れる）。
#[inline]
fn has_standard_neighbor(c: &[u8; TILE_MAX], k: usize) -> bool {
    if c[k] > 0 {
        return true;
    }
    if k >= 27 {
        return false;
    }
    let pos = k % 9;
    (pos > 0 && c[k - 1] > 0) || (pos < 8 && c[k + 1] > 0)
}

/// 手牌（牌の番号）の、華牌を除いた種類ごとの枚数。
pub fn counts(hand: &[u8]) -> [u8; TILE_MAX] {
    let mut c = [0u8; TILE_MAX];
    for &t in hand {
        if !is_flower(t) {
            c[(t / 4) as usize] += 1;
        }
    }
    c
}

fn split_hand(hand: &[u8], melds: &[Meld]) -> ([u8; TILE_MAX], [u8; TILE_MAX], u8, u8) {
    let mut c = [0u8; TILE_MAX];
    let mut flowers = 0u8;
    let mut tot = 0u8;
    for &t in hand {
        if is_flower(t) {
            flowers += 1;
        } else {
            c[(t / 4) as usize] += 1;
            tot += 1;
        }
    }
    let mut own = c;
    for m in melds {
        for &t in &m.tiles {
            if !is_flower(t) {
                own[(t / 4) as usize] += 1;
            }
        }
    }
    (c, own, tot, flowers)
}

/// 向聴数（華牌を除いた手で数える）。
pub fn shanten(hand: &[u8]) -> i8 {
    let c = counts(hand);
    let len: u32 = c.iter().map(|&v| v as u32).sum();
    calc_shanten_from_counts_zan(&c, (len / 3) as u8)
}

/// 手に持っている華牌の枚数。
pub fn flowers_in_hand(hand: &[u8]) -> u8 {
    hand.iter().filter(|&&t| is_flower(t)).count() as u8
}

/// 受け入れ：引けば向聴数が減る牌の種類（華牌は含めない）。
pub fn ukeire(hand: &[u8]) -> Vec<u8> {
    let mut c = counts(hand);
    let tot: u8 = c.iter().sum();
    if tot >= 14 {
        return Vec::new();
    }
    let mut keys = suit_keys(&c);
    let base = shanten_with_keys(&c, &keys, tot / 3);
    let m_plus = (tot + 1) / 3;
    let mut out = Vec::new();
    for &k in &VALID_KINDS {
        if c[k] >= 4 {
            continue;
        }
        let s = suit_of(k);
        let old_k = keys[s];
        c[k] += 1;
        keys[s] = suit_key(&c, s);
        if shanten_with_keys(&c, &keys, m_plus) < base {
            out.push(k as u8);
        }
        c[k] -= 1;
        keys[s] = old_k;
    }
    out
}

/// 待ち（華牌を持つ手は、待ちを持たない）。
pub fn waits(hand: &[u8], melds: &[Meld], rule: &SanmaRule) -> Vec<u8> {
    let (mut c, own, tot, flowers) = split_hand(hand, melds);
    let need = 4usize.saturating_sub(melds.len());
    if flowers > 0 || (tot as usize) != 3 * need + 1 {
        return Vec::new();
    }
    let mut keys = suit_keys(&c);
    if shanten_with_keys(&c, &keys, tot / 3) != 0 {
        return Vec::new();
    }
    let special = melds.is_empty()
        && (is_chiitoi_tenpai_13(&c, rule.chiitoi_four_of_a_kind) || calc_kokushi(&c) == 0);
    let need_u8 = need as u8;
    let mut out = Vec::new();
    for &k in &VALID_KINDS {
        if own[k] >= 4 || (!special && !has_standard_neighbor(&c, k)) {
            continue;
        }
        let s = suit_of(k);
        let old_k = keys[s];
        c[k] += 1;
        keys[s] = suit_key(&c, s);
        let is_w = combine_normal(&keys, need_u8) == -1
            || (special
                && (is_chiitoi_agari_14(&c, rule.chiitoi_four_of_a_kind)
                    || calc_kokushi(&c) == -1));
        c[k] -= 1;
        keys[s] = old_k;
        if is_w {
            out.push(k as u8);
        }
    }
    out
}

/// 好形：待ちが2種類以上で、理論上の残り枚数（待ちの種類の数 × 4 − 自分の手牌と副露で使っている枚数）が6枚以上。
pub fn is_good_shape(hand: &[u8], melds: &[Meld], waits: &[u8]) -> bool {
    if waits.len() < 2 {
        return false;
    }
    let (_, own, _, _) = split_hand(hand, melds);
    is_good_shape_from_own(&own, waits)
}

#[inline]
fn is_good_shape_from_own(own: &[u8; TILE_MAX], waits: &[u8]) -> bool {
    waits.len() >= 2
        && waits
            .iter()
            .map(|&w| 4 - own[w as usize] as i32)
            .sum::<i32>()
            >= 6
}

#[allow(clippy::too_many_arguments)]
fn good_tenpai_rate_with_state(
    c: &mut [u8; TILE_MAX],
    own: &mut [u8; TILE_MAX],
    keys: &mut [usize; 4],
    tot: u8,
    flowers: u8,
    sh: i8,
    ukeire: &[u8],
    melds_len: usize,
    chiitoi_four: bool,
    n: &[u8; KINDS],
) -> Option<f32> {
    if flowers > 0 || sh != 1 {
        return None;
    }
    let need = 4usize.saturating_sub(melds_len);
    if (tot as usize) != 3 * need + 1 {
        return Some(0.0);
    }
    let m_base = tot / 3;
    let need_u8 = need as u8;
    let (mut all, mut good) = (0u32, 0u32);
    for &ku8 in ukeire {
        let k = ku8 as usize;
        let nk = n[k];
        if nk == 0 {
            continue;
        }
        let sk = suit_of(k);
        let old_sk = keys[sk];
        c[k] += 1;
        own[k] += 1;
        keys[sk] = suit_key(c, sk);

        let (mut tenpai, mut good_shape) = (false, false);
        for &d in &VALID_KINDS {
            if c[d] == 0 {
                continue;
            }
            let sd = suit_of(d);
            let old_sd = keys[sd];
            c[d] -= 1;
            own[d] -= 1;
            keys[sd] = suit_key(c, sd);

            let mut sh_d = combine_normal(keys, m_base);
            let mut special_d = false;
            if melds_len == 0 {
                let c4 = calc_chitoi_four(c);
                let ko = calc_kokushi(c);
                if sh_d > 0 {
                    sh_d = sh_d.min(c4).min(ko);
                }
                special_d = (if chiitoi_four {
                    c4 == 0
                } else {
                    calc_chitoi(c) == 0
                }) || ko == 0;
            }

            if sh_d == 0 {
                let mut w_count = 0usize;
                let mut theo = 0i32;
                for &wk in &VALID_KINDS {
                    if own[wk] >= 4 || (!special_d && !has_standard_neighbor(c, wk)) {
                        continue;
                    }
                    let sw = suit_of(wk);
                    let old_sw = keys[sw];
                    c[wk] += 1;
                    keys[sw] = suit_key(c, sw);
                    let is_w = combine_normal(keys, need_u8) == -1
                        || (special_d
                            && (is_chiitoi_agari_14(c, chiitoi_four) || calc_kokushi(c) == -1));
                    c[wk] -= 1;
                    keys[sw] = old_sw;
                    if is_w {
                        w_count += 1;
                        theo += 4 - own[wk] as i32;
                        if w_count >= 2 && theo >= 6 {
                            tenpai = true;
                            good_shape = true;
                            break;
                        }
                    }
                }
                if w_count >= 1 {
                    tenpai = true;
                }
            }

            c[d] += 1;
            own[d] += 1;
            keys[sd] = old_sd;
            if good_shape {
                break;
            }
        }

        c[k] -= 1;
        own[k] -= 1;
        keys[sk] = old_sk;

        if tenpai {
            all += nk as u32;
            if good_shape {
                good += nk as u32;
            }
        }
    }
    Some(if all == 0 {
        0.0
    } else {
        good as f32 / all as f32
    })
}

/// 好形テンパイ率（1向聴の手だけ）。牌 t を引いて何かを切ればテンパイにできる t の n(t) の和を分母、好形のテンパイに
/// できる t の n(t) の和を分子にする。1向聴でない手は None。分母が0なら 0。
pub fn good_tenpai_rate(
    hand: &[u8],
    melds: &[Meld],
    rule: &SanmaRule,
    n: &[u8; KINDS],
) -> Option<f32> {
    let (mut c, mut own, tot, flowers) = split_hand(hand, melds);
    if flowers > 0 || tot >= 14 {
        return None;
    }
    let mut keys = suit_keys(&c);
    let sh = shanten_with_keys(&c, &keys, tot / 3);
    if sh != 1 {
        return None;
    }
    let m_plus = (tot + 1) / 3;
    let mut uk = Vec::new();
    for &k in &VALID_KINDS {
        if c[k] >= 4 {
            continue;
        }
        let s = suit_of(k);
        let old_k = keys[s];
        c[k] += 1;
        keys[s] = suit_key(&c, s);
        if shanten_with_keys(&c, &keys, m_plus) < sh {
            uk.push(k as u8);
        }
        c[k] -= 1;
        keys[s] = old_k;
    }
    good_tenpai_rate_with_state(
        &mut c,
        &mut own,
        &mut keys,
        tot,
        flowers,
        sh,
        &uk,
        melds.len(),
        rule.chiitoi_four_of_a_kind,
        n,
    )
}

/// 1つの手の形に関する値を、4色の表引き番号を使い回してまとめて出した結果。
#[derive(Debug, Clone, PartialEq)]
pub struct HandEval {
    pub shanten: i8,
    pub flowers: u8,
    pub ukeire: Vec<u8>,
    pub waits: Vec<u8>,
    pub furiten: bool,
    pub good_shape: bool,
    pub good_tenpai_rate: Option<f32>,
}

/// 向聴数・受け入れ・待ち・フリテン・好形・好形テンパイ率を、同じ表を二度引きせずにまとめて計算する。
pub fn evaluate(
    hand: &[u8],
    melds: &[Meld],
    rule: &SanmaRule,
    n: &[u8; KINDS],
    own_discards: &[u32],
) -> HandEval {
    let (mut c, mut own, tot, flowers, mut keys, sh) = timed(profile::HV_SHANTEN, || {
        let (c, own, tot, flowers) = split_hand(hand, melds);
        let keys = suit_keys(&c);
        let sh = shanten_with_keys(&c, &keys, tot / 3);
        (c, own, tot, flowers, keys, sh)
    });

    let need = 4usize.saturating_sub(melds.len());
    let can_wait = flowers == 0 && sh == 0 && (tot as usize) == 3 * need + 1;
    let (ukeire, waits) = timed(profile::HV_UKEIRE, || {
        let mut uk = Vec::new();
        let mut ws = Vec::new();
        if tot < 14 {
            let check_special_wait = can_wait
                && melds.is_empty()
                && (is_chiitoi_tenpai_13(&c, rule.chiitoi_four_of_a_kind)
                    || calc_kokushi(&c) == 0);
            let m_plus = (tot + 1) / 3;
            for &k in &VALID_KINDS {
                if c[k] >= 4 {
                    continue;
                }
                let s = suit_of(k);
                let old_k = keys[s];
                c[k] += 1;
                keys[s] = suit_key(&c, s);
                let norm = combine_normal(&keys, m_plus);
                let mut sh_plus = norm;
                if sh_plus > 0 && m_plus >= 4 {
                    sh_plus = sh_plus.min(calc_chitoi_four(&c));
                    if sh_plus > 0 {
                        sh_plus = sh_plus.min(calc_kokushi(&c));
                    }
                }
                if sh_plus < sh {
                    uk.push(k as u8);
                }
                if can_wait && own[k] < 4 {
                    let is_w = norm == -1
                        || (check_special_wait
                            && (is_chiitoi_agari_14(&c, rule.chiitoi_four_of_a_kind)
                                || calc_kokushi(&c) == -1));
                    if is_w {
                        ws.push(k as u8);
                    }
                }
                c[k] -= 1;
                keys[s] = old_k;
            }
        }
        (uk, ws)
    });

    let (furiten_flag, good_shape) = timed(profile::HV_SHAPE, || {
        (
            furiten(&waits, own_discards),
            is_good_shape_from_own(&own, &waits),
        )
    });

    let good_tenpai_rate = timed(profile::HV_GOOD_RATE, || {
        good_tenpai_rate_with_state(
            &mut c,
            &mut own,
            &mut keys,
            tot,
            flowers,
            sh,
            &ukeire,
            melds.len(),
            rule.chiitoi_four_of_a_kind,
            n,
        )
    });

    HandEval {
        shanten: sh,
        flowers,
        ukeire,
        waits,
        furiten: furiten_flag,
        good_shape,
        good_tenpai_rate,
    }
}

/// 受け入れの確かめ用の計算（毎回手牌を写して向聴数を出し直すもとのやり方）。
pub fn ukeire_reference(hand: &[u8]) -> Vec<u8> {
    let base = shanten(hand);
    let own = counts(hand);
    let mut out = Vec::new();
    for (k, &held) in own.iter().enumerate() {
        if is_absent_kind(k) || held >= 4 {
            continue;
        }
        let mut h = hand.to_vec();
        h.push((k * 4) as u8);
        if shanten(&h) < base {
            out.push(k as u8);
        }
    }
    out
}

/// 好形テンパイ率の、確かめ用の計算（向聴数でふるわずに、全ての組み合わせで待ちを計算する）。`good_tenpai_rate` と
/// 同じ値になる。試験で、2つを比べる。
pub fn good_tenpai_rate_reference(
    hand: &[u8],
    melds: &[Meld],
    rule: &SanmaRule,
    n: &[u8; KINDS],
) -> Option<f32> {
    if flowers_in_hand(hand) > 0 || shanten(hand) != 1 {
        return None;
    }
    let (mut all, mut good) = (0u32, 0u32);
    for (k, &nk) in n.iter().enumerate().take(TILE_MAX) {
        if nk == 0 || is_absent_kind(k) {
            continue;
        }
        let mut h = hand.to_vec();
        h.push((k * 4) as u8);
        let (mut tenpai, mut good_shape) = (false, false);
        let mut kinds_done = [false; TILE_MAX];
        for i in 0..h.len() {
            let d = (h[i] / 4) as usize;
            if kinds_done[d] {
                continue;
            }
            kinds_done[d] = true;
            let mut rest = h.clone();
            rest.remove(i);
            let w = zan_eval::waits(&rest, melds, rule);
            if !w.is_empty() {
                tenpai = true;
                if is_good_shape(&rest, melds, &w) {
                    good_shape = true;
                }
            }
        }
        if tenpai {
            all += nk as u32;
            if good_shape {
                good += nk as u32;
            }
        }
    }
    Some(if all == 0 {
        0.0
    } else {
        good as f32 / all as f32
    })
}

/// まとめて出した `ev` が、もとの計算（受け入れ・面子分解の待ち・好形・好形テンパイ率）と全て一致するか。
pub fn matches_reference(
    ev: &HandEval,
    hand: &[u8],
    melds: &[Meld],
    rule: &SanmaRule,
    n: &[u8; KINDS],
    own_discards: &[u32],
) -> bool {
    let ref_waits = if flowers_in_hand(hand) > 0 {
        Vec::new()
    } else {
        zan_eval::waits(hand, melds, rule)
    };
    ev.shanten == shanten(hand)
        && ev.flowers == flowers_in_hand(hand)
        && ev.ukeire == ukeire_reference(hand)
        && ev.waits == ref_waits
        && ev.furiten == furiten(&ref_waits, own_discards)
        && ev.good_shape == is_good_shape(hand, melds, &ref_waits)
        && ev.good_tenpai_rate == good_tenpai_rate_reference(hand, melds, rule, n)
}

/// 自分の捨て牌に待ちの牌があるか（フリテン）。
pub fn furiten(waits: &[u8], own_discards: &[u32]) -> bool {
    own_discards
        .iter()
        .any(|&d| waits.contains(&((d / 4) as u8)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_hand_internal;
    use crate::types::MeldType;

    fn tiles(s: &str) -> Vec<u8> {
        parse_hand_internal(s).unwrap().0
    }

    #[test]
    fn good_shape_definition() {
        let r = SanmaRule::default_zan();
        // 延べ単（1234筒で1・4筒待ち）：2種類 × 4 − 2枚 = 6 → 好形。
        let h = tiles("1234p789p234s555s");
        let w = waits(&h, &[], &r);
        assert_eq!(w, vec![9, 12]);
        assert!(is_good_shape(&h, &[], &w));
        // シャンポン（11筒・99筒）：2種類 × 4 − 4枚 = 4 → 好形でない。
        let h = tiles("11p99p234p567s555s");
        let w = waits(&h, &[], &r);
        assert_eq!(w, vec![9, 17]);
        assert!(!is_good_shape(&h, &[], &w));
        // 両面（23筒）：8枚 → 好形。
        let h = tiles("23p567p234s555s99s");
        let w = waits(&h, &[], &r);
        assert!(is_good_shape(&h, &[], &w));
    }

    #[test]
    fn ukeire_skips_kinds_held_four_times() {
        // 4枚持っている種類を足すと5枚目になり、向聴数の計算が落ちていた（監査の指摘）。
        let h = tiles("5555p123s456s789s1z");
        let u = ukeire(&h);
        assert!(!u.contains(&13));
    }

    #[test]
    fn flowers_in_hand_are_not_tenpai() {
        let r = SanmaRule::default_zan();
        let mut h = tiles("23p567p234s555s9s");
        h.push(136);
        assert!(waits(&h, &[], &r).is_empty());
        assert_eq!(flowers_in_hand(&h), 1);
    }

    #[test]
    fn good_tenpai_rate_counts_only_tenpai_draws() {
        let r = SanmaRule::default_zan();
        // 1向聴：23筒 567筒 234索 555索 89索（13枚）。
        let h = tiles("23p567p234s555s89s");
        assert_eq!(h.len(), 13);
        assert_eq!(shanten(&h), 1);
        let n = [4u8; KINDS];
        let rate = good_tenpai_rate(&h, &[], &r, &n).unwrap();
        assert!(rate > 0.0 && rate <= 1.0);
        assert!(good_tenpai_rate(&tiles("23p567p234s555s99s"), &[], &r, &n).is_none());
    }

    #[test]
    fn combined_evaluate_matches_reference_across_special_and_melded_hands() {
        let mut r_four = SanmaRule::default_zan();
        let mut r_two = SanmaRule::default_zan();
        r_two.chiitoi_four_of_a_kind = false;
        r_four.chiitoi_four_of_a_kind = true;
        let n = [2u8; KINDS];
        let cases: &[(&str, usize)] = &[
            ("1112345678999p", 0),        // 純正九蓮宝燈（9面待ち）
            ("19m19p19s1234567z", 0),     // 国士無双13面待ち
            ("19m19p19s1123457z", 0),     // 国士無双1向聴
            ("1111p22p33s44s55s6z", 0),   // 4枚使い七対子テンパイ
            ("1111p22p33s44s5s6z7z", 0),  // 4枚使い七対子1向聴
            ("23p567p234s555s89s", 0),    // 通常形1向聴
            ("23p567p234s55s", 1),        // 副露1つの10枚テンパイ
            ("23p567p23s", 2),            // 副露2つの7枚1向聴
            ("5z", 4),                    // 副露4つの裸単騎
        ];
        for &(s, n_melds) in cases {
            let h = tiles(s);
            let melds: Vec<Meld> = (0..n_melds)
                .map(|i| {
                    let base = ((27 + i) * 4) as u8;
                    Meld::new(MeldType::Pon, vec![base, base + 1, base + 2], true, -1, None)
                })
                .collect();
            for rule in [&r_four, &r_two] {
                let ev = evaluate(&h, &melds, rule, &n, &[36]);
                assert!(matches_reference(&ev, &h, &melds, rule, &n, &[36]), "{s}");
                assert_eq!(ev.ukeire, ukeire(&h), "{s}");
                assert_eq!(ev.waits, waits(&h, &melds, rule), "{s}");
                assert_eq!(ev.good_tenpai_rate, good_tenpai_rate(&h, &melds, rule, &n), "{s}");
            }
        }
    }
}
