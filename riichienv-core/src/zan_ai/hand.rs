//! 手の値（docs/sanma_zan_ai_design.md 3.0・3.6）：向聴数、受け入れ、テンパイと待ち、フリテン、好形、好形テンパイ率。

use crate::rule_3p::SanmaRule;
use crate::shanten::calc_shanten_from_counts_zan;
use crate::state_3p::wall::is_flower;
use crate::types::{Meld, TILE_MAX};
use crate::zan_ai::view::{KINDS, is_absent_kind};
use crate::zan_eval;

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
    let base = shanten(hand);
    let own = counts(hand);
    let mut out = Vec::new();
    for (k, &held) in own.iter().enumerate() {
        // すでに4枚持っている種類は、引けない。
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

/// 待ち（華牌を持つ手は、待ちを持たない）。
pub fn waits(hand: &[u8], melds: &[Meld], rule: &SanmaRule) -> Vec<u8> {
    if flowers_in_hand(hand) > 0 {
        return Vec::new();
    }
    zan_eval::waits(hand, melds, rule)
}

/// 好形：待ちが2種類以上で、理論上の残り枚数（待ちの種類の数 × 4 − 自分の手牌と副露で使っている枚数）が6枚以上。
pub fn is_good_shape(hand: &[u8], melds: &[Meld], waits: &[u8]) -> bool {
    if waits.len() < 2 {
        return false;
    }
    let mut own = counts(hand);
    for m in melds {
        for &t in &m.tiles {
            if !is_flower(t) {
                own[(t / 4) as usize] += 1;
            }
        }
    }
    let theoretical: i32 = waits.iter().map(|&w| 4 - own[w as usize] as i32).sum();
    theoretical >= 6
}

/// 好形テンパイ率（1向聴の手だけ）。牌 t を引いて何かを切ればテンパイにできる t の n(t) の和を分母、好形のテンパイに
/// できる t の n(t) の和を分子にする。1向聴でない手は None。分母が0なら 0。
pub fn good_tenpai_rate(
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
        // 引いても、何を切ってもテンパイに届かない牌は、切る牌を試さない（1枚切って、向聴数が減ることはない）。
        if shanten(&h) > 0 {
            continue;
        }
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
            // テンパイの形でない手（向聴数が0でない）に、待ちはない。待ちの計算の前に、軽い向聴数でふるう。
            if shanten(&rest) != 0 {
                continue;
            }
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

/// 好形テンパイ率の、確かめ用の計算（向聴数でふるわずに、全ての組み合わせで待ちを計算する）。`good_tenpai_rate` と
/// 同じ値になる。時間の計測（`colab/measure_zan.py`）と試験で、2つを比べる。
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
}
