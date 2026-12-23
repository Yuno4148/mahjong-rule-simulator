//! 危険度（docs/sanma_zan_ai_design.md 3.7）。
//!
//! 牌の種類 X を切る場合に、相手1人ごとに、X に当たる待ちの形の組み合わせの数（コンボ数）を、待ちの種類
//! （両面・嵌張・辺張・シャンポン・単騎）ごとに数える。定義は四人打ち（`crate::ai::danger`）と同じで、
//! ザンルールの変更（萬子の2〜8は n を0、華牌は形に使わない、オープンリーチの相手は見えている待ち）を加える。

use crate::agari::{Mentsu, find_divisions};
use crate::types::{Hand, Meld, TILE_MAX};

/// 待ちの種類の数（両面・嵌張・辺張・シャンポン・単騎）。
pub const SHAPES: usize = 5;
/// 待ちの種類ごとの、取りうる最大のコンボ数。
pub const MAX: [u8; SHAPES] = [32, 16, 16, 6, 4];

/// 1つの牌の種類 × 相手1人あたりの、待ちの種類ごとのコンボ数（両面・嵌張・辺張・シャンポン・単騎の順）。
pub type Combos = [u8; SHAPES];

/// 萬子の2〜8（三人打ちに存在しない牌の種類）か。
pub fn is_absent_kind(k: usize) -> bool {
    (1..=7).contains(&k)
}

/// 見えている枚数（34種類）から、見えていない枚数 n を出す。萬子の2〜8は0。
pub fn unseen(seen: &[u8; TILE_MAX]) -> [u8; TILE_MAX] {
    let mut n = [0u8; TILE_MAX];
    for k in 0..TILE_MAX {
        if !is_absent_kind(k) {
            n[k] = 4u8.saturating_sub(seen[k]);
        }
    }
    n
}

/// 相手1人について、34種類それぞれのコンボ数を出す。`genbutsu` はその相手に対する現物の種類。
pub fn combo_counts(n: &[u8; TILE_MAX], genbutsu: &[bool; TILE_MAX]) -> [Combos; TILE_MAX] {
    let mut out = [[0u8; SHAPES]; TILE_MAX];
    for (x, c) in out.iter_mut().enumerate() {
        if genbutsu[x] || is_absent_kind(x) {
            continue;
        }
        let nn = |t: usize| n[t] as u16;
        let nx = nn(x);
        c[3] = (nx * nx.saturating_sub(1) / 2) as u8;
        c[4] = nx as u8;
        if x >= 27 {
            continue;
        }
        let r = x % 9;
        let mut ryanmen = 0u16;
        // XとX+3の両面（同じ色の中）。X+3が現物なら、その形は0（スジ）。
        if r + 3 <= 8 && !genbutsu[x + 3] {
            ryanmen += nn(x + 1) * nn(x + 2);
        }
        // X−3とXの両面。
        if r >= 3 && !genbutsu[x - 3] {
            ryanmen += nn(x - 2) * nn(x - 1);
        }
        c[0] = ryanmen as u8;
        if (1..=7).contains(&r) {
            c[1] = (nn(x - 1) * nn(x + 1)) as u8;
        }
        if r == 2 {
            c[2] = (nn(x - 2) * nn(x - 1)) as u8;
        } else if r == 6 {
            c[2] = (nn(x + 1) * nn(x + 2)) as u8;
        }
    }
    out
}

/// オープンリーチの相手の、見えている待ちによる値。待ちの牌でアガれる形（手牌の取り方で成り立つものすべて）の値を
/// 最大にし、それ以外は0。待ちの牌が現物なら0。`hand` は見せている手牌（牌の番号、13枚・10枚…）。
pub fn open_riichi_combos(
    hand: &[u8],
    melds: &[Meld],
    waits: &[u8],
    genbutsu: &[bool; TILE_MAX],
) -> [Combos; TILE_MAX] {
    let mut out = [[0u8; SHAPES]; TILE_MAX];
    // 待ちの牌のどれかが現物（自分で捨てた牌を含む）なら、フリテンで、待ちのどの牌でもロンされない。
    if waits
        .iter()
        .any(|&w| (w as usize) < TILE_MAX && genbutsu[w as usize])
    {
        return out;
    }
    let need = 4 - melds.len();
    let base: Vec<u8> = hand.iter().filter(|&&t| t < 136).map(|&t| t / 4).collect();
    for &w in waits {
        let w = w as usize;
        if w >= TILE_MAX || genbutsu[w] {
            continue;
        }
        let mut kinds = base.clone();
        kinds.push(w as u8);
        let h = Hand::new(Some(kinds));
        let mut shapes = [false; SHAPES];
        for div in find_divisions(&h) {
            if div.body.len() != need {
                continue;
            }
            if div.head as usize == w {
                shapes[4] = true;
            }
            for m in &div.body {
                match *m {
                    Mentsu::Koutsu(k) if k as usize == w => shapes[3] = true,
                    Mentsu::Shuntsu(s) => {
                        let s = s as usize;
                        if w == s + 1 {
                            shapes[1] = true;
                        } else if w == s || w == s + 2 {
                            // 端の牌で待つ：12で3、89で7を待つ形は辺張、それ以外は両面。
                            let penchan =
                                (w == s + 2 && s.is_multiple_of(9)) || (w == s && s % 9 == 6);
                            if penchan {
                                shapes[2] = true;
                            } else {
                                shapes[0] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // 七対子・国士無双の待ちは単騎。
        if shapes.iter().all(|&b| !b) {
            shapes[4] = true;
        }
        for i in 0..SHAPES {
            if shapes[i] {
                out[w][i] = MAX[i];
            }
        }
    }
    out
}

/// トークンに入れる値（待ちの種類ごとに最大の値で割る）。
pub fn normalized(c: &Combos) -> [f32; SHAPES] {
    std::array::from_fn(|i| c[i] as f32 / MAX[i] as f32)
}

/// 観測からの、いまの危険度（席の番号順。自分の所は0）。オープンリーチの相手は、見えている待ちによる値。
pub fn current(
    obs: &crate::observation_3p::Observation3P,
    rule: &crate::rule_3p::SanmaRule,
) -> [[Combos; TILE_MAX]; 3] {
    let me = obs.player_id as usize;
    let seen = crate::zan_ai::view::seen_counts(obs);
    let mut s34 = [0u8; TILE_MAX];
    s34.copy_from_slice(&seen[..TILE_MAX]);
    let n = unseen(&s34);
    let mut out = [[[0u8; SHAPES]; TILE_MAX]; 3];
    for (t, o) in out.iter_mut().enumerate() {
        if t == me {
            continue;
        }
        let g = genbutsu_of(obs, t);
        *o = if !obs.open_hands[t].is_empty() {
            let hand: Vec<u8> = obs.open_hands[t].iter().map(|&x| x as u8).collect();
            let waits = crate::zan_eval::waits(&hand, &obs.melds[t], rule);
            open_riichi_combos(&hand, &obs.melds[t], &waits, &g)
        } else {
            combo_counts(&n, &g)
        };
    }
    out
}

/// 観測の、席 `t` に対する現物。
pub fn genbutsu_of(obs: &crate::observation_3p::Observation3P, t: usize) -> [bool; TILE_MAX] {
    let mut g = [false; TILE_MAX];
    if let Some(row) = obs.genbutsu.get(t) {
        for (k, &v) in row.iter().enumerate().take(TILE_MAX) {
            g[k] = v;
        }
    }
    g
}

/// 自分の待ちの見え方：全員に見えている牌だけで n を数え、自分に対する現物で数えたコンボ数。
pub fn own_visibility(obs: &crate::observation_3p::Observation3P) -> [Combos; TILE_MAX] {
    let me = obs.player_id as usize;
    let mut seen = crate::zan_ai::view::seen_counts(obs);
    // 自分がオープンリーチなら、手牌は全員に見えているので引かない。
    let own_hidden: &[u32] = if obs.open_hands[me].is_empty() {
        &obs.hands[me]
    } else {
        &[]
    };
    for &t in own_hidden {
        let k = (t / 4) as usize;
        if k < seen.len() {
            seen[k] = seen[k].saturating_sub(1);
        }
    }
    let mut s34 = [0u8; TILE_MAX];
    s34.copy_from_slice(&seen[..TILE_MAX]);
    combo_counts(&unseen(&s34), &genbutsu_of(obs, me))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manzu_one_and_nine_have_only_shanpon_and_tanki() {
        let n = unseen(&[0; TILE_MAX]);
        let c = combo_counts(&n, &[false; TILE_MAX]);
        // 1萬（種類0）：2萬・3萬がないので、両面・嵌張・辺張は0。
        assert_eq!(c[0], [0, 0, 0, 6, 4]);
        assert_eq!(c[8], [0, 0, 0, 6, 4]);
        // 萬子の2〜8は値を持たない。
        assert_eq!(c[4], [0; SHAPES]);
        // 5筒（種類13）：両面は 4×4＋4×4＝32、嵌張16。
        assert_eq!(c[13], [32, 16, 0, 6, 4]);
        // 3筒（種類11）：両面（4筒5筒）16、嵌張16、辺張（1筒2筒）16。
        assert_eq!(c[11], [16, 16, 16, 6, 4]);
    }

    #[test]
    fn genbutsu_and_suji() {
        let n = unseen(&[0; TILE_MAX]);
        let mut g = [false; TILE_MAX];
        g[10] = true; // 2筒が現物
        let c = combo_counts(&n, &g);
        assert_eq!(c[10], [0; SHAPES]);
        // 5筒：2筒と5筒の両面は2筒が現物なので0。5筒と8筒の両面だけ残る。
        assert_eq!(c[13][0], 16);
    }

    #[test]
    fn open_riichi_uses_visible_waits() {
        use crate::parser::parse_hand_internal;
        // 2345678筒 234索 555索：待ちは2・5・8筒で、どれも単騎（延べ単の重なり）。
        let (hand, _) = parse_hand_internal("2345678p234s555s").unwrap();
        let waits = [10u8, 13, 16];
        let c = open_riichi_combos(&hand, &[], &waits, &[false; TILE_MAX]);
        assert_eq!(c[10], [0, 0, 0, 0, 4]);
        assert_eq!(c[13], [0, 0, 0, 0, 4]);
        assert_eq!(c[11], [0; SHAPES]);
        // 23456筒 234索 555索 77索：待ちは1・4・7筒の両面。
        let (h2, _) = parse_hand_internal("23456p234s555s77s").unwrap();
        let c2 = open_riichi_combos(&h2, &[], &[9, 12, 15], &[false; TILE_MAX]);
        assert_eq!(c2[9][0], 32);
        assert_eq!(c2[12][0], 32);
        assert_eq!(c2[15][0], 32);
        let mut g = [false; TILE_MAX];
        g[12] = true;
        let c = open_riichi_combos(&h2, &[], &[9, 12, 15], &g);
        // 4筒が現物ならフリテンで、1・7筒も含めて、どの待ちの牌でもロンされない。
        assert_eq!(c[12], [0; SHAPES]);
        assert_eq!(c[9], [0; SHAPES]);
    }
}
