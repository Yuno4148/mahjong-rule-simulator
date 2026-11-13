//! 手の形の計算。
//!
//! 切った後（鳴いて切った後）の13枚について、次を数える。
//!
//! - 色ごとの分け方：同じ牌を2回使わずに、手牌をブロックに分ける分け方のすべて
//!   （[`color_splits`]。設計メモ7章）。
//! - 手全体の取り方：色ごとの分け方を1つずつ選んだ組み合わせのすべて（[`hand_combos`]）。
//! - 1枚引いて変わる範囲：引く牌ごとの、引いて切った後の向聴数・受け入れと、進む牌・
//!   良くなる牌の分類（[`draw_report`]）。その先（もう1枚引く）は探さない。
//!
//! 向聴数と待ちは [`crate::shanten`] の計算を呼ぶ。ここは分け方と取り方だけを持つ。
//! 副露は数え上げに入れず、面子の数と位置として別に持つ。

use std::collections::HashMap;

use crate::ai::hand_state::tile_counts;
use crate::shanten::calc_shanten_from_counts;
use crate::types::{Meld, MeldType, TILE_MAX};

/// ブロックの種類。並びは、同じ位置から始まるブロックを並べる順でもある。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlockKind {
    Shuntsu,
    Koutsu,
    Ryanmen,
    Kanchan,
    Penchan,
    Toitsu,
    Isolated,
}
use BlockKind::*;

const BLOCK_KINDS: [BlockKind; 7] = [Shuntsu, Koutsu, Ryanmen, Kanchan, Penchan, Toitsu, Isolated];

/// ブロック1つ。`tile` は、色の中で、そのブロックのいちばん小さい牌の位置（0が1、字牌は東が0）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub kind: BlockKind,
    pub tile: u8,
}

impl Block {
    fn is_taatsu(&self) -> bool {
        matches!(self.kind, Ryanmen | Kanchan | Penchan)
    }

    /// 位置の表（種類ごとの並び。両面は2〜3から7〜8の6つ、辺張は12と89の2つ）での番号。
    pub fn position(&self) -> usize {
        let t = self.tile as usize;
        match self.kind {
            Ryanmen => t - 1,
            Penchan => usize::from(t == 7),
            _ => t,
        }
    }

    /// ターツが面子になる牌の位置。
    fn completions(&self) -> Vec<usize> {
        let t = self.tile as usize;
        match self.kind {
            Ryanmen | Penchan => [t.checked_sub(1), Some(t + 2).filter(|&c| c <= 8)]
                .into_iter()
                .flatten()
                .collect(),
            Kanchan => vec![t + 1],
            _ => Vec::new(),
        }
    }

    /// 面子になる受けの残り枚数（ターツは完成する牌の合計、対子は同じ牌の残り）。
    fn uke(&self, rem: &[u8]) -> u8 {
        match self.kind {
            Toitsu => rem[self.tile as usize],
            _ => self.completions().iter().map(|&c| rem[c]).sum(),
        }
    }

    /// 同じ色の2つの牌 `x` と `y`（x != y）が作るターツ。
    fn taatsu_between(x: usize, y: usize) -> Block {
        let lo = x.min(y);
        let kind = match x.abs_diff(y) {
            2 => Kanchan,
            _ if lo == 0 || lo == 7 => Penchan,
            _ => Ryanmen,
        };
        Block {
            kind,
            tile: lo as u8,
        }
    }
}

/// ブロックが使う牌の、いちばん小さい牌からの差。
fn offsets(kind: BlockKind) -> &'static [usize] {
    match kind {
        Shuntsu => &[0, 1, 2],
        Koutsu => &[0, 0, 0],
        Ryanmen | Penchan => &[0, 1],
        Kanchan => &[0, 2],
        Toitsu => &[0, 0],
        Isolated => &[0],
    }
}

/// その位置から始まるブロックが、色の中に収まるか（`len` は色の牌の種類数。数牌は9、字牌は7）。
fn fits(kind: BlockKind, i: usize, len: usize) -> bool {
    let suit = len == 9;
    match kind {
        Koutsu | Toitsu | Isolated => true,
        Shuntsu => suit && i <= 6,
        Ryanmen => suit && (1..=6).contains(&i),
        Kanchan => suit && i <= 6,
        Penchan => suit && (i == 0 || i == 7),
    }
}

/// 2つのブロックが同時にあると劣る分け方になるか（劣る分け方を外す3つの決まり）。
fn bad_pair(a: &Block, b: &Block, suit: bool) -> bool {
    let (ta, tb) = (a.tile as usize, b.tile as usize);
    match (a.kind, b.kind) {
        // 孤立牌どうしを合わせると、ターツや対子になる。
        (Isolated, Isolated) => ta == tb || (suit && ta.abs_diff(tb) <= 2),
        (Isolated, _) | (_, Isolated) => {
            let (iso, other) = if a.kind == Isolated { (a, b) } else { (b, a) };
            // ターツまたは対子と孤立牌を合わせると、面子になる。
            match other.kind {
                Toitsu => iso.tile == other.tile,
                _ if other.is_taatsu() => other.completions().contains(&(iso.tile as usize)),
                _ => false,
            }
        }
        _ if a.is_taatsu() && b.is_taatsu() => {
            // 4枚を小さい順に並べて前後2枚に組み直すと、どちらも隣り合う2枚になる（組み直す前と違う）。
            let span = |x: &Block| (x.tile as usize, x.tile as usize + offsets(x.kind)[1]);
            let (pa, pb) = (span(a), span(b));
            let mut s = [pa.0, pa.1, pb.0, pb.1];
            s.sort();
            let regroup = [(s[0], s[1]), (s[2], s[3])];
            s[1] - s[0] == 1 && s[3] - s[2] == 1 && !(regroup == [pa, pb] || regroup == [pb, pa])
        }
        _ => false,
    }
}

fn enumerate(
    counts: &mut [u8; 9],
    len: usize,
    last: (usize, BlockKind),
    cur: &mut Vec<Block>,
    out: &mut Vec<Vec<Block>>,
) {
    let Some(i) = (0..len).find(|&i| counts[i] > 0) else {
        out.push(cur.clone());
        return;
    };
    for kind in BLOCK_KINDS {
        if (i, kind) < last || !fits(kind, i, len) {
            continue;
        }
        let block = Block {
            kind,
            tile: i as u8,
        };
        if cur.iter().any(|a| bad_pair(a, &block, len == 9)) {
            continue;
        }
        let offs = offsets(kind);
        let mut used = 0;
        for &o in offs {
            if counts[i + o] == 0 {
                break;
            }
            counts[i + o] -= 1;
            used += 1;
        }
        if used == offs.len() {
            cur.push(block);
            enumerate(counts, len, (i, kind), cur, out);
            cur.pop();
        }
        for &o in &offs[..used] {
            counts[i + o] += 1;
        }
    }
}

/// 色（0〜2が萬子・筒子・索子、3が字牌）の、牌の種類の番号の始まりと、牌の種類数。
fn color_range(color: usize) -> (usize, usize) {
    (color * 9, if color < 3 { 9 } else { 7 })
}

/// 色ごとの分け方1つ。
#[derive(Debug, Clone)]
pub struct ColorSplit {
    pub color: u8,
    pub blocks: Vec<Block>,
    /// ブロックの種類（[`BlockKind`] の並び）ごとの数。
    pub counts: [u8; 7],
    /// 面子になる受けがいちばん少ないターツまたは対子と、その受けの残り枚数。
    pub weakest: Option<(Block, u8)>,
}

impl ColorSplit {
    fn new(color: usize, blocks: Vec<Block>, rem: &[u8]) -> Self {
        let mut counts = [0u8; 7];
        let mut weakest: Option<(Block, u8)> = None;
        for b in &blocks {
            counts[b.kind as usize] += 1;
            if b.is_taatsu() || b.kind == Toitsu {
                let v = b.uke(rem);
                if weakest.is_none_or(|(_, w)| v < w) {
                    weakest = Some((*b, v));
                }
            }
        }
        Self {
            color: color as u8,
            blocks,
            counts,
            weakest,
        }
    }

    /// ブロックの位置：種類ごとに、その色のどこにいくつあるか。
    pub fn positions(&self) -> [[u8; 9]; 7] {
        let mut out = [[0u8; 9]; 7];
        for b in &self.blocks {
            out[b.kind as usize][b.position()] += 1;
        }
        out
    }

    /// 受け（残り枚数）の6つの表：面子になる横・面子になる縦・ターツになる横・
    /// ターツになる横の受けの、できるターツの受け・ターツになる縦・
    /// ターツになる縦の受けの、できる対子の受け。`rem` はこの色の牌の残り枚数。
    pub fn uke(&self, rem: &[u8]) -> [[u8; 9]; 6] {
        let mut t = [[0u8; 9]; 6];
        for b in &self.blocks {
            let x = b.tile as usize;
            match b.kind {
                Ryanmen | Kanchan | Penchan => {
                    for c in b.completions() {
                        t[0][c] = rem[c];
                    }
                }
                Toitsu => t[1][x] = rem[x],
                Isolated => {
                    t[4][x] = rem[x];
                    t[5][x] = t[5][x].max(rem[x].saturating_sub(1));
                    if rem.len() == 9 {
                        for y in x.saturating_sub(2)..=(x + 2).min(8) {
                            if y != x {
                                t[2][y] = rem[y];
                                t[3][y] = t[3][y].max(Block::taatsu_between(x, y).uke(rem));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        t
    }
}

/// 色ごとの分け方のすべて。`counts` は手牌（副露を除く）の牌の種類ごとの枚数、`remaining` は残り枚数。
/// 牌のない色には、ブロックのない分け方が1つある。
pub fn color_splits(counts: &[u8; TILE_MAX], remaining: &[u8; TILE_MAX]) -> [Vec<ColorSplit>; 4] {
    std::array::from_fn(|color| {
        let (start, len) = color_range(color);
        let mut local = [0u8; 9];
        local[..len].copy_from_slice(&counts[start..start + len]);
        let mut raw = Vec::new();
        enumerate(&mut local, len, (0, Shuntsu), &mut Vec::new(), &mut raw);
        let rem = &remaining[start..start + len];
        raw.into_iter()
            .map(|blocks| ColorSplit::new(color, blocks, rem))
            .collect()
    })
}

/// 副露の面子の位置：色ごとに、[順子の位置、刻子の位置（槓子を含む）]。
pub fn meld_positions(melds: &[Meld]) -> [[[u8; 9]; 2]; 4] {
    let mut out = [[[0u8; 9]; 2]; 4];
    for m in melds {
        let kind = m.tiles.iter().map(|t| (t / 4) as usize).min().unwrap_or(0);
        let (color, pos) = (kind / 9, kind % 9);
        out[color][usize::from(m.meld_type != MeldType::Chi)][pos] += 1;
    }
    out
}

/// 手全体の取り方で、いちばん弱いブロック。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weakest {
    pub color: u8,
    pub block: Block,
    pub remaining: u8,
}

/// 手全体の取り方1つ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandCombo {
    /// 色ごとに選んだ分け方の番号（[`color_splits`] の並びの中の番号）。
    pub picks: [usize; 4],
    /// 面子（副露を含む）・両面・嵌張・辺張・対子・孤立牌の数。
    pub counts: [u8; 6],
    /// 面子・ターツ・対子の数の合計から5を引いた数。
    pub surplus: i8,
    /// 雀頭の候補の数（対子の数）。
    pub jantou: u8,
    /// この取り方での向聴数。
    pub shanten: i8,
    pub weakest: Option<Weakest>,
}

/// 色ごとの分け方を1つずつ選んだ取り方のすべて。向聴数の小さい順で、同じなら分け方の番号の順。
pub fn hand_combos(splits: &[Vec<ColorSplit>; 4], meld_count: usize) -> Vec<HandCombo> {
    let mut out = Vec::new();
    for a in 0..splits[0].len() {
        for b in 0..splits[1].len() {
            for c in 0..splits[2].len() {
                for d in 0..splits[3].len() {
                    let picks = [a, b, c, d];
                    out.push(combine(splits, picks, meld_count));
                }
            }
        }
    }
    out.sort_by_key(|c| (c.shanten, c.picks));
    out
}

fn combine(splits: &[Vec<ColorSplit>; 4], picks: [usize; 4], meld_count: usize) -> HandCombo {
    let chosen: Vec<&ColorSplit> = (0..4).map(|c| &splits[c][picks[c]]).collect();
    let sum = |k: BlockKind| chosen.iter().map(|s| s.counts[k as usize]).sum::<u8>();
    let mentsu = meld_count as u8 + sum(Shuntsu) + sum(Koutsu);
    let counts = [
        mentsu,
        sum(Ryanmen),
        sum(Kanchan),
        sum(Penchan),
        sum(Toitsu),
        sum(Isolated),
    ];
    let taatsu = counts[1] + counts[2] + counts[3];
    let jantou = counts[4];
    let has_head = i8::from(jantou > 0);
    let t = (taatsu + jantou) as i8 - has_head;
    let m = mentsu as i8;
    let mut weakest: Option<Weakest> = None;
    for s in &chosen {
        if let Some((block, remaining)) = s.weakest
            && weakest.is_none_or(|w| remaining < w.remaining)
        {
            weakest = Some(Weakest {
                color: s.color,
                block,
                remaining,
            });
        }
    }
    HandCombo {
        picks,
        counts,
        surplus: (mentsu + taatsu + jantou) as i8 - 5,
        jantou,
        shanten: 8 - 2 * m - t.min((4 - m).max(0)) - has_head,
        weakest,
    }
}

/// 好形か：待ちの種類の数 × 4 から、自分の手牌（副露を含む）で使っている待ちの牌の枚数を引いた数が、
/// 6枚以上。ノベタン以上が好形で、嵌張・辺張・シャンポン・単騎は好形でない。
pub fn is_good_shape(
    waits: &[bool; TILE_MAX],
    hand: &[u8; TILE_MAX],
    melds: &[u8; TILE_MAX],
) -> bool {
    let n: i32 = (0..TILE_MAX)
        .filter(|&t| waits[t])
        .map(|t| 4 - (hand[t] + melds[t]) as i32)
        .sum();
    n >= 6
}

/// 13枚の手の、向聴数（一般手・七対子・国士無双の最小）と、引くと向聴数が進む牌の種類。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eval {
    pub shanten: i8,
    pub waits: [bool; TILE_MAX],
}

/// 引く牌の分類（[`DrawEntry::class`] のビット）。
pub const ADVANCE: u8 = 1;
pub const IMPROVE: u8 = 2;
pub const GOOD_ADVANCE: u8 = 4;
pub const GOOD_TENPAI: u8 = 8;

/// 1枚引いて切った後の13枚。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrawEntry {
    pub tile: u8,
    /// その牌の残り枚数。
    pub remaining: u8,
    /// 引いて切った後の向聴数。アガリ牌なら -1。
    pub shanten: i8,
    /// 引いて切った後の受け入れ（テンパイなら待ち）の残り枚数の合計。
    pub ukeire_total: u8,
    pub tenpai: bool,
    pub good: bool,
    /// [`ADVANCE`] などのビットの和。
    pub class: u8,
    /// 切る牌の種類。アガリ牌では None。
    pub discard: Option<u8>,
}

/// 1枚引いて変わる範囲。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrawReport {
    /// 残り枚数が1枚以上の牌の種類ごと（牌の種類の番号の順）。
    pub entries: Vec<DrawEntry>,
    /// 分類（進む・良くなる・進んで好形のテンパイ・テンパイのまま好形）ごとの、牌の種類の数と
    /// 残り枚数の合計。
    pub summary: [(u8, u16); 4],
    /// 自分から見えていない牌の総数（率の分母）。
    pub unseen_total: u16,
}

/// 13枚の計算の覚え。同じ13枚は、1回の呼び出しの中で2回計算しない。
#[derive(Default)]
pub struct ShapeCache {
    evals: HashMap<[u8; TILE_MAX], Eval>,
    draws: HashMap<([u8; TILE_MAX], [u8; TILE_MAX]), DrawReport>,
    /// 13枚の向聴数を実際に計算した回数。
    pub eval_calls: usize,
}

impl ShapeCache {
    pub fn eval(&mut self, counts: &[u8; TILE_MAX]) -> Eval {
        if let Some(e) = self.evals.get(counts) {
            return e.clone();
        }
        self.eval_calls += 1;
        let len_div3 = (counts.iter().map(|&c| c as usize).sum::<usize>() / 3) as u8;
        let shanten = calc_shanten_from_counts(counts, len_div3);
        let mut waits = [false; TILE_MAX];
        for t in (0..TILE_MAX).filter(|&t| counts[t] < 4) {
            let mut next = *counts;
            next[t] += 1;
            waits[t] = calc_shanten_from_counts(&next, len_div3) < shanten;
        }
        let e = Eval { shanten, waits };
        self.evals.insert(*counts, e.clone());
        e
    }
}

fn ukeire_sum(waits: &[bool; TILE_MAX], remaining: &[u8; TILE_MAX], drawn: Option<usize>) -> u8 {
    (0..TILE_MAX)
        .filter(|&t| waits[t])
        .map(|t| remaining[t] - u8::from(drawn == Some(t) && remaining[t] > 0))
        .sum()
}

/// 13枚の手 `counts`（副露の牌は `melds`）に、残り枚数が1枚以上の牌を1枚引いて、14枚から1枚切った後の
/// 13枚を調べる。切る牌は、向聴数がいちばん小さいもの、同じなら受け入れの残り枚数の合計がいちばん
/// 多いもの、それも同じなら牌の種類の小さいもの。
pub fn draw_report(
    counts: &[u8; TILE_MAX],
    melds: &[u8; TILE_MAX],
    remaining: &[u8; TILE_MAX],
    cache: &mut ShapeCache,
) -> DrawReport {
    let key = (*counts, *remaining);
    if let Some(r) = cache.draws.get(&key) {
        return r.clone();
    }
    let len_div3 = (counts.iter().map(|&c| c as usize).sum::<usize>() / 3) as u8;
    let now = cache.eval(counts);
    let now_total = ukeire_sum(&now.waits, remaining, None);
    let now_good = now.shanten == 0 && is_good_shape(&now.waits, counts, melds);
    let mut report = DrawReport {
        unseen_total: remaining.iter().map(|&r| r as u16).sum(),
        ..Default::default()
    };
    for t in (0..TILE_MAX).filter(|&t| remaining[t] > 0) {
        let mut c14 = *counts;
        c14[t] += 1;
        let mut entry = DrawEntry {
            tile: t as u8,
            remaining: remaining[t],
            shanten: -1,
            ukeire_total: 0,
            tenpai: false,
            good: false,
            class: 0,
            discard: None,
        };
        if calc_shanten_from_counts(&c14, len_div3) >= 0 {
            // 切る牌を選ぶ：向聴数が小さく、受け入れが多く、牌の種類が小さい順。
            let (best, e) = (0..TILE_MAX)
                .filter(|&u| c14[u] > 0)
                .map(|u| {
                    let mut c13 = c14;
                    c13[u] -= 1;
                    (u, cache.eval(&c13))
                })
                .min_by_key(|(u, e)| {
                    let total = ukeire_sum(&e.waits, remaining, Some(t));
                    (e.shanten, std::cmp::Reverse(total), *u)
                })
                .unwrap();
            let mut c13 = c14;
            c13[best] -= 1;
            entry.discard = Some(best as u8);
            entry.shanten = e.shanten;
            entry.ukeire_total = ukeire_sum(&e.waits, remaining, Some(t));
            entry.tenpai = e.shanten == 0;
            entry.good = entry.tenpai && is_good_shape(&e.waits, &c13, melds);
        }
        if entry.shanten < now.shanten {
            entry.class |= ADVANCE;
            if entry.good {
                entry.class |= GOOD_ADVANCE;
            }
        } else if entry.shanten == now.shanten
            && (entry.ukeire_total > now_total || (entry.good && !now_good))
        {
            entry.class |= IMPROVE;
        }
        if entry.good && now.shanten == 0 && !now_good {
            entry.class |= GOOD_TENPAI;
        }
        for (i, bit) in [ADVANCE, IMPROVE, GOOD_ADVANCE, GOOD_TENPAI]
            .into_iter()
            .enumerate()
        {
            if entry.class & bit != 0 {
                report.summary[i].0 += 1;
                report.summary[i].1 += entry.remaining as u16;
            }
        }
        report.entries.push(entry);
    }
    cache.draws.insert(key, report.clone());
    report
}

/// 切った後（鳴いて切った後）の13枚についての、手の形の計算の結果。
#[derive(Debug, Clone)]
pub struct ShapeReport {
    /// 向聴数（一般手・七対子・国士無双の最小）。
    pub shanten: i8,
    pub splits: [Vec<ColorSplit>; 4],
    pub melds: [[[u8; 9]; 2]; 4],
    pub combos: Vec<HandCombo>,
    /// テンパイなら、待ちの牌の種類（残り枚数が0の牌も含む）。
    pub wait_kinds: [bool; TILE_MAX],
    pub furiten: bool,
    pub good_shape: bool,
    /// 1枚引いて変わる範囲。向聴数が `max_shanten` を超える手では None。
    pub draws: Option<DrawReport>,
}

/// 13枚の手 `hand`（136種の牌の番号）と副露の、手の形の計算。`remaining` は牌の種類ごとの残り枚数、
/// `furiten` は自分がフリテンになる牌の種類（切る牌を含める）。`max_shanten` が Some なら、向聴数が
/// それを超える手では、1枚引いて変わる範囲を数えない。
pub fn shape_report(
    hand: &[u8],
    melds: &[Meld],
    remaining: &[u8; TILE_MAX],
    furiten: &[bool; TILE_MAX],
    cache: &mut ShapeCache,
    max_shanten: Option<i8>,
) -> ShapeReport {
    let counts = tile_counts(hand.iter().copied());
    let meld_counts = tile_counts(melds.iter().flat_map(|m| m.tiles.iter().copied()));
    let eval = cache.eval(&counts);
    let tenpai = eval.shanten == 0;
    let wait_kinds = if tenpai {
        eval.waits
    } else {
        [false; TILE_MAX]
    };
    let splits = color_splits(&counts, remaining);
    let combos = hand_combos(&splits, melds.len());
    let draws = match max_shanten {
        Some(m) if eval.shanten > m => None,
        _ => Some(draw_report(&counts, &meld_counts, remaining, cache)),
    };
    ShapeReport {
        shanten: eval.shanten,
        melds: meld_positions(melds),
        combos,
        splits,
        furiten: (0..TILE_MAX).any(|t| wait_kinds[t] && furiten[t]),
        good_shape: tenpai && is_good_shape(&wait_kinds, &counts, &meld_counts),
        wait_kinds,
        draws,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::hand_state::remaining_counts;
    use crate::parser::parse_hand_internal;
    use crate::shanten::calc_normal;

    fn parse(text: &str) -> (Vec<u8>, Vec<Meld>) {
        parse_hand_internal(text).unwrap()
    }

    fn counts_of(text: &str) -> [u8; TILE_MAX] {
        tile_counts(parse(text).0)
    }

    /// 手牌と副露だけが見えているときの残り枚数。
    fn remaining_of(hand: &[u8], melds: &[Meld]) -> [u8; TILE_MAX] {
        let hc = tile_counts(hand.iter().copied());
        let mc = tile_counts(melds.iter().flat_map(|m| m.tiles.iter().copied()));
        remaining_counts(&hc, &mc, &[0; TILE_MAX])
    }

    /// 分け方を "34 45" のような文字列（ブロックを空白で区切り、並べ替える）にする。
    fn name(s: &ColorSplit) -> String {
        let mut parts: Vec<String> = s
            .blocks
            .iter()
            .map(|b| {
                offsets(b.kind)
                    .iter()
                    .map(|o| (b.tile as usize + o + 1).to_string())
                    .collect()
            })
            .collect();
        parts.sort();
        parts.join(" ")
    }

    fn norm(text: &str) -> String {
        let mut parts: Vec<&str> = text.split(' ').collect();
        parts.sort();
        parts.join(" ")
    }

    /// 1色の手牌（"3445m" など）の分け方を、並べ替えた名前の並びにする。
    fn names(text: &str) -> Vec<String> {
        let counts = counts_of(text);
        let color = (0..TILE_MAX).find(|&t| counts[t] > 0).unwrap() / 9;
        let mut v: Vec<String> = color_splits(&counts, &[4; TILE_MAX])[color.min(3)]
            .iter()
            .map(name)
            .collect();
        v.sort();
        v
    }

    fn expect(text: &str, want: &[&str]) {
        let mut w: Vec<String> = want.iter().map(|s| norm(s)).collect();
        w.sort();
        assert_eq!(names(text), w, "{text}");
    }

    #[test]
    fn splits_of_the_examples() {
        expect("3445m", &["34 45", "345 4", "44 35"]);
        expect("4556m", &["456 5", "45 56", "55 46"]);
        expect("5678m", &["56 78", "5 678", "567 8"]);
        expect("1234m", &["12 34", "123 4", "1 234"]);
    }

    #[test]
    fn splits_of_pairs_honors_and_edges() {
        expect("44m", &["44"]);
        expect("444m", &["444"]);
        expect("4444m", &["444 4", "44 44"]);
        expect("12m", &["12"]);
        expect("89m", &["89"]);
        expect("13m", &["13"]);
        expect("19m", &["1 9"]);
        expect("1112z", &["111 2"]);
        expect("11z", &["11"]);
        expect("12z", &["1 2"]);
        // 111 23 の手：123と11、111と23、そして1と12と13（劣る分け方を外す3つの決まりに当たらない）。
        expect("11123m", &["123 11", "111 23", "1 12 13"]);
    }

    #[test]
    fn full_flush_splits_are_finite_and_stable() {
        let counts = counts_of("1112345678999m");
        let a = color_splits(&counts, &[4; TILE_MAX]);
        let b = color_splits(&counts, &[4; TILE_MAX]);
        assert_eq!(a[0].len(), b[0].len());
        assert!(a[0].iter().zip(&b[0]).all(|(x, y)| name(x) == name(y)));
        println!("清一色 1112345678999m の分け方：{}", a[0].len());
        assert!(a[0].len() > 10);
    }

    #[test]
    fn positions_and_uke_of_5678() {
        // 5678：56＋78 の面子になる横の受けは 4・7・6・9（5678は萬子の位置4〜7）。
        let counts = counts_of("5678m");
        let rem = [4u8; TILE_MAX];
        let splits = color_splits(&counts, &rem);
        let find = |n: &str| splits[0].iter().find(|s| name(s) == norm(n)).unwrap();
        let s = find("56 78");
        assert_eq!(s.counts, [0, 0, 2, 0, 0, 0, 0]);
        assert_eq!(s.positions()[Ryanmen as usize][3], 1);
        assert_eq!(s.positions()[Ryanmen as usize][5], 1);
        let uke = s.uke(&rem[..9]);
        // 56の4・7、78の6・9。
        assert_eq!(uke[0], [0, 0, 0, 4, 0, 4, 4, 0, 4]);
        let s = find("5 678");
        let uke = s.uke(&rem[..9]);
        // 孤立の5：ターツになる横は3・4・6・7、縦は5。できるターツの受けは、35→4で4、
        // 45→3・6で8、56→4・7で8、57→6で4。できる対子の受けは、残り4−1。
        assert_eq!(uke[2], [0, 0, 4, 4, 0, 4, 4, 0, 0]);
        assert_eq!(uke[3], [0, 0, 4, 8, 0, 8, 4, 0, 0]);
        assert_eq!(uke[4][4], 4);
        assert_eq!(uke[5][4], 3);
    }

    /// 手の取り方のすべてと、手牌の枚数（副露を除く）。
    fn combos_of(text: &str) -> (Vec<HandCombo>, [u8; TILE_MAX]) {
        let (hand, melds) = parse(text);
        let counts = tile_counts(hand.iter().copied());
        let splits = color_splits(&counts, &remaining_of(&hand, &melds));
        (hand_combos(&splits, melds.len()), counts)
    }

    #[test]
    fn surplus_head_less_and_meld() {
        // 面子1（789s）・ターツ5（12m 45m 78p 12s 45s）：ブロック6、過不足+1、雀頭なし。
        let (combos, counts) = combos_of("1245m78p1245s789s");
        let top = &combos[0];
        assert_eq!(top.counts, [1, 3, 0, 2, 0, 0]);
        assert_eq!((top.surplus, top.jantou, top.shanten), (1, 0, 8 - 2 - 3));
        assert_eq!(top.shanten, calc_normal(&counts, 4));
        // 副露があれば、面子に数える。
        let (combos, counts) = combos_of("45m78p1245s11z(123m)");
        assert_eq!(combos[0].counts[0], 1);
        assert_eq!(combos[0].shanten, calc_normal(&counts, 3));
        // 足りない手：孤立ばかり。ターツも対子もなければ、いちばん弱いブロックはなし。
        let (combos, _) = combos_of("159m159p159s123z");
        assert_eq!(combos[0].surplus, -5);
        assert!(combos[0].weakest.is_none());
    }

    #[test]
    fn weakest_block_is_the_one_with_fewer_tiles_left() {
        // 56m は4・7、13p は2だけ。2pが1枚しか残っていなければ13pが弱い。
        let (hand, melds) = parse("56m13p");
        let mut rem = remaining_of(&hand, &melds);
        rem[9 + 1] = 1;
        let splits = color_splits(&tile_counts(hand.iter().copied()), &rem);
        let w = hand_combos(&splits, 0)[0].weakest.unwrap();
        assert_eq!((w.color, w.block.kind, w.remaining), (1, Kanchan, 1));
    }

    /// 乱数（線形合同法。種は固定）。
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }

    #[test]
    fn combos_shanten_matches_calc_normal_on_random_hands() {
        let mut rng = Lcg(20261113);
        let (mut max_combos, mut max_hand, mut mismatches) = (0, String::new(), 0);
        for i in 0..6000 {
            // 使う色を絞る（清一色・二色の手を多くする）。
            let mask = [1, 2, 4, 3, 5, 6, 15, 15][rng.next(8)];
            let kinds: Vec<usize> = (0..TILE_MAX)
                .filter(|&t| mask >> (t / 9).min(3) & 1 == 1)
                .collect();
            let (mut wall, mut melds) = ([4u8; TILE_MAX], Vec::new());
            for _ in 0..[0, 0, 1, 2, 3][i % 5] {
                let k = kinds[rng.next(kinds.len())];
                let chi = k < 27 && k % 9 <= 6 && kinds.contains(&(k + 2)) && rng.next(2) == 0;
                let ks = if chi { [k, k + 1, k + 2] } else { [k; 3] };
                let enough =
                    |&x: &usize| wall[x] as usize >= ks.iter().filter(|&&y| y == x).count();
                if !ks.iter().all(enough) || !kinds.contains(&k) {
                    continue;
                }
                ks.iter().for_each(|&x| wall[x] -= 1);
                let tiles = ks
                    .iter()
                    .enumerate()
                    .map(|(n, &x)| (x * 4 + n) as u8)
                    .collect();
                let mt = if chi { MeldType::Chi } else { MeldType::Pon };
                melds.push(Meld::new(mt, tiles, true, 1, None));
            }
            let mut hand = Vec::new();
            while hand.len() + 3 * melds.len() < 13 {
                let k = kinds[rng.next(kinds.len())];
                if wall[k] > 0 {
                    wall[k] -= 1;
                    hand.push((k * 4 + 3 - wall[k] as usize) as u8);
                }
            }
            let counts = tile_counts(hand.iter().copied());
            let splits = color_splits(&counts, &remaining_of(&hand, &melds));
            let combos = hand_combos(&splits, melds.len());
            let want = calc_normal(&counts, (hand.len() / 3) as u8);
            if combos[0].shanten != want {
                // 本体の向聴数は、残りの牌がなく待てない形（4枚とも手にある牌の単騎など）を1つ遠く数える。
                // 取り方の向聴数は枚数の制限を見ないので、そのような手だけが1つ小さくなる。
                println!(
                    "不一致 {counts:?} 副露 {} 取り方 {} 本体 {want}",
                    melds.len(),
                    combos[0].shanten
                );
                assert!(combos[0].shanten + 1 == want && counts.contains(&4));
                mismatches += 1;
            }
            assert!(
                combos
                    .windows(2)
                    .all(|w| (w[0].shanten, w[0].picks) <= (w[1].shanten, w[1].picks))
            );
            if combos.len() > max_combos {
                (max_combos, max_hand) = (combos.len(), format!("{counts:?} 副露 {}", melds.len()));
            }
        }
        println!(
            "不一致：{mismatches}/6000、取り方がいちばん多かった手：{max_hand}（{max_combos}）"
        );
    }

    fn report(text: &str, furiten: &[bool; TILE_MAX]) -> ShapeReport {
        let (hand, melds) = parse(text);
        let rem = remaining_of(&hand, &melds);
        shape_report(
            &hand,
            &melds,
            &rem,
            furiten,
            &mut ShapeCache::default(),
            None,
        )
    }

    #[test]
    fn good_shape_by_waits() {
        let good = |text: &str| report(text, &[false; TILE_MAX]).good_shape;
        assert!(good("56m123p456p789s11z")); // 両面
        assert!(good("4567m123p456p789s")); // ノベタン（4・7）：8−2
        assert!(!good("46m123p456p789s11z")); // 嵌張
        assert!(!good("12m123p456p789s11z")); // 辺張
        assert!(!good("55m22z123p456p789s")); // シャンポン：8−4
        assert!(!good("5m123p456p789s111z")); // 単騎
        // 自分で使っている分を引く：4mを副露で使うと、両面56mの待ちは4+1で好形でなくなる。
        assert!(!good("56m123p456p11z(p4m)"));
    }

    #[test]
    fn furiten_uses_discards_of_the_waits() {
        let text = "56m123p456p789s11z";
        let mut furiten = [false; TILE_MAX];
        assert!(!report(text, &furiten).furiten);
        furiten[3] = true; // 4mを捨てている
        assert!(report(text, &furiten).furiten);
        furiten[3] = false;
        furiten[0] = true; // 待ちでない牌
        assert!(!report(text, &furiten).furiten);
    }

    fn draws_of(text: &str) -> (DrawReport, Eval) {
        let (hand, melds) = parse(text);
        let counts = tile_counts(hand.iter().copied());
        let mc = tile_counts(melds.iter().flat_map(|m| m.tiles.iter().copied()));
        let rem = remaining_of(&hand, &melds);
        let mut cache = ShapeCache::default();
        let report = draw_report(&counts, &mc, &rem, &mut cache);
        (report, cache.eval(&counts))
    }

    fn entry(r: &DrawReport, kind: usize) -> &DrawEntry {
        r.entries.iter().find(|e| e.tile as usize == kind).unwrap()
    }

    #[test]
    fn kanchan_tenpai_becomes_ryanmen_tenpai() {
        // 46m 123p 456p 789s 11z：5m待ちの嵌張。3mまたは7mを引いて4m・6mを切れば、
        // 3m→ 36?でなく、4を引いて6を切ると45＋...。7m を引いて4m を切ると67m（5・8待ち）で
        // 両面（4枚×2−0）の好形。
        let (r, now) = draws_of("46m123p456p789s11z");
        assert_eq!(now.shanten, 0);
        let seven = entry(&r, 6);
        assert!(seven.tenpai && seven.good);
        assert_eq!(seven.discard, Some(3));
        assert_ne!(seven.class & IMPROVE, 0);
        assert_ne!(seven.class & GOOD_TENPAI, 0);
        // 進む牌は、待ち（5m）だけ。
        let adv: Vec<u8> = r
            .entries
            .iter()
            .filter(|e| e.class & ADVANCE != 0)
            .map(|e| e.tile)
            .collect();
        assert_eq!(adv, vec![4]);
        assert_eq!(r.summary[0], (1, 4));
    }

    #[test]
    fn advancing_tiles_match_ukeire_on_random_hands() {
        let mut rng = Lcg(7);
        for _ in 0..300 {
            let mut wall = [4u8; TILE_MAX];
            let mut hand = Vec::new();
            while hand.len() < 13 {
                // 数牌に偏らせる。
                let k = if rng.next(5) == 0 {
                    rng.next(TILE_MAX)
                } else {
                    rng.next(18)
                };
                if wall[k] > 0 {
                    wall[k] -= 1;
                    hand.push((k * 4 + 3 - wall[k] as usize) as u8);
                }
            }
            let counts = tile_counts(hand.iter().copied());
            let rem = remaining_of(&hand, &[]);
            let mut cache = ShapeCache::default();
            let r = draw_report(&counts, &[0; TILE_MAX], &rem, &mut cache);
            let now = cache.eval(&counts);
            let adv: Vec<usize> = r
                .entries
                .iter()
                .filter(|e| e.class & ADVANCE != 0)
                .map(|e| e.tile as usize)
                .collect();
            let want: Vec<usize> = (0..TILE_MAX)
                .filter(|&t| now.waits[t] && rem[t] > 0)
                .collect();
            assert_eq!(adv, want, "{counts:?}");
        }
    }

    #[test]
    fn iishanten_ukeire_grows() {
        // 12m 123p456p789p 5s9s：一向聴で、受け入れは1m・2m・3m・5s・9sの16枚（3+3+4+3+3）。
        // 4sを引いて9sを切ると 12m と 45s のまま一向聴で、受け入れは1m・2m・3m・4s・5s・3s・6sの
        // 24枚（3+3+4+3+3+4+4。引いた4sは1枚減る）に増える。
        let (r, now) = draws_of("12m123p456p789p59s");
        assert_eq!(now.shanten, 1);
        let e = entry(&r, 21);
        assert_eq!((e.shanten, e.ukeire_total, e.discard), (1, 24, Some(26)));
        assert_ne!(e.class & IMPROVE, 0);
        assert_eq!(e.class & ADVANCE, 0);
        assert_eq!(r.unseen_total, 136 - 13);
    }

    #[test]
    fn same_thirteen_is_not_evaluated_twice() {
        let (hand, melds) = parse("2m4m6m5p7p8p3s4s6s7s9s1z2z");
        let counts = tile_counts(hand.iter().copied());
        let rem = remaining_of(&hand, &melds);
        let mut cache = ShapeCache::default();
        let _ = draw_report(&counts, &[0; TILE_MAX], &rem, &mut cache);
        let calls = cache.eval_calls;
        assert_eq!(calls, cache.evals.len());
        // 同じ呼び出し、同じ13枚の別の計算でも、数え直さない。
        let _ = draw_report(&counts, &[0; TILE_MAX], &rem, &mut cache);
        let mut other = rem;
        other[0] -= 1;
        let _ = draw_report(&counts, &[0; TILE_MAX], &other, &mut cache);
        assert_eq!(cache.eval_calls, cache.evals.len());
        assert!(cache.eval_calls <= calls + 1);
    }
}
