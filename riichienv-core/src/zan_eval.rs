//! 三人打ちの役の表 `YakuTable::Zan` のアガリの判定（docs/sanma_zan_rules.md 5章・6章・13章・14章）。
//!
//! 符は数えない。翻数は、役の翻数とドラ（表ドラ・赤・抜いた華牌・裏ドラ）の合計で、場ゾロの2は含めない
//! （ルール表6章の点数表の翻数）。役満は、重ねない（1つ分）。役満の手には、ドラやほかの役の翻数を足さない。
//! 13翻以上は、役満の点数（`ThirteenHan::YakumanPoints`）。
//!
//! 華牌（[`crate::state_3p::wall::is_flower`]）は、アガリの形に使わない。手に華牌があれば、アガリにも
//! テンパイにもならない（ルール表13章）。

use crate::agari::{Mentsu, find_divisions, is_kokushi};
use crate::rule_3p::{SanmaRule, is_red};
use crate::state_3p::wall::{FLOWER_KIND, is_flower};
use crate::types::{Hand, Meld, MeldType, TILE_MAX, standard_next_dora_tile};
use crate::yaku::*;

/// 三連刻。
pub const ID_SANRENKOU: u32 = 52;
/// 三風。
pub const ID_SANPUU: u32 = 53;
/// 小車輪。
pub const ID_SHOUSHARIN: u32 = 54;
/// 大車輪（役満）。
pub const ID_DAISHARIN: u32 = 55;
/// 四連刻子（役満）。
pub const ID_SUURENKOU: u32 = 56;
/// 萬子混一色（役満）。
pub const ID_MANZU_HONITSU: u32 = 57;
/// オープン立直（立直の1翻に加わる1翻）。
pub const ID_OPEN_RIICHI: u32 = 58;
/// 手詰まり放銃（役満の点数を払う）。
pub const ID_TEZUMARI: u32 = 59;
/// 流し（役満）。
pub const ID_NAGASHI_YAKUMAN: u32 = 60;
/// 北（全員の役牌）。
pub const ID_NORTH: u32 = 61;

/// この表の役満の番号か。
pub fn is_zan_yakuman(id: u32) -> bool {
    is_yakuman_id(id)
        || matches!(
            id,
            ID_DAISHARIN | ID_SUURENKOU | ID_MANZU_HONITSU | ID_TEZUMARI | ID_NAGASHI_YAKUMAN
        )
        || id == ID_RENHOU
}

/// 役満の翻数として記録する値。
const YAKUMAN: u32 = 13;

/// アガリの場面（役とドラに要るもの）。
#[derive(Debug, Clone, Default)]
pub struct ZanContext {
    pub tsumo: bool,
    pub riichi: bool,
    pub double_riichi: bool,
    pub open_riichi: bool,
    pub ippatsu: bool,
    pub haitei: bool,
    pub houtei: bool,
    pub rinshan: bool,
    pub chankan: bool,
    pub tenhou: bool,
    pub chiihou: bool,
    pub renhou: bool,
    /// 自風の牌の種類（東27・南28・西29）。
    pub seat_wind: u8,
    /// 場風の牌の種類（東27・南28）。
    pub round_wind: u8,
    /// 表ドラ表示牌（カンの表示牌を含む。牌の番号）。
    pub dora_indicators: Vec<u8>,
    /// 裏ドラ表示牌（槓裏を含む。リーチしていなければ数えない）。
    pub ura_indicators: Vec<u8>,
    /// 抜いた華牌の枚数。
    pub flowers: u8,
}

/// アガリの判定の結果。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ZanWin {
    pub is_win: bool,
    /// 本物の役満（数え役満ではない）か。
    pub yakuman: bool,
    /// 役：（役の番号、翻数）。役満は翻数13。ドラは入れない（`dora` などに別に持つ）。
    pub yaku: Vec<(u32, u32)>,
    /// 表ドラ（カンの表示牌を含む）。華牌が表示牌のときの分を含む。
    pub dora: u32,
    /// 赤。
    pub aka: u32,
    /// 抜いた華牌（1枚につき1）。
    pub flower: u32,
    /// 裏ドラ（槓裏を含む）。リーチのアガリだけ。役満でも数える（チップに使う）。
    pub ura: u32,
    /// 点数表の翻数（役の翻数とドラの合計。役満なら13）。
    pub han: u32,
}

impl ZanWin {
    /// 13翻以上の役満でないアガリ（数え役満。役満の祝儀は付かない）。
    pub fn is_kazoe(&self) -> bool {
        self.is_win && !self.yakuman && self.han >= YAKUMAN
    }
}

/// ドラ表示牌の次の牌の種類（三人打ち）。萬子は1と9が入れ替わり、華牌の次は華牌。
pub fn next_dora_kind(indicator: u8) -> u8 {
    let kind = if is_flower(indicator) {
        FLOWER_KIND
    } else {
        indicator / 4
    };
    match kind {
        0 => 8,
        8 => 0,
        FLOWER_KIND => FLOWER_KIND,
        k => standard_next_dora_tile(k),
    }
}

fn is_honor(k: u8) -> bool {
    k >= 27
}

fn is_terminal(k: u8) -> bool {
    k < 27 && (k.is_multiple_of(9) || k % 9 == 8)
}

fn is_yaochuu(k: u8) -> bool {
    is_honor(k) || is_terminal(k)
}

fn is_dragon(k: u8) -> bool {
    (31..=33).contains(&k)
}

fn is_wind(k: u8) -> bool {
    (27..=30).contains(&k)
}

/// 雀頭で平和にならない牌（役牌）：三元牌、自風、場風、北。
fn is_value_tile(k: u8, ctx: &ZanContext) -> bool {
    is_dragon(k) || k == ctx.seat_wind || k == ctx.round_wind || k == 30
}

/// 計算用の手：牌の種類ごとの枚数。華牌があれば None。
fn closed_counts(tiles: &[u8]) -> Option<Hand> {
    if tiles.iter().any(|&t| is_flower(t)) {
        return None;
    }
    Some(Hand::new(Some(tiles.iter().map(|&t| t / 4).collect())))
}

/// 七対子の形。`four_of_a_kind` なら、同じ牌4枚を対子2つとして数える（設定の項目
/// `chiitoi_four_of_a_kind`）。そうでなければ、7種類の対子。
fn is_chiitoi(hand: &Hand, four_of_a_kind: bool) -> bool {
    let total: u32 = hand.counts.iter().map(|&c| c as u32).sum();
    total == 14
        && hand
            .counts
            .iter()
            .all(|&c| c == 0 || c == 2 || (four_of_a_kind && c == 4))
}

/// 面子1つ（副露を含む）。
#[derive(Debug, Clone, Copy)]
struct Set {
    kind: u8,
    koutsu: bool,
    kan: bool,
    concealed: bool,
}

/// アガリの牌が入る所。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WinPart {
    Head,
    Koutsu,
    /// 順子の、何番目の牌か（0・1・2）。
    Shuntsu(u8),
}

fn suits_of(kinds: &[u8]) -> (Vec<u8>, bool) {
    let mut suits: Vec<u8> = kinds.iter().filter(|&&k| k < 27).map(|&k| k / 9).collect();
    suits.sort();
    suits.dedup();
    (suits, kinds.iter().any(|&k| is_honor(k)))
}

/// 一色の役（混一色・清一色・萬子混一色・字一色）。七対子の形でも使う。
fn add_flush(yaku: &mut Vec<(u32, u32)>, yakuman: &mut Vec<u32>, kinds: &[u8], open: bool) {
    let (suits, honors) = suits_of(kinds);
    if suits.is_empty() {
        yakuman.push(ID_TSUISO);
    } else if suits.len() == 1 {
        if honors {
            if suits[0] == 0 {
                yakuman.push(ID_MANZU_HONITSU);
            } else {
                yaku.push((ID_HONITSU, if open { 2 } else { 3 }));
            }
        } else {
            yaku.push((ID_CHINITSU, if open { 5 } else { 6 }));
        }
    }
}

/// 牌の種類だけで決まる役（断幺九・混老頭・清老頭・緑一色）。
fn add_tile_yaku(yaku: &mut Vec<(u32, u32)>, yakuman: &mut Vec<u32>, kinds: &[u8]) {
    if kinds.iter().all(|&k| k < 27 && !is_terminal(k)) {
        yaku.push((ID_TANYAO, 1));
    }
    if kinds.iter().all(|&k| is_yaochuu(k)) {
        if kinds.iter().all(|&k| is_terminal(k)) {
            yakuman.push(ID_CHINROUTO);
        } else if kinds.iter().any(|&k| is_terminal(k)) {
            yaku.push((ID_HONROUTO, 2));
        }
    }
    // 緑一色：索子の2・3・4・6・8と發だけ（發が入っていなくてもよい。ルール表14章の読み）。
    if kinds
        .iter()
        .all(|&k| matches!(k, 19 | 20 | 21 | 23 | 25 | 32))
    {
        yakuman.push(ID_RYUISOU);
    }
}

/// 場面の役（立直など）。
fn add_situation_yaku(
    yaku: &mut Vec<(u32, u32)>,
    yakuman: &mut Vec<u32>,
    ctx: &ZanContext,
    menzen: bool,
) {
    if ctx.double_riichi {
        yaku.push((ID_DOUBLE_RIICHI, 2));
    } else if ctx.riichi {
        yaku.push((ID_RIICHI, 1));
    }
    if ctx.open_riichi && (ctx.riichi || ctx.double_riichi) {
        yaku.push((ID_OPEN_RIICHI, 1));
    }
    if ctx.ippatsu && (ctx.riichi || ctx.double_riichi) {
        yaku.push((ID_IPPATSU, 1));
    }
    if ctx.tsumo && menzen {
        yaku.push((ID_TSUMO, 1));
    }
    // 海底撈月と嶺上開花は複合しない（規定41条）。嶺上開花を取る。
    if ctx.rinshan {
        yaku.push((ID_RINSHAN, 1));
    } else if ctx.haitei && ctx.tsumo {
        yaku.push((ID_HAITEI, 1));
    }
    if ctx.houtei && !ctx.tsumo {
        yaku.push((ID_HOUTEI, 1));
    }
    if ctx.chankan {
        yaku.push((ID_CHANKAN, 1));
    }
    if ctx.tenhou {
        yakuman.push(ID_TENHO);
    }
    if ctx.chiihou {
        yakuman.push(ID_CHIHO);
    }
    if ctx.renhou {
        yakuman.push(ID_RENHOU);
    }
}

/// 面子の手の役。
fn standard_yaku(
    sets: &[Set],
    head: u8,
    win: (u8, WinPart),
    all_kinds: &[u8],
    ctx: &ZanContext,
    open: bool,
) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut yaku = Vec::new();
    let mut yakuman = Vec::new();
    // 門前かどうかは、副露（暗槓を除く）だけで決まる。ロンで刻子になった牌は、三暗刻の数え方にだけ効く。
    let menzen = !open;
    add_situation_yaku(&mut yaku, &mut yakuman, ctx, menzen);
    add_tile_yaku(&mut yaku, &mut yakuman, all_kinds);
    add_flush(&mut yaku, &mut yakuman, all_kinds, open);

    let koutsu: Vec<&Set> = sets.iter().filter(|s| s.koutsu).collect();
    let shuntsu: Vec<u8> = sets.iter().filter(|s| !s.koutsu).map(|s| s.kind).collect();

    // 役牌（北は全員の役牌。自風と場風が同じなら、2つ数えて合わせて2翻＝連風牌）。
    for s in &koutsu {
        match s.kind {
            31 => yaku.push((ID_HAKU, 1)),
            32 => yaku.push((ID_HATSU, 1)),
            33 => yaku.push((ID_CHUN, 1)),
            30 => yaku.push((ID_NORTH, 1)),
            _ => {}
        }
        if s.kind == ctx.seat_wind {
            yaku.push((ID_JIKAZE, 1));
        }
        if s.kind == ctx.round_wind {
            yaku.push((ID_BAKAZE, 1));
        }
    }

    // 平和：門前、4つが順子、両面待ち、雀頭が役牌でない（ツモ平和あり）。
    if menzen && shuntsu.len() == 4 && !is_value_tile(head, ctx) {
        let ryanmen = match win.1 {
            WinPart::Shuntsu(0) => win.0 % 9 != 6,
            WinPart::Shuntsu(2) => !win.0.is_multiple_of(9),
            _ => false,
        };
        if ryanmen {
            yaku.push((ID_PINFU, 1));
        }
    }

    // 一盃口・二盃口（門前）。
    if menzen {
        let mut sorted = shuntsu.clone();
        sorted.sort();
        let mut pairs = 0;
        let mut i = 0;
        while i + 1 < sorted.len() {
            if sorted[i] == sorted[i + 1] {
                pairs += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        if pairs >= 2 {
            yaku.push((ID_RYANPEIKO, 3));
        } else if pairs == 1 {
            yaku.push((ID_IPEIKO, 1));
        }
    }

    // 対々和・三暗刻・四暗刻・三槓子・四槓子。
    if koutsu.len() == 4 {
        yaku.push((ID_TOITOI, 2));
    }
    let concealed_koutsu = koutsu.iter().filter(|s| s.concealed).count();
    if concealed_koutsu == 4 {
        yakuman.push(ID_SUANKO);
    } else if concealed_koutsu == 3 {
        yaku.push((ID_SANANKOU, 2));
    }
    let kans = sets.iter().filter(|s| s.kan).count();
    if kans == 4 {
        yakuman.push(ID_SUKANTSU);
    } else if kans == 3 {
        yaku.push((ID_SANKANTSU, 2));
    }

    // 三連刻・四連刻子（同じ種類の数牌の、続いた刻子。槓子も数える。ルール表14章の読み）。
    let mut nums: Vec<u8> = koutsu
        .iter()
        .filter(|s| s.kind < 27)
        .map(|s| s.kind)
        .collect();
    nums.sort();
    let mut best_run = 1;
    let mut run = 1;
    for w in nums.windows(2) {
        if w[1] == w[0] + 1 && w[1] / 9 == w[0] / 9 {
            run += 1;
            best_run = best_run.max(run);
        } else {
            run = 1;
        }
    }
    if nums.len() >= 3 {
        if best_run >= 4 {
            yakuman.push(ID_SUURENKOU);
        } else if best_run == 3 {
            yaku.push((ID_SANRENKOU, 2));
        }
    }

    // 三元牌：小三元・大三元。
    let dragon_koutsu = koutsu.iter().filter(|s| is_dragon(s.kind)).count();
    if dragon_koutsu == 3 {
        yakuman.push(ID_DAISANGEN);
    } else if dragon_koutsu == 2 && is_dragon(head) {
        yaku.push((ID_SHOSANGEN, 2));
    }

    // 風牌（東・南・西・北）：三風・小四喜・大四喜。
    let wind_koutsu = koutsu.iter().filter(|s| is_wind(s.kind)).count();
    if wind_koutsu == 4 {
        yakuman.push(ID_DAISUUSHI);
    } else if wind_koutsu == 3 && is_wind(head) {
        yakuman.push(ID_SHOUSUUSHI);
    } else if wind_koutsu == 3 {
        yaku.push((ID_SANPUU, 2));
    }

    // 一気通貫。
    for suit in 0..3u8 {
        let b = suit * 9;
        if shuntsu.contains(&b) && shuntsu.contains(&(b + 3)) && shuntsu.contains(&(b + 6)) {
            yaku.push((ID_ITTSU, if open { 1 } else { 2 }));
            break;
        }
    }

    // 全帯幺九・純全帯幺九（最低1組の順子）。
    if !shuntsu.is_empty() {
        let set_has_yaochuu = |s: &Set| {
            if s.koutsu {
                is_yaochuu(s.kind)
            } else {
                is_terminal(s.kind) || is_terminal(s.kind + 2)
            }
        };
        if sets.iter().all(set_has_yaochuu) && is_yaochuu(head) {
            let honors = all_kinds.iter().any(|&k| is_honor(k));
            if honors {
                yaku.push((ID_CHANTA, if open { 1 } else { 2 }));
            } else {
                yaku.push((ID_JUNCHAN, if open { 2 } else { 3 }));
            }
        }
    }

    // 九蓮宝燈：門前清一色、1112345678999 と1枚。
    if menzen && sets.iter().all(|s| !s.kan) {
        let (suits, honors) = suits_of(all_kinds);
        if suits.len() == 1 && !honors {
            let b = suits[0] * 9;
            let mut counts = [0u8; 9];
            for &k in all_kinds {
                counts[(k - b) as usize] += 1;
            }
            let need = [3, 1, 1, 1, 1, 1, 1, 1, 3];
            if counts.iter().zip(need).all(|(&c, n)| c >= n) {
                yakuman.push(ID_CHUUREN);
            }
        }
    }

    (yaku, yakuman)
}

/// 七対子の形の役。
fn chiitoi_yaku(all_kinds: &[u8], ctx: &ZanContext) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut yaku = Vec::new();
    let mut yakuman = Vec::new();
    add_situation_yaku(&mut yaku, &mut yakuman, ctx, true);
    add_tile_yaku(&mut yaku, &mut yakuman, all_kinds);
    let (suits, honors) = suits_of(all_kinds);
    if suits.len() == 1 && !honors {
        // 大車輪：1種類の数牌だけの七対子（役満。清一色・七対子は付かない）。
        yakuman.push(ID_DAISHARIN);
    } else if suits.len() == 1 && honors && suits[0] != 0 {
        // 小車輪：1種類の数牌と字牌の七対子（6翻。七対子・混一色は付かない）。
        yaku.push((ID_SHOUSHARIN, 6));
    } else {
        yaku.push((ID_CHITOITSU, 2));
        add_flush(&mut yaku, &mut yakuman, all_kinds, false);
    }
    (yaku, yakuman)
}

fn dora_counts(all_tiles: &[u8], ctx: &ZanContext, rule: &SanmaRule) -> (u32, u32, u32, u32) {
    let count_kind = |kind: u8| -> u32 {
        if kind == FLOWER_KIND {
            ctx.flowers as u32
        } else {
            all_tiles.iter().filter(|&&t| t / 4 == kind).count() as u32
        }
    };
    let dora: u32 = ctx
        .dora_indicators
        .iter()
        .map(|&i| count_kind(next_dora_kind(i)))
        .sum();
    let aka = all_tiles
        .iter()
        .filter(|&&t| is_red(t, rule.red_fives))
        .count() as u32;
    let flower = ctx.flowers as u32;
    let ura = if ctx.riichi || ctx.double_riichi {
        ctx.ura_indicators
            .iter()
            .map(|&i| count_kind(next_dora_kind(i)))
            .sum()
    } else {
        0
    };
    (dora, aka, flower, ura)
}

fn finish(yaku: Vec<(u32, u32)>, yakuman: Vec<u32>, dora: (u32, u32, u32, u32)) -> ZanWin {
    let (d, a, f, u) = dora;
    if !yakuman.is_empty() {
        let mut ids = yakuman;
        ids.sort();
        ids.dedup();
        return ZanWin {
            is_win: true,
            yakuman: true,
            yaku: ids.into_iter().map(|id| (id, YAKUMAN)).collect(),
            dora: d,
            aka: a,
            flower: f,
            ura: u,
            han: YAKUMAN,
        };
    }
    let yaku_han: u32 = yaku.iter().map(|&(_, h)| h).sum();
    if yaku_han == 0 {
        return ZanWin::default();
    }
    ZanWin {
        is_win: true,
        yakuman: false,
        yaku,
        dora: d,
        aka: a,
        flower: f,
        ura: u,
        han: (yaku_han + d + a + f + u).min(YAKUMAN),
    }
}

fn better(a: &ZanWin, b: &ZanWin) -> bool {
    (a.is_win, a.yakuman, a.han) > (b.is_win, b.yakuman, b.han)
}

/// アガリの判定。`hand` はアガリ牌を除いた手牌（牌の番号）、`melds` は副露（牌の番号）。
/// アガリの形で、役が1つ以上あれば `is_win`。いくつかの取り方があれば、いちばん高いもの（高点法）。
pub fn evaluate(
    hand: &[u8],
    melds: &[Meld],
    win_tile: u8,
    ctx: &ZanContext,
    rule: &SanmaRule,
) -> ZanWin {
    if is_flower(win_tile) {
        return ZanWin::default();
    }
    let mut closed_tiles = hand.to_vec();
    closed_tiles.push(win_tile);
    let Some(closed) = closed_counts(&closed_tiles) else {
        return ZanWin::default();
    };
    let mut all_tiles = closed_tiles.clone();
    for m in melds {
        all_tiles.extend(&m.tiles);
    }
    let all_kinds: Vec<u8> = all_tiles.iter().map(|&t| t / 4).collect();
    let dora = dora_counts(&all_tiles, ctx, rule);
    let w = win_tile / 4;
    let mut best = ZanWin::default();

    if melds.is_empty()
        && is_kokushi(&closed)
        && closed.counts.iter().map(|&c| c as u32).sum::<u32>() == 14
    {
        let mut yaku = Vec::new();
        let mut yakuman = vec![ID_KOKUSHI];
        add_situation_yaku(&mut yaku, &mut yakuman, ctx, true);
        let r = finish(yaku, yakuman, dora);
        if better(&r, &best) {
            best = r;
        }
    }
    if melds.is_empty() && is_chiitoi(&closed, rule.chiitoi_four_of_a_kind) {
        let (yaku, yakuman) = chiitoi_yaku(&all_kinds, ctx);
        let r = finish(yaku, yakuman, dora);
        if better(&r, &best) {
            best = r;
        }
    }

    let meld_sets: Vec<Set> = melds
        .iter()
        .map(|m| Set {
            kind: m.tiles[0] / 4,
            koutsu: m.meld_type != MeldType::Chi,
            kan: matches!(
                m.meld_type,
                MeldType::Daiminkan | MeldType::Ankan | MeldType::Kakan
            ),
            concealed: m.meld_type == MeldType::Ankan,
        })
        .collect();
    let open = melds.iter().any(|m| m.meld_type != MeldType::Ankan);
    let need = 4 - melds.len();
    for div in find_divisions(&closed) {
        if div.body.len() != need {
            continue;
        }
        // アガリ牌が入る所を、すべて試す。
        let mut parts: Vec<(usize, WinPart)> = Vec::new();
        if div.head == w {
            parts.push((usize::MAX, WinPart::Head));
        }
        for (i, m) in div.body.iter().enumerate() {
            match *m {
                Mentsu::Koutsu(k) if k == w => parts.push((i, WinPart::Koutsu)),
                Mentsu::Shuntsu(s) if (s..s + 3).contains(&w) => {
                    parts.push((i, WinPart::Shuntsu(w - s)))
                }
                _ => {}
            }
        }
        for &(idx, part) in &parts {
            let mut sets = meld_sets.clone();
            for (i, m) in div.body.iter().enumerate() {
                let (kind, koutsu) = match *m {
                    Mentsu::Koutsu(k) => (k, true),
                    Mentsu::Shuntsu(s) => (s, false),
                };
                // ロンでアガリ牌が入った刻子は、明刻。
                let concealed = !(koutsu && i == idx && part == WinPart::Koutsu && !ctx.tsumo);
                sets.push(Set {
                    kind,
                    koutsu,
                    kan: false,
                    concealed,
                });
            }
            let win_kind = match part {
                WinPart::Shuntsu(_) => div.body[idx].shuntsu_start(),
                _ => w,
            };
            let (yaku, yakuman) =
                standard_yaku(&sets, div.head, (win_kind, part), &all_kinds, ctx, open);
            let r = finish(yaku, yakuman, dora);
            if better(&r, &best) {
                best = r;
            }
        }
    }
    best
}

trait ShuntsuStart {
    fn shuntsu_start(&self) -> u8;
}

impl ShuntsuStart for Mentsu {
    fn shuntsu_start(&self) -> u8 {
        match *self {
            Mentsu::Shuntsu(s) => s,
            Mentsu::Koutsu(k) => k,
        }
    }
}

/// 待ちの牌の種類（テンパイの形）。役は問わない（形式テンパイ）。手に華牌があれば、テンパイでない。
/// アガリ牌を、自分の手牌と自分の副露だけで4枚使い切っている種類は、待ちに入れない（ルール表7章・13章）。
pub fn waits(hand: &[u8], melds: &[Meld], rule: &SanmaRule) -> Vec<u8> {
    let Some(base) = closed_counts(hand) else {
        return Vec::new();
    };
    let mut own = base.counts;
    for m in melds {
        for &t in &m.tiles {
            own[(t / 4) as usize] += 1;
        }
    }
    let need = 4 - melds.len();
    let mut out = Vec::new();
    for k in 0..TILE_MAX as u8 {
        if (1..=7).contains(&k) || own[k as usize] >= 4 {
            continue;
        }
        let mut h = base.clone();
        h.add(k);
        let shape = (melds.is_empty()
            && is_kokushi(&h)
            && h.counts.iter().map(|&c| c as u32).sum::<u32>() == 14)
            || (melds.is_empty() && is_chiitoi(&h, rule.chiitoi_four_of_a_kind))
            || find_divisions(&h).iter().any(|d| d.body.len() == need);
        if shape {
            out.push(k);
        }
    }
    out
}

/// 点数表の払い：（ロンの払い、ツモの子の払い、ツモの親の払い）。親のツモは、子2人が同じ額を払う。
pub fn table_points(rule: &SanmaRule, han: u32, dealer: bool) -> (i32, i32, i32) {
    let row = rule.points_table[(han.clamp(1, 13) - 1) as usize];
    if dealer {
        (row[0], row[1], row[1])
    } else {
        (row[2], row[3], row[4])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_hand_internal;

    fn rule() -> SanmaRule {
        SanmaRule::default_zan()
    }

    /// 手牌（文字）。アガリ牌は最後の1枚。
    fn tiles(text: &str) -> (Vec<u8>, u8) {
        let (mut t, _) = parse_hand_internal(text).unwrap();
        let win = t.pop().unwrap();
        (t, win)
    }

    fn ctx() -> ZanContext {
        ZanContext {
            seat_wind: 28,
            round_wind: 27,
            dora_indicators: vec![],
            ..Default::default()
        }
    }

    fn eval(text: &str, c: &ZanContext) -> ZanWin {
        let (h, w) = tiles(text);
        evaluate(&h, &[], w, c, &rule())
    }

    fn ids(r: &ZanWin) -> Vec<u32> {
        let mut v: Vec<u32> = r.yaku.iter().map(|&(id, _)| id).collect();
        v.sort();
        v
    }

    fn pon(text: &str) -> Meld {
        let (t, _) = parse_hand_internal(text).unwrap();
        Meld::new(MeldType::Pon, t, true, 1, None)
    }

    #[test]
    fn no_yaku_is_not_a_win_and_riichi_makes_it_one() {
        // 234p 567p 678s 99s 111m（ロン、門前）：役がない。
        assert!(!eval("234p567p678s99s11m1m", &ctx()).is_win);
        let mut c = ctx();
        c.riichi = true;
        let r = eval("234p567p678s99s11m1m", &c);
        assert!(r.is_win);
        assert_eq!(ids(&r), vec![ID_RIICHI]);
    }

    #[test]
    fn chiitoitsu_counts_four_of_a_kind_as_two_pairs() {
        let r = eval("1111p2233s44s55s6p6p", &ctx());
        assert!(r.is_win);
        assert!(ids(&r).contains(&ID_CHITOITSU));
        // 4枚使いを認めない設定では、七対子にならない。
        let no = SanmaRule {
            chiitoi_four_of_a_kind: false,
            ..rule()
        };
        let (h, w) = tiles("1111p2233s44s55s6p6p");
        assert!(!evaluate(&h, &[], w, &ctx(), &no).is_win);
        // 7種類の対子は、4枚使いを認めない設定でも七対子（監査の指摘）。
        let (h, w) = tiles("1133p5577s99s1122z");
        let r = evaluate(&h, &[], w, &ctx(), &no);
        assert!(r.is_win);
        assert!(ids(&r).contains(&ID_CHITOITSU));
        let (h, _) = tiles("1133p5577s99s112z1z");
        assert_eq!(waits(&h, &[], &no), vec![28]);
    }

    #[test]
    fn ron_completing_a_triplet_keeps_the_hand_closed() {
        // 監査の指摘：ロンで刻子になっても、門前のまま（一盃口・混一色・一気通貫・全帯幺九の翻数）。
        // 南家・東場。223344p 678s 99m 11z + 1z ロン：一盃口1 + 場風1 = 2。
        let r = eval("223344p678s99m11z1z", &ctx());
        assert!(r.is_win);
        assert!(ids(&r).contains(&ID_IPEIKO));
        assert_eq!(r.han, 2);
        // 123456789p 99p 11z + 1z ロン：混一色3 + 一気通貫2 + 場風1 = 6（赤の5pは1）。
        let r = eval("123456789p99p11z1z", &ctx());
        assert!(r.yaku.contains(&(ID_HONITSU, 3)));
        assert!(r.yaku.contains(&(ID_ITTSU, 2)));
        // ロンで刻子になった牌は、三暗刻には数えない（明刻）ことは変わらない。
    }

    #[test]
    fn small_and_big_wheels_replace_chiitoitsu_and_flush() {
        // 小車輪：1種類の数牌と字牌の七対子（6翻。七対子・混一色は付かない）。
        let r = eval("1133557799p11z22z", &ctx());
        assert_eq!(ids(&r), vec![ID_SHOUSHARIN]);
        assert_eq!(r.han, 6 + r.aka);
        // 大車輪：数牌1種類だけ（役満）。
        let r = eval("11223344556677s", &ctx());
        assert!(r.yakuman && ids(&r).contains(&ID_DAISHARIN));
        // 萬子と字牌の七対子は萬子混一色（役満）。
        let r = eval("1199m11223344z55z", &ctx());
        assert!(r.yakuman && ids(&r).contains(&ID_MANZU_HONITSU));
    }

    #[test]
    fn north_is_a_value_tile_for_everyone_and_blocks_pinfu() {
        let r = eval("234p567p234s444z1m1m", &ctx());
        assert!(ids(&r).contains(&ID_NORTH));
        // 北の雀頭は平和にならない。
        let mut c = ctx();
        c.tsumo = true;
        let r = eval("234p567p678s23s44z1s", &c);
        assert!(!ids(&r).contains(&ID_PINFU));
        let r = eval("234p567p678s23s99m1s", &c);
        assert!(ids(&r).contains(&ID_PINFU), "{:?}", r);
    }

    #[test]
    fn double_wind_is_two_han_and_shousangen_adds_the_dragons() {
        let mut c = ctx();
        c.seat_wind = 27;
        let r = eval("111z234p567p99s11m1m", &c);
        let han: u32 = r
            .yaku
            .iter()
            .filter(|&&(id, _)| id == ID_JIKAZE || id == ID_BAKAZE)
            .map(|&(_, h)| h)
            .sum();
        assert_eq!(han, 2);
        // 小三元 2 ＋ 白・發の役牌 2 ＝ 4。
        let r = eval("555z666z77z234p99s9s", &ctx());
        let han: u32 = r.yaku.iter().map(|&(_, h)| h).sum();
        assert!(ids(&r).contains(&ID_SHOSANGEN));
        assert_eq!(han, 2 + 2); // 小三元・白・發（筒子と索子があるので、混一色ではない）
    }

    #[test]
    fn sanrenkou_and_suurenkou_count_kans() {
        let r = eval("222p333p444p99s11m1m", &ctx());
        assert!(ids(&r).contains(&ID_SANRENKOU));
        let r = eval("222p333p444p555p9p9p", &ctx());
        assert!(r.yakuman && ids(&r).contains(&ID_SUURENKOU));
    }

    #[test]
    fn open_hand_reductions_and_double_riichi_does_not_add_riichi() {
        let melds = vec![pon("555z")];
        let (h, w) = tiles("123p456p789p1p1p");
        let r = evaluate(&h, &melds, w, &ctx(), &rule());
        let han = |id| r.yaku.iter().find(|&&(i, _)| i == id).map(|&(_, h)| h);
        assert_eq!(han(ID_ITTSU), Some(1));
        assert_eq!(han(ID_HONITSU), Some(2));
        let mut c = ctx();
        c.double_riichi = true;
        c.riichi = true;
        c.open_riichi = true;
        let r = eval("234p567p234s99s11m1m", &c);
        assert!(ids(&r).contains(&ID_DOUBLE_RIICHI) && !ids(&r).contains(&ID_RIICHI));
        assert!(ids(&r).contains(&ID_OPEN_RIICHI));
    }

    #[test]
    fn dora_red_flowers_and_flower_indicators() {
        let mut c = ctx();
        c.riichi = true;
        c.flowers = 2;
        // 表示牌が華牌：抜いた華牌1枚あたり1つ増える。表示牌が4萬はない（三人打ち）。1萬の次は9萬。
        c.dora_indicators = vec![136, 0];
        c.ura_indicators = vec![137];
        let r = eval("234p567p234s99m11m1m", &c);
        // 表：華牌2枚＋9萬2枚＝4。赤：5筒1枚（ザンルールは5筒・5索のすべて）。抜いた華牌2。裏：華牌2枚＝2。
        assert_eq!((r.dora, r.aka, r.flower, r.ura), (2 + 2, 1, 2, 2));
        assert_eq!(r.han, 1 + 4 + 1 + 2 + 2);
        // リーチしていなければ、裏ドラは数えない。
        c.riichi = false;
        c.tsumo = true;
        let r = eval("234p567p234s99m11m1m", &c);
        assert_eq!(r.ura, 0);
    }

    #[test]
    fn yakuman_do_not_stack_and_ignore_dora() {
        let mut c = ctx();
        c.tsumo = true;
        c.dora_indicators = vec![124];
        // 大三元と字一色。
        let r = eval("555z666z777z111z2z2z", &c);
        assert!(r.yakuman);
        assert_eq!(r.han, 13);
        assert!(ids(&r).contains(&ID_DAISANGEN) && ids(&r).contains(&ID_TSUISO));
        // 13翻以上の役満でない手は、数え役満（役満の点数、祝儀なし）。
        let mut c = ctx();
        c.riichi = true;
        c.tsumo = true;
        c.flowers = 4;
        c.dora_indicators = vec![136, 136];
        let r = eval("234p567p234s99s11m1m", &c);
        assert!(!r.yakuman && r.han == 13 && r.is_kazoe());
    }

    #[test]
    fn haitei_and_rinshan_do_not_combine() {
        let mut c = ctx();
        c.tsumo = true;
        c.haitei = true;
        c.rinshan = true;
        let r = eval("234p567p234s99s11m1m", &c);
        assert!(ids(&r).contains(&ID_RINSHAN) && !ids(&r).contains(&ID_HAITEI));
    }

    #[test]
    fn a_flower_in_hand_never_wins_or_waits() {
        let (mut h, w) = tiles("234p567p234s99s11m1m");
        h[0] = 136;
        assert!(!evaluate(&h, &[], w, &ctx(), &rule()).is_win);
        assert!(waits(&h, &[], &rule()).is_empty());
    }

    #[test]
    fn a_wait_used_up_by_the_own_hand_and_melds_is_not_tenpai() {
        // 自分でポンしている牌の単騎待ち（ルール表7章・13章）：5筒をポンし、5筒の単騎。
        let melds = vec![pon("555p")];
        let (h, _) = parse_hand_internal("234s678s111m5p").unwrap();
        let w = waits(&h, &melds, &rule());
        assert!(!w.contains(&(13)), "{:?}", w);
        // 4枚見えていても、自分だけで使い切っていなければテンパイ（ここでは形の判定だけ）。
        let (h, _) = parse_hand_internal("234s678s111m99m13p").unwrap();
        assert_eq!(waits(&h, &[], &rule()), vec![10]);
    }

    #[test]
    fn points_table_rows() {
        let r = rule();
        assert_eq!(table_points(&r, 1, false), (1000, 1000, 1000));
        assert_eq!(table_points(&r, 3, false), (4000, 1000, 3000));
        assert_eq!(table_points(&r, 5, true), (12000, 6000, 6000));
        assert_eq!(table_points(&r, 9, false), (16000, 6000, 10000));
        assert_eq!(table_points(&r, 20, true), (48000, 24000, 24000));
    }
}
