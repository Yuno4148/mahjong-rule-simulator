//! 手の状態の計算。
//!
//! 「手の状態」は、切る候補・鳴きの候補・見送り・カンの候補で共通に使う、
//! 3n+1枚の手（切った後・鳴いて切った後・見送った今の手・カンした後の手）の状態である。
//! 中身は次のとおり。
//!
//! - 手の形（一般手・七対子・国士無双）：向聴数、テンパイ、受け入れ（牌の種類ごとの残り枚数）、
//!   受け入れの種類数、受け入れの合計枚数
//! - ドラの枚数（表示牌によるドラの牌と赤5を合わせた、牌の枚数）
//! - リーチ可能
//! - 役のつくアガリ牌（ロンとツモ）：牌の種類ごとの残り枚数、その種類数、合計枚数
//!
//! ここでは正規化しない生の値を出す。正規化はトークンにするときに行う。

use crate::hand_evaluator::HandEvaluator;
use crate::rule::GameRule;
use crate::shanten::{calc_chitoi, calc_kokushi, calc_normal};
use crate::types::{Conditions, Meld, TILE_MAX, Wind, is_red_five, standard_next_dora_tile};

/// 1つの手の形についての、向聴数と受け入れ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeState {
    /// 向聴数。その形になりえない手（副露のある手の七対子・国士無双）では None。
    pub shanten: Option<u8>,
    /// 受け入れ。向聴数が進む牌の種類のところに、その牌の残り枚数を入れる。
    pub ukeire: [u8; TILE_MAX],
}

impl ShapeState {
    fn impossible() -> Self {
        Self {
            shanten: None,
            ukeire: [0; TILE_MAX],
        }
    }

    /// テンパイしているか（向聴数が0か）。
    pub fn is_tenpai(&self) -> bool {
        self.shanten == Some(0)
    }

    /// 受け入れの種類数（残り枚数が1枚以上の牌の種類の数）。
    pub fn ukeire_kinds(&self) -> u8 {
        count_kinds(&self.ukeire)
    }

    /// 受け入れの合計枚数。
    pub fn ukeire_total(&self) -> u8 {
        sum_tiles(&self.ukeire)
    }
}

/// 手の状態。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandState {
    /// 一般手（4面子1雀頭）の形。
    pub general: ShapeState,
    /// 七対子の形。
    pub chiitoitsu: ShapeState,
    /// 国士無双の形。
    pub kokushi: ShapeState,
    /// 手牌と副露のうち、ドラである牌の枚数。表示牌によるドラの牌と赤5を合わせて、牌の枚数で
    /// 数える。1枚の牌は、何重にドラであっても1枚と数える（表示牌2枚が同じ牌を指していても、
    /// 赤5が表示牌によるドラでもあっても1枚）。
    pub dora_count: u8,
    /// この手でリーチできるか。
    pub riichi_possible: bool,
    /// 役のつくアガリ牌（ロン）。今の状態でその牌でロンしたときに役がつく牌の種類のところに、
    /// その牌の残り枚数を入れる。
    pub yaku_win_ron: [u8; TILE_MAX],
    /// 役のつくアガリ牌（ツモ）。今の状態でその牌でツモでアガったときに役がつく牌の種類のところに、
    /// その牌の残り枚数を入れる。
    pub yaku_win_tsumo: [u8; TILE_MAX],
}

impl HandState {
    /// 役のつくアガリ牌（ロン）の種類数。
    pub fn yaku_win_ron_kinds(&self) -> u8 {
        count_kinds(&self.yaku_win_ron)
    }

    /// 役のつくアガリ牌（ロン）の合計枚数。
    pub fn yaku_win_ron_total(&self) -> u8 {
        sum_tiles(&self.yaku_win_ron)
    }

    /// 役のつくアガリ牌（ツモ）の種類数。
    pub fn yaku_win_tsumo_kinds(&self) -> u8 {
        count_kinds(&self.yaku_win_tsumo)
    }

    /// 役のつくアガリ牌（ツモ）の合計枚数。
    pub fn yaku_win_tsumo_total(&self) -> u8 {
        sum_tiles(&self.yaku_win_tsumo)
    }
}

/// 手の状態を計算するための、局面の情報。プレイヤーから見えるものだけを渡す。
#[derive(Debug, Clone)]
pub struct HandStateContext<'a> {
    pub rule: &'a GameRule,
    pub seat_wind: Wind,
    pub round_wind: Wind,
    /// ドラ表示牌（136種の牌の番号）。
    pub dora_indicators: &'a [u8],
    /// 牌の種類ごとに、自分から見えている枚数。自分の手牌・全員の捨て牌・全員の副露・
    /// ドラ表示牌を、鳴かれた牌を二重に数えずに数えたもの（[`seen_counts`] で作る）。
    pub seen_counts: &'a [u8; TILE_MAX],
    /// 自分がリーチしているか。役のつくアガリ牌の計算で、リーチの役を付けるために使う。
    pub riichi: bool,
    /// 自分がダブルリーチしているか。
    pub double_riichi: bool,
    /// 手の形以外のリーチの条件（まだリーチしていない・持ち点が足りる・
    /// ルールで決まる残りの牌山の枚数がある）を満たしているか。
    pub riichi_conditions_met: bool,
}

/// 自分から見えている牌を、牌の種類ごとに数える。
///
/// `hand` は自分の手牌、`discards` は全員の捨て牌、`melds` は全員の副露、
/// `dora_indicators` はドラ表示牌（いずれも136種の牌の番号）。
///
/// 鳴かれた牌は、捨てた人の捨て牌（鳴かれても捨て牌の列から消えない）と、鳴いた人の副露の
/// 両方に出てくる。二重に数えないよう、副露の側では鳴かれた牌を1枚引く。
/// 牌の番号で重なりを見分けることはしない（mjai の牌譜では、同じ種類の牌が同じ番号になるため）。
pub fn seen_counts<'a, H, D, M, I>(
    hand: H,
    discards: D,
    melds: M,
    dora_indicators: I,
) -> [u8; TILE_MAX]
where
    H: IntoIterator<Item = u8>,
    D: IntoIterator<Item = u8>,
    M: IntoIterator<Item = &'a Meld>,
    I: IntoIterator<Item = u8>,
{
    let mut counts = [0u8; TILE_MAX];
    let mut add = |t: u8| {
        let kind = (t / 4) as usize;
        if kind < TILE_MAX {
            counts[kind] += 1;
        }
    };
    hand.into_iter().for_each(&mut add);
    discards.into_iter().for_each(&mut add);
    dora_indicators.into_iter().for_each(&mut add);
    let mut called = [0u8; TILE_MAX];
    for meld in melds {
        meld.tiles.iter().copied().for_each(&mut add);
        if let Some(t) = meld.called_tile {
            let kind = (t / 4) as usize;
            if kind < TILE_MAX {
                called[kind] += 1;
            }
        }
    }
    for t in 0..TILE_MAX {
        counts[t] = counts[t].saturating_sub(called[t]).min(4);
    }
    counts
}

/// 3n+1枚の手の、手の状態を計算する。
///
/// `hand` は手牌（136種の牌の番号）、`melds` はその手の副露。
pub fn compute_hand_state(hand: &[u8], melds: &[Meld], ctx: &HandStateContext) -> HandState {
    assert!(
        hand.len() % 3 == 1,
        "手の状態は3n+1枚の手で計算する（{}枚が渡された）",
        hand.len()
    );

    let hand_counts = tile_counts(hand.iter().copied());
    let meld_counts = tile_counts(melds.iter().flat_map(|m| m.tiles.iter().copied()));

    let remaining = remaining_counts(&hand_counts, &meld_counts, ctx.seen_counts);

    // 一般手
    let len_div3 = (hand.len() / 3) as u8;
    let general = shape_state(&hand_counts, &remaining, |c| calc_normal(c, len_div3));

    // 七対子・国士無双は、副露のない13枚の手でだけなりうる。
    let closed_13 = melds.is_empty() && hand.len() == 13;
    let (chiitoitsu, kokushi) = if closed_13 {
        (
            shape_state(&hand_counts, &remaining, calc_chitoi),
            shape_state(&hand_counts, &remaining, calc_kokushi),
        )
    } else {
        (ShapeState::impossible(), ShapeState::impossible())
    };

    // ドラの枚数：ドラである牌を、1枚ずつ数える。
    let mut is_dora_kind = [false; TILE_MAX];
    for &indicator in ctx.dora_indicators {
        is_dora_kind[standard_next_dora_tile(indicator / 4) as usize] = true;
    }
    let dora_count = hand
        .iter()
        .chain(melds.iter().flat_map(|m| m.tiles.iter()))
        .filter(|&&t| is_dora_kind[(t / 4) as usize] || is_red_five(t, ctx.rule.aka_dora))
        .count() as u8;

    let evaluator = HandEvaluator::new(hand.to_vec(), melds.to_vec());

    // リーチ可能：手の形以外の条件を満たし、門前（暗槓は門前のまま）で、テンパイしている。
    let menzen = melds.iter().all(|m| !m.opened);
    let riichi_possible = ctx.riichi_conditions_met && menzen && evaluator.is_tenpai();

    // 役のつくアガリ牌：アガリ牌ごとに、ロンとツモのそれぞれで、ルールどおりに役がつくかを
    // 本体の和了の計算で確かめる。偶然の役（一発・海底・河底・嶺上・槍槓・天和など）は、
    // 今の状態に含まれないため付けない。
    //
    // 後付けなし（GameRule::atozuke が false）のルールには未対応。本体は、鳴いた手は待ちの
    // すべてに役がなければアガれないとするが、ここでは待ちごとに役の有無だけを見る。
    // 今のプリセットはすべて後付けありなので直していない。後付けなしのプリセットを足すときに直す。
    let mut yaku_win_ron = [0u8; TILE_MAX];
    let mut yaku_win_tsumo = [0u8; TILE_MAX];
    for wait in evaluator.get_waits_u8() {
        let w = wait as usize;
        for tsumo in [false, true] {
            let cond = Conditions {
                tsumo,
                riichi: ctx.riichi,
                double_riichi: ctx.double_riichi,
                player_wind: ctx.seat_wind,
                round_wind: ctx.round_wind,
                ..Default::default()
            };
            let result = evaluator.calc_with_rule(wait * 4, vec![], vec![], Some(cond), ctx.rule);
            if result.is_win {
                if tsumo {
                    yaku_win_tsumo[w] = remaining[w];
                } else {
                    yaku_win_ron[w] = remaining[w];
                }
            }
        }
    }

    HandState {
        general,
        chiitoitsu,
        kokushi,
        dora_count,
        riichi_possible,
        yaku_win_ron,
        yaku_win_tsumo,
    }
}

/// 1つの手の形について、向聴数と受け入れを出す。`shanten_of` はその形の向聴数の計算。
fn shape_state<F>(counts: &[u8; TILE_MAX], remaining: &[u8; TILE_MAX], shanten_of: F) -> ShapeState
where
    F: Fn(&[u8; TILE_MAX]) -> i8,
{
    let shanten = shanten_of(counts);
    let mut ukeire = [0u8; TILE_MAX];
    for t in 0..TILE_MAX {
        // 手の中に4枚あれば、その牌は引けない。
        if counts[t] >= 4 {
            continue;
        }
        let mut next = *counts;
        next[t] += 1;
        if shanten_of(&next) < shanten {
            ukeire[t] = remaining[t];
        }
    }
    ShapeState {
        shanten: Some(shanten.max(0) as u8),
        ukeire,
    }
}

/// 残り枚数：4枚から、見えている枚数を引いたもの。見えている枚数には、自分の手牌と
/// 副露も含める（渡された見えている枚数に含まれていなくても、少なくともその分は引く）。
pub fn remaining_counts(
    hand_counts: &[u8; TILE_MAX],
    meld_counts: &[u8; TILE_MAX],
    seen: &[u8; TILE_MAX],
) -> [u8; TILE_MAX] {
    let mut remaining = [0u8; TILE_MAX];
    for t in 0..TILE_MAX {
        let own = hand_counts[t] + meld_counts[t];
        remaining[t] = 4u8.saturating_sub(seen[t].max(own));
    }
    remaining
}

/// 牌（136種の番号）を、牌の種類ごとに数える。
pub fn tile_counts<I: IntoIterator<Item = u8>>(tiles: I) -> [u8; TILE_MAX] {
    let mut counts = [0u8; TILE_MAX];
    for t in tiles {
        let idx = (t / 4) as usize;
        if idx < TILE_MAX {
            counts[idx] += 1;
        }
    }
    counts
}

fn count_kinds(tiles: &[u8; TILE_MAX]) -> u8 {
    tiles.iter().filter(|&&n| n > 0).count() as u8
}

fn sum_tiles(tiles: &[u8; TILE_MAX]) -> u8 {
    tiles.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{parse_hand_internal, parse_tile};

    /// 牌の種類の番号（"1m" → 0）。
    fn kind(text: &str) -> usize {
        (parse_tile(text).unwrap() / 4) as usize
    }

    /// 手牌と副露を文字列から作る。
    fn parse(text: &str) -> (Vec<u8>, Vec<Meld>) {
        parse_hand_internal(text).unwrap()
    }

    /// 手牌と副露だけが見えている（ほかに見えている牌がない）ときの見えている枚数。
    fn own_seen(hand: &[u8], melds: &[Meld]) -> [u8; TILE_MAX] {
        seen_counts(hand.iter().copied(), [], melds, [])
    }

    fn context<'a>(
        rule: &'a GameRule,
        seen: &'a [u8; TILE_MAX],
        dora_indicators: &'a [u8],
    ) -> HandStateContext<'a> {
        HandStateContext {
            rule,
            seat_wind: Wind::South,
            round_wind: Wind::East,
            dora_indicators,
            seen_counts: seen,
            riichi: false,
            double_riichi: false,
            riichi_conditions_met: true,
        }
    }

    /// 指定した牌の種類だけに値が入っているかを確かめる。
    fn assert_only(tiles: &[u8; TILE_MAX], expected: &[(&str, u8)]) {
        let mut want = [0u8; TILE_MAX];
        for &(t, n) in expected {
            want[kind(t)] = n;
        }
        assert_eq!(tiles, &want);
    }

    #[test]
    fn ryanmen_tenpai_without_dama_yaku() {
        // 23m 456p 789p 123s 55z（白の対子）：1m・4m待ちの両面。白の対子なので平和がなく、
        // 1m・9p・1sを含むので断么九もない。ロンでは役がなく、ツモなら門前清自摸和がつく。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s55z");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));

        assert_eq!(state.general.shanten, Some(0));
        assert!(state.general.is_tenpai());
        assert_only(&state.general.ukeire, &[("1m", 4), ("4m", 4)]);
        assert_eq!(state.general.ukeire_kinds(), 2);
        assert_eq!(state.general.ukeire_total(), 8);

        // 七対子：対子1つ・12種類 → 5向聴。受け入れは手にある1枚の牌11種類（各3枚）。
        assert_eq!(state.chiitoitsu.shanten, Some(5));
        assert_eq!(state.chiitoitsu.ukeire_kinds(), 11);
        assert_eq!(state.chiitoitsu.ukeire_total(), 33);

        // 国士無双：么九牌3種類（9p・1s・白）と対子あり → 9向聴。受け入れは手にない么九牌10種類（各4枚）。
        assert_eq!(state.kokushi.shanten, Some(9));
        assert_eq!(state.kokushi.ukeire_kinds(), 10);
        assert_eq!(state.kokushi.ukeire_total(), 40);

        assert!(state.riichi_possible);
        assert_only(&state.yaku_win_ron, &[]);
        assert_only(&state.yaku_win_tsumo, &[("1m", 4), ("4m", 4)]);
        assert_eq!(state.yaku_win_tsumo_kinds(), 2);
        assert_eq!(state.yaku_win_tsumo_total(), 8);
        assert_eq!(state.dora_count, 0);
    }

    #[test]
    fn riichi_gives_yaku_to_every_wait() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s55z");
        let seen = own_seen(&hand, &melds);
        let ctx = HandStateContext {
            riichi: true,
            ..context(&rule, &seen, &[])
        };
        let state = compute_hand_state(&hand, &melds, &ctx);
        assert_only(&state.yaku_win_ron, &[("1m", 4), ("4m", 4)]);
        assert_only(&state.yaku_win_tsumo, &[("1m", 4), ("4m", 4)]);
    }

    #[test]
    fn remaining_counts_subtract_seen_tiles() {
        // 1mが2枚捨てられ、4mが1枚ドラ表示牌に見えている。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s55z");
        let one_m = [0u8, 1];
        let four_m = 12u8;
        let seen = seen_counts(hand.iter().copied(), one_m, &melds, [four_m]);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[four_m]));
        assert_only(&state.general.ukeire, &[("1m", 2), ("4m", 3)]);
        assert_eq!(state.general.ukeire_kinds(), 2);
        assert_eq!(state.general.ukeire_total(), 5);
        assert_only(&state.yaku_win_tsumo, &[("1m", 2), ("4m", 3)]);
    }

    #[test]
    fn dead_wait_is_not_counted_as_kind() {
        // 1mが4枚とも見えていれば、1mは引けないので種類数にも数えない。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s55z");
        let seen = seen_counts(hand.iter().copied(), [0u8, 1, 2, 3], &melds, []);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_only(&state.general.ukeire, &[("4m", 4)]);
        assert_eq!(state.general.ukeire_kinds(), 1);
        assert!(state.general.is_tenpai());
    }

    #[test]
    fn only_one_wait_has_dama_yaku() {
        // 78m 456p 678p 222s 55s：6m・9m待ち。刻子があるので平和はない。
        // 6mなら断么九がつき、9mでは役がない（片アガリ）。ツモなら両方に門前清自摸和がつく。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("78m456p678p222s55s");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_only(&state.yaku_win_ron, &[("6m", 4)]);
        assert_eq!(state.yaku_win_ron_kinds(), 1);
        assert_eq!(state.yaku_win_ron_total(), 4);
        assert_only(&state.yaku_win_tsumo, &[("6m", 4), ("9m", 4)]);
    }

    #[test]
    fn open_hand() {
        // 白をポンした手：78m 456p 678p 55s ＋ 白のポン。6m・9m待ちで、どちらも役牌の役がつく。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("78m456p678p55s(p5z)");
        assert_eq!(hand.len(), 10);
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));

        assert_eq!(state.general.shanten, Some(0));
        assert_only(&state.general.ukeire, &[("6m", 4), ("9m", 4)]);
        // 副露がある手は、七対子・国士無双になりえない。
        assert_eq!(state.chiitoitsu.shanten, None);
        assert_eq!(state.kokushi.shanten, None);
        assert_only(&state.chiitoitsu.ukeire, &[]);
        assert!(!state.chiitoitsu.is_tenpai());
        // 門前でないのでリーチできない。
        assert!(!state.riichi_possible);
        assert_only(&state.yaku_win_ron, &[("6m", 4), ("9m", 4)]);
        assert_only(&state.yaku_win_tsumo, &[("6m", 4), ("9m", 4)]);
    }

    #[test]
    fn open_hand_without_yaku() {
        // 234mをチーした手：78m 456p 678p 19s。テンパイしておらず、アガリ牌がない。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("78m456p678p19s(234m)");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.general.shanten, Some(1));
        assert_only(&state.yaku_win_ron, &[]);
        assert_only(&state.yaku_win_tsumo, &[]);
    }

    #[test]
    fn dora_count_counts_tiles() {
        // 23m 4[赤5]6p 789p 123s 55z、ドラ表示牌は4p（ドラは5p）。
        let (hand, melds) = parse("23m406p789p123s55z");
        let indicator = 49u8; // 手にない4p
        let seen = seen_counts(hand.iter().copied(), [], &melds, [indicator]);
        // 赤5pは、表示牌によるドラでも赤5でもあるが、牌としては1枚。
        let tenhou = GameRule::default_tenhou();
        let state = compute_hand_state(&hand, &melds, &context(&tenhou, &seen, &[indicator]));
        assert_eq!(state.dora_count, 1);
        let renmei = GameRule::default_renmei();
        let state = compute_hand_state(&hand, &melds, &context(&renmei, &seen, &[indicator]));
        assert_eq!(state.dora_count, 1);
    }

    #[test]
    fn dora_count_adds_red_fives_of_other_kinds() {
        // 23m 赤5m 5m 6m 789p 123s 55z、ドラ表示牌は東（ドラは南）。
        // 南は手になく、赤5mだけがドラの牌になる。
        let (hand, melds) = parse("23m056m789p123s55z");
        assert_eq!(hand.len(), 13);
        let indicator = 108u8; // 東
        let seen = seen_counts(hand.iter().copied(), [], &melds, [indicator]);
        let tenhou = GameRule::default_tenhou();
        let state = compute_hand_state(&hand, &melds, &context(&tenhou, &seen, &[indicator]));
        assert_eq!(state.dora_count, 1);
        // 赤ドラのないルールでは、赤5mはドラではない。
        let renmei = GameRule::default_renmei();
        let state = compute_hand_state(&hand, &melds, &context(&renmei, &seen, &[indicator]));
        assert_eq!(state.dora_count, 0);
    }

    #[test]
    fn dora_pointed_by_two_indicators_is_still_one_tile_each() {
        // 白をポン：表示牌が中2枚（どちらもドラは白）でも、白の牌は3枚。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("78m456p678p55s(p5z)");
        let indicators = [132u8, 133];
        let seen = seen_counts(hand.iter().copied(), [], &melds, indicators);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &indicators));
        assert_eq!(state.dora_count, 3);
    }

    #[test]
    fn dora_count_includes_melds() {
        // 白をポンし、ドラ表示牌が中（ドラは白）：副露の白3枚がドラ。
        let rule = GameRule::default_renmei();
        let (hand, melds) = parse("78m456p678p55s(p5z)");
        let indicator = 132u8; // 中
        let seen = seen_counts(hand.iter().copied(), [], &melds, [indicator]);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[indicator]));
        assert_eq!(state.dora_count, 3);
    }

    #[test]
    fn chiitoitsu_tenpai() {
        // 1122m 3344p 5566s 7z：七対子の中の単騎待ち。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("1122m3344p5566s7z");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.chiitoitsu.shanten, Some(0));
        assert_only(&state.chiitoitsu.ukeire, &[("7z", 3)]);
        assert_eq!(state.chiitoitsu.ukeire_kinds(), 1);
        assert_eq!(state.chiitoitsu.ukeire_total(), 3);
        assert!(state.riichi_possible);
        assert_only(&state.yaku_win_ron, &[("7z", 3)]);
        assert_only(&state.yaku_win_tsumo, &[("7z", 3)]);
    }

    #[test]
    fn kokushi_thirteen_sided_wait() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("19m19p19s1234567z");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.kokushi.shanten, Some(0));
        assert_eq!(state.kokushi.ukeire_kinds(), 13);
        assert_eq!(state.kokushi.ukeire_total(), 39);
        assert_eq!(state.yaku_win_ron_kinds(), 13);
        assert_eq!(state.yaku_win_ron_total(), 39);
    }

    #[test]
    fn four_copies_in_hand_cannot_be_drawn() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("1111m234p567p789s");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.general.ukeire[kind("1m")], 0);
        assert_eq!(state.chiitoitsu.ukeire[kind("1m")], 0);
        assert_eq!(state.kokushi.ukeire[kind("1m")], 0);
    }

    #[test]
    fn ankan_keeps_menzen() {
        // 1mを暗槓した手：234p 567p 789s 1z。東の単騎待ち。暗槓は門前のままなのでリーチできる。
        // 南家で東場なので東は役牌ではなく、ロンでは役がない。ツモなら門前清自摸和がつく。
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("234p567p789s1z(k1m)");
        assert!(!melds[0].opened);
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.general.shanten, Some(0));
        assert_eq!(state.chiitoitsu.shanten, None);
        assert!(state.riichi_possible);
        assert_only(&state.yaku_win_ron, &[]);
        assert_only(&state.yaku_win_tsumo, &[("1z", 3)]);
    }

    #[test]
    fn riichi_needs_the_other_conditions() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s55z");
        let seen = own_seen(&hand, &melds);
        let ctx = HandStateContext {
            riichi_conditions_met: false,
            ..context(&rule, &seen, &[])
        };
        let state = compute_hand_state(&hand, &melds, &ctx);
        assert!(!state.riichi_possible);
    }

    #[test]
    fn not_tenpai_cannot_riichi() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("13m456p789p123s56z");
        let seen = own_seen(&hand, &melds);
        let state = compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
        assert_eq!(state.general.shanten, Some(1));
        assert!(!state.riichi_possible);
    }

    #[test]
    #[should_panic]
    fn rejects_hand_that_is_not_3n_plus_1() {
        let rule = GameRule::default_tenhou();
        let (hand, melds) = parse("23m456p789p123s555z");
        let seen = own_seen(&hand, &melds);
        compute_hand_state(&hand, &melds, &context(&rule, &seen, &[]));
    }
}
