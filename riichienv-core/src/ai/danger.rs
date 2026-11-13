//! 危険度のコンボ数（川の情報加工機のうち、第1段階で使う部分）。
//!
//! 牌Xを切る場合に、相手1人ごとに、Xに当たる待ちの形の組み合わせの数を、
//! 待ちの種類（両面・嵌張・辺張・シャンポン・単騎）ごとに数える。
//!
//! - n(牌) は、その牌の自分から見えていない枚数（4枚から、自分の手牌・全員の捨て牌・
//!   全員の副露・ドラ表示牌に見えている枚数を引いたもの）。
//! - 両面：X+1とX+2、X−2とX−1 の形ごとに、2枚の n の積を取って足す。
//! - 嵌張：n(X−1) × n(X+1)。
//! - 辺張：Xが3なら12、Xが7なら89 の、2枚の n の積。
//! - シャンポン：n(X) から2枚を選ぶ組の数。
//! - 単騎：n(X)。
//! - 字牌は、シャンポンと単騎だけになる。
//! - その相手がフリテンになる形は0として除く。フリテンになる牌は、次の3つである。
//!   - その相手自身が捨てた牌（フリテン）
//!   - その相手のリーチの後に、誰かが捨ててロンされなかった牌（リーチ後のフリテン）
//!   - その相手が最後に捨てた後に、誰かが捨ててロンされなかった牌（同巡内フリテン。
//!     その相手が次に捨てるまで続く。ルールで同巡内フリテンがあるときだけ）
//!   - Xがそのような牌なら、すべての形が0（現物）。
//!   - 両面で、もう一方の待ちの牌がそのような牌なら、その形は0（スジ）。
//! - 形を作る牌の n が0なら、積が0になり、その形は出てこない（壁）。
//!
//! ここでは正規化しない生の値を出す。正規化（待ちの種類ごとの最大の値で割る）は、
//! トークンにするときに行う。

use serde::{Deserialize, Serialize};

use crate::observation::Observation;
use crate::rule::GameRule;
use crate::types::TILE_MAX;

/// 1つの牌の種類 × 相手1人あたりの、待ちの種類ごとのコンボ数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ComboCounts {
    pub ryanmen: u8,
    pub kanchan: u8,
    pub penchan: u8,
    pub shanpon: u8,
    pub tanki: u8,
}

impl ComboCounts {
    /// 待ちの種類ごとの、取りうる最大のコンボ数（両面・嵌張・辺張・シャンポン・単騎の順）。
    pub const MAX: [u8; 5] = [32, 16, 16, 6, 4];

    /// 両面・嵌張・辺張・シャンポン・単騎の順に並べる。
    pub fn to_array(&self) -> [u8; 5] {
        [
            self.ryanmen,
            self.kanchan,
            self.penchan,
            self.shanpon,
            self.tanki,
        ]
    }
}

/// 見えている枚数から、牌の種類ごとの見えていない枚数 n を出す。
pub fn unseen_counts(seen_counts: &[u8; TILE_MAX]) -> [u8; TILE_MAX] {
    let mut unseen = [0u8; TILE_MAX];
    for t in 0..TILE_MAX {
        unseen[t] = 4u8.saturating_sub(seen_counts[t]);
    }
    unseen
}

/// 相手1人について、その相手がフリテンになる牌の種類を出す。
///
/// `own_discards` はその相手自身の捨て牌、`passed` はその相手がロンせずに見逃した牌
/// （リーチの後に誰かが捨てた牌と、その相手が最後に捨てた後に誰かが捨てた牌）。
/// どちらも136種の牌の番号。
pub fn furiten_kinds<I, J>(own_discards: I, passed: J) -> [bool; TILE_MAX]
where
    I: IntoIterator<Item = u32>,
    J: IntoIterator<Item = u32>,
{
    let mut furiten = [false; TILE_MAX];
    for t in own_discards.into_iter().chain(passed) {
        let kind = (t / 4) as usize;
        if kind < TILE_MAX {
            furiten[kind] = true;
        }
    }
    furiten
}

/// 相手1人について、34種の牌それぞれのコンボ数を出す。
///
/// `unseen` は牌の種類ごとの見えていない枚数、`furiten` はその相手がフリテンになる牌の種類。
pub fn combo_counts(
    unseen: &[u8; TILE_MAX],
    furiten: &[bool; TILE_MAX],
) -> [ComboCounts; TILE_MAX] {
    let mut out = [ComboCounts::default(); TILE_MAX];
    for (x, combos) in out.iter_mut().enumerate() {
        if furiten[x] {
            // 現物：Xに当たる形は、すべてフリテンになる。
            continue;
        }
        let n = |t: usize| unseen[t] as u16;
        let nx = n(x);
        combos.shanpon = (nx * nx.saturating_sub(1) / 2) as u8;
        combos.tanki = nx as u8;

        if x >= 27 {
            // 字牌は、シャンポンと単騎だけ。
            continue;
        }

        // 数牌：r は同じ色の中での位置（0が1、8が9）。
        let r = x % 9;
        let mut ryanmen = 0u16;
        // X+1とX+2：XとX+3の両面。X+3がフリテンの牌なら、その形は0。
        if r + 3 <= 8 && !furiten[x + 3] {
            ryanmen += n(x + 1) * n(x + 2);
        }
        // X−2とX−1：X−3とXの両面。X−3がフリテンの牌なら、その形は0。
        if r >= 3 && !furiten[x - 3] {
            ryanmen += n(x - 2) * n(x - 1);
        }
        combos.ryanmen = ryanmen as u8;

        // 嵌張：X−1とX+1
        if (1..=7).contains(&r) {
            combos.kanchan = (n(x - 1) * n(x + 1)) as u8;
        }

        // 辺張：Xが3なら12、Xが7なら89
        if r == 2 {
            combos.penchan = (n(x - 2) * n(x - 1)) as u8;
        } else if r == 6 {
            combos.penchan = (n(x + 1) * n(x + 2)) as u8;
        }
    }
    out
}

/// 相手1人（`target`）がフリテンになる牌の種類を、捨て牌から出す。
///
/// `discards` は全員の捨て牌、`riichi_counts` と `last_counts` は、その相手のリーチ宣言牌の直後と
/// 最後の捨て牌の直後の、全員の捨て牌の枚数（なければ None）。`doujun` は、ルールに同巡内
/// フリテンがあるか。
pub fn target_furiten<T: Copy + Into<u32>>(
    target: usize,
    discards: [&[T]; 4],
    riichi_counts: Option<[usize; 4]>,
    last_counts: Option<[usize; 4]>,
    doujun: bool,
) -> [bool; TILE_MAX] {
    // ある時点の捨て牌の枚数より後に、その相手以外が捨てた牌（その相手が見逃した牌）。
    let passed_since = |counts: [usize; 4]| {
        (0..4)
            .filter(|&p| p != target)
            .flat_map(move |p| discards[p].iter().skip(counts[p]).map(|&t| t.into()))
    };
    let mut passed: Vec<u32> = Vec::new();
    // リーチ後のフリテン
    if let Some(counts) = riichi_counts {
        passed.extend(passed_since(counts));
    }
    // 同巡内フリテン
    if doujun && let Some(counts) = last_counts {
        passed.extend(passed_since(counts));
    }
    furiten_kinds(discards[target].iter().map(|&t| t.into()), passed)
}

/// 自分から見た、34種の牌それぞれの、相手3人（下家・対面・上家の順）ごとのコンボ数を出す。
///
/// `rule` は、同巡内フリテンがあるかを見るために使う。
pub fn danger_combos(obs: &Observation, rule: &GameRule) -> [[ComboCounts; 3]; TILE_MAX] {
    let me = obs.player_id as usize;

    // 自分から見えている牌：自分の手牌・全員の捨て牌・全員の副露・ドラ表示牌。
    let seen = crate::ai::hand_state::seen_counts(
        obs.hands[me].iter().map(|&t| t as u8),
        obs.discards.iter().flatten().map(|&t| t as u8),
        obs.melds.iter().flatten(),
        obs.dora_indicators.iter().map(|&t| t as u8),
    );
    let unseen = unseen_counts(&seen);

    let mut out = [[ComboCounts::default(); 3]; TILE_MAX];
    for (slot, offset) in [1usize, 2, 3].into_iter().enumerate() {
        let opponent = (me + offset) % 4;
        let furiten = target_furiten(
            opponent,
            obs.discards.each_ref().map(|d| d.as_slice()),
            obs.riichi_discard_counts[opponent],
            obs.last_discard_counts[opponent],
            rule.doujun_furiten,
        );
        let combos = combo_counts(&unseen, &furiten);
        for x in 0..TILE_MAX {
            out[x][slot] = combos[x];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_tile;
    use crate::types::Meld;

    /// 牌の種類の番号（"1m" → 0）。
    fn kind(text: &str) -> usize {
        (parse_tile(text).unwrap() / 4) as usize
    }

    fn combos(r: u8, k: u8, p: u8, s: u8, t: u8) -> ComboCounts {
        ComboCounts {
            ryanmen: r,
            kanchan: k,
            penchan: p,
            shanpon: s,
            tanki: t,
        }
    }

    const ALL_UNSEEN: [u8; TILE_MAX] = [4; TILE_MAX];
    const NO_FURITEN: [bool; TILE_MAX] = [false; TILE_MAX];

    #[test]
    fn without_information_every_shape_is_possible() {
        let c = combo_counts(&ALL_UNSEEN, &NO_FURITEN);
        assert_eq!(c[kind("4m")], combos(32, 16, 0, 6, 4));
        assert_eq!(c[kind("5p")], combos(32, 16, 0, 6, 4));
        assert_eq!(c[kind("1m")], combos(16, 0, 0, 6, 4));
        assert_eq!(c[kind("2m")], combos(16, 16, 0, 6, 4));
        assert_eq!(c[kind("3m")], combos(16, 16, 16, 6, 4));
        assert_eq!(c[kind("7s")], combos(16, 16, 16, 6, 4));
        assert_eq!(c[kind("8s")], combos(16, 16, 0, 6, 4));
        assert_eq!(c[kind("9m")], combos(16, 0, 0, 6, 4));
        // 字牌はシャンポンと単騎だけ。
        assert_eq!(c[kind("1z")], combos(0, 0, 0, 6, 4));
        assert_eq!(c[kind("7z")], combos(0, 0, 0, 6, 4));
        // 最大の値と一致する。
        assert_eq!(
            [32, 16, 16, 6, 4],
            [
                c[kind("4m")].ryanmen,
                c[kind("3m")].kanchan,
                c[kind("3m")].penchan,
                c[kind("1z")].shanpon,
                c[kind("1z")].tanki
            ]
        );
        assert_eq!(ComboCounts::MAX, [32, 16, 16, 6, 4]);
    }

    #[test]
    fn shapes_do_not_cross_suits() {
        // 9mと1pは隣り合わない。9mの嵌張・1pの両面（X−2とX−1）などは出てこない。
        let mut unseen = ALL_UNSEEN;
        unseen[kind("8m")] = 0;
        unseen[kind("7m")] = 0;
        let c = combo_counts(&unseen, &NO_FURITEN);
        assert_eq!(c[kind("9m")], combos(0, 0, 0, 6, 4));
        assert_eq!(c[kind("1p")], combos(16, 0, 0, 6, 4));
    }

    #[test]
    fn genbutsu_is_zero() {
        let mut furiten = NO_FURITEN;
        furiten[kind("4m")] = true;
        let c = combo_counts(&ALL_UNSEEN, &furiten);
        assert_eq!(c[kind("4m")], ComboCounts::default());
    }

    #[test]
    fn half_suji_removes_one_ryanmen_shape() {
        // 1mが切られている：4mの「23mの両面」はフリテンになり、「56mの両面」だけが残る。
        let mut furiten = NO_FURITEN;
        furiten[kind("1m")] = true;
        let c = combo_counts(&ALL_UNSEEN, &furiten);
        assert_eq!(c[kind("4m")], combos(16, 16, 0, 6, 4));
        // 1m・7m以外の筋の牌：2mの両面（34m）は、5mが切られていないので残る。
        assert_eq!(c[kind("2m")], combos(16, 16, 0, 6, 4));
    }

    #[test]
    fn full_suji_removes_ryanmen() {
        // 1mと7mが切られている：4mの両面は出てこない。嵌張・シャンポン・単騎は残る。
        let mut furiten = NO_FURITEN;
        furiten[kind("1m")] = true;
        furiten[kind("7m")] = true;
        let c = combo_counts(&ALL_UNSEEN, &furiten);
        assert_eq!(c[kind("4m")], combos(0, 16, 0, 6, 4));
    }

    #[test]
    fn suji_for_terminals_and_three_seven() {
        // 4mが切られている：1mの両面（23m）と、7mの両面（56m）が出てこない。
        // 3mの両面（45m）は6mとの両面なので残り、辺張（12m）も残る。
        let mut furiten = NO_FURITEN;
        furiten[kind("4m")] = true;
        let c = combo_counts(&ALL_UNSEEN, &furiten);
        assert_eq!(c[kind("1m")], combos(0, 0, 0, 6, 4));
        assert_eq!(c[kind("7m")], combos(0, 16, 16, 6, 4));
        assert_eq!(c[kind("3m")], combos(16, 16, 16, 6, 4));
    }

    #[test]
    fn kabe_removes_shapes_that_need_the_wall_tile() {
        // 5mが4枚見えている：4mの「56mの両面」と「35mの嵌張」、6mの「45mの両面」と
        // 「57mの嵌張」が出てこない。5mそのものはシャンポン・単騎にならないが、
        // 34m・67mの両面と46mの嵌張では当たりうる。
        let mut unseen = ALL_UNSEEN;
        unseen[kind("5m")] = 0;
        let c = combo_counts(&unseen, &NO_FURITEN);
        assert_eq!(c[kind("4m")], combos(16, 0, 0, 6, 4));
        assert_eq!(c[kind("6m")], combos(16, 0, 0, 6, 4));
        assert_eq!(c[kind("5m")], combos(32, 16, 0, 0, 0));
        // 7mの辺張（89m）は5mに関係しないので残る。
        assert_eq!(c[kind("7m")], combos(0, 16, 16, 6, 4));
    }

    #[test]
    fn partly_seen_tiles_reduce_combos() {
        // 2mが2枚見えている：1mの両面（23m）は 2 × 4 = 8。
        // 1mが1枚見えている（残り3枚）：シャンポンは3組、単騎は3。
        let mut unseen = ALL_UNSEEN;
        unseen[kind("2m")] = 2;
        unseen[kind("1m")] = 3;
        let c = combo_counts(&unseen, &NO_FURITEN);
        assert_eq!(c[kind("1m")], combos(8, 0, 0, 3, 3));
        // 3mの辺張（12m）は 3 × 2 = 6。
        assert_eq!(c[kind("3m")].penchan, 6);
    }

    /// 見えている牌を指定して、観測を作る。
    fn observation(
        me: u8,
        my_hand: Vec<u8>,
        discards: [Vec<u8>; 4],
        melds: [Vec<Meld>; 4],
    ) -> Observation {
        let mut hands: [Vec<u8>; 4] = Default::default();
        hands[me as usize] = my_hand;
        Observation::new(
            me,
            hands,
            melds,
            discards,
            vec![],
            [25000; 4],
            [false; 4],
            vec![],
            vec![],
            0,
            0,
            0,
            0,
            0,
            vec![],
            false,
            [None; 4],
            [None; 4],
            None,
            None,
        )
    }

    fn tid(text: &str) -> u8 {
        parse_tile(text).unwrap()
    }

    const SHIMOCHA: usize = 0;
    const TOIMEN: usize = 1;
    const KAMICHA: usize = 2;

    #[test]
    fn riichi_furiten_lasts_after_the_go_around() {
        // 捨てた順（[ ] はその打牌の直後の全員の捨て牌の枚数）：
        //   席1 2z（リーチ宣言）[0,1,0,0] → 席2 1p [0,1,1,0] → 席3 5z [0,1,1,1]
        //   → 席0 6z [1,1,1,1] → 席1 7z [1,2,1,1] → 席2 9s [1,2,2,1] → 席3 3z [1,2,2,2]
        // 自分は席0で、今から切る。
        let discards = [
            vec![tid("6z")],
            vec![tid("2z"), tid("7z")],
            vec![tid("1p"), tid("9s")],
            vec![tid("5z"), tid("3z")],
        ];
        let mut obs = observation(0, vec![], discards, Default::default());
        obs.riichi_discard_counts[1] = Some([0, 1, 0, 0]);
        obs.last_discard_counts = [
            Some([1, 1, 1, 1]),
            Some([1, 2, 1, 1]),
            Some([1, 2, 2, 1]),
            Some([1, 2, 2, 2]),
        ];
        let d = danger_combos(&obs, &GameRule::default_tenhou());

        // 1p：下家（席1）のリーチの後に通った。下家が7zを切って巡が変わっても、
        // リーチの後なのでフリテンのまま0。対面（席2）には現物で0。
        // 上家（席3）は、1pの後に自分で5zと3zを切っており、同巡内フリテンは解けているので残る。
        assert_eq!(d[kind("1p")][SHIMOCHA], ComboCounts::default());
        assert_eq!(d[kind("1p")][TOIMEN], ComboCounts::default());
        assert_ne!(d[kind("1p")][KAMICHA], ComboCounts::default());

        // 4p：下家には1pの筋で「23pの両面」が出てこない。上家には両方の両面が残る。
        assert_eq!(d[kind("4p")][SHIMOCHA].ryanmen, 16);
        assert_eq!(d[kind("4p")][KAMICHA].ryanmen, 32);

        // 自分がリーチの後に切った6zも、下家には0。上家には残る。
        assert_eq!(d[kind("6z")][SHIMOCHA], ComboCounts::default());
        assert_ne!(d[kind("6z")][KAMICHA], ComboCounts::default());
    }

    #[test]
    fn doujun_furiten_until_the_opponent_discards() {
        // 捨てた順（[ ] はその打牌の直後の全員の捨て牌の枚数）：
        //   席0 1z [1,0,0,0] → 席1 2z [1,1,0,0] → 席2 1p [1,1,1,0] → 席3 3z [1,1,1,1]
        //   → 席0 4z [2,1,1,1] → 席1 5z [2,2,1,1] → 席2 9s [2,2,2,1]
        // 自分は席3で、今から切る。誰もリーチしていない。
        let discards = [
            vec![tid("1z"), tid("4z")],
            vec![tid("2z"), tid("5z")],
            vec![tid("1p"), tid("9s")],
            vec![tid("3z")],
        ];
        let mut obs = observation(3, vec![], discards, Default::default());
        obs.last_discard_counts = [
            Some([2, 1, 1, 1]),
            Some([2, 2, 1, 1]),
            Some([2, 2, 2, 1]),
            Some([1, 1, 1, 1]),
        ];
        let rule = GameRule::default_tenhou();
        assert!(rule.doujun_furiten);
        let d = danger_combos(&obs, &rule);
        // 自分（席3）から見て、下家は席0、対面は席1、上家は席2。

        // 9s：下家（席0）と対面（席1）は、9sが出た後にまだ切っていないので同巡内フリテンで0。
        // 上家（席2）には現物で0。
        assert_eq!(d[kind("9s")][SHIMOCHA], ComboCounts::default());
        assert_eq!(d[kind("9s")][TOIMEN], ComboCounts::default());
        assert_eq!(d[kind("9s")][KAMICHA], ComboCounts::default());

        // 6s：下家には9sの筋で「78sの両面」が出てこない。
        assert_eq!(d[kind("6s")][SHIMOCHA].ryanmen, 16);

        // 5z：下家は5zが出た後にまだ切っていないので0。対面には現物で0。
        // 上家は5zの後に9sを切ったので、同巡内フリテンは解けており残る。
        assert_eq!(d[kind("5z")][SHIMOCHA], ComboCounts::default());
        assert_eq!(d[kind("5z")][TOIMEN], ComboCounts::default());
        assert_ne!(d[kind("5z")][KAMICHA], ComboCounts::default());

        // 1p：下家は1pの後に4zを切っているので残る。
        assert_ne!(d[kind("1p")][SHIMOCHA], ComboCounts::default());

        // 同巡内フリテンのないルールなら、9sは下家・対面に残る。
        let no_doujun = GameRule {
            doujun_furiten: false,
            ..GameRule::default_tenhou()
        };
        let d = danger_combos(&obs, &no_doujun);
        assert_ne!(d[kind("9s")][SHIMOCHA], ComboCounts::default());
        assert_ne!(d[kind("9s")][TOIMEN], ComboCounts::default());
    }

    #[test]
    fn doujun_window_starts_at_the_round_start() {
        // まだ一度も切っていない相手は、局の始めからの捨て牌すべてを見逃している。
        // 席0 1z → 席1 9s と切られ、自分（席2）が今から切る。席3はまだ切っていない。
        let discards = [vec![tid("1z")], vec![tid("9s")], vec![], vec![]];
        let mut obs = observation(2, vec![], discards, Default::default());
        obs.last_discard_counts = [
            Some([1, 0, 0, 0]),
            Some([1, 1, 0, 0]),
            Some([0, 0, 0, 0]),
            Some([0, 0, 0, 0]),
        ];
        let d = danger_combos(&obs, &GameRule::default_tenhou());
        // 自分（席2）から見て、下家は席3。
        assert_eq!(d[kind("1z")][SHIMOCHA], ComboCounts::default());
        assert_eq!(d[kind("9s")][SHIMOCHA], ComboCounts::default());
    }

    #[test]
    fn doujun_window_with_a_call() {
        use crate::replay::MjaiEvent;

        fn tiles(names: &[&str]) -> Vec<String> {
            names.iter().map(|s| s.to_string()).collect()
        }

        let mut state =
            crate::state::GameState::new(2, true, None, 0, crate::rule::GameRule::default());
        state.apply_mjai_event(MjaiEvent::StartKyoku {
            bakaze: "E".to_string(),
            kyoku: 1,
            honba: 0,
            kyoutaku: 0,
            oya: 0,
            scores: vec![25000; 4],
            dora_marker: "P".to_string(),
            tehais: vec![
                tiles(&[
                    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "E",
                ]),
                tiles(&[
                    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "4p", "5p", "6p", "F",
                ]),
                tiles(&[
                    "2m", "3m", "4m", "5m", "6m", "7m", "8m", "2s", "3s", "4s", "5s", "6s", "7s",
                ]),
                tiles(&[
                    "F", "F", "1m", "1m", "2p", "3p", "4p", "7p", "8p", "9p", "N", "N", "C",
                ]),
            ],
        });
        let tsumo = |actor: usize, pai: &str| MjaiEvent::Tsumo {
            actor,
            pai: pai.to_string(),
        };
        let dahai = |actor: usize, pai: &str| MjaiEvent::Dahai {
            actor,
            pai: pai.to_string(),
            tsumogiri: false,
        };
        // 席0が1mを切る → 席1が發を切る → 席3が發をポンして（席2は飛ばされる）9pを切る
        // → 席0がツモって、今から切る。
        state.apply_mjai_event(tsumo(0, "S"));
        state.apply_mjai_event(dahai(0, "1m"));
        state.apply_mjai_event(tsumo(1, "W"));
        state.apply_mjai_event(dahai(1, "F"));
        state.apply_mjai_event(MjaiEvent::Pon {
            actor: 3,
            target: 1,
            pai: "F".to_string(),
            consumed: tiles(&["F", "F"]),
        });
        state.apply_mjai_event(dahai(3, "9p"));
        state.apply_mjai_event(tsumo(0, "S"));

        // 鳴かれた發は、席1の捨て牌の列に残る。捨て牌の列は、その人が捨てた牌だけが
        // 順に増えていき、鳴かれても減らない。
        assert_eq!(state.players[1].discards.len(), 1);
        assert_eq!(state.players[1].discards[0] / 4, kind("6z") as u8);
        // 各プレイヤーが最後に捨てた時点の、全員の捨て牌の枚数。
        assert_eq!(state.players[0].last_discard_counts, [1, 0, 0, 0]);
        assert_eq!(state.players[1].last_discard_counts, [1, 1, 0, 0]);
        assert_eq!(state.players[2].last_discard_counts, [0, 0, 0, 0]);
        assert_eq!(state.players[3].last_discard_counts, [1, 1, 0, 1]);

        let rule = state.rule;
        let obs = state.get_observation(0);
        let d = danger_combos(&obs, &rule);

        // 対面（席2）は、ポンで飛ばされて一度も切っていない。1m・發・9pのすべてを見逃している。
        for t in ["1m", "6z", "9p"] {
            assert_eq!(d[kind(t)][TOIMEN], ComboCounts::default(), "{t}");
        }
        // 下家（席1）は、發を切った後に9pを見逃している。1mは發を切る前なので残る。
        assert_eq!(d[kind("9p")][SHIMOCHA], ComboCounts::default());
        assert_ne!(d[kind("1m")][SHIMOCHA], ComboCounts::default());
        // 上家（席3）は、ポンの後に9pを切ったので、1mと發の見逃しは解けている。
        assert_ne!(d[kind("1m")][KAMICHA], ComboCounts::default());
        // 發は捨て牌と副露に同じ1枚が出ているので、見えているのは3枚で、残りは1枚。
        assert_eq!(d[kind("6z")][KAMICHA].tanki, 1);
        // 9pは上家の現物。
        assert_eq!(d[kind("9p")][KAMICHA], ComboCounts::default());
    }

    #[test]
    fn observation_counts_seen_tiles_once() {
        // 自分の手に4mが2枚。対面が切った白を上家がポンしている（白は捨て牌と副露の両方に出る）。
        let haku_discard = 124u8;
        let pon = Meld::new(
            crate::types::MeldType::Pon,
            vec![124, 125, 126],
            true,
            2,
            Some(haku_discard),
        );
        let discards = [vec![], vec![], vec![haku_discard], vec![]];
        let melds = [vec![], vec![], vec![], vec![pon]];
        let obs = observation(0, vec![12, 13], discards, melds);
        let d = danger_combos(&obs, &GameRule::default_tenhou());
        // 4mは2枚見えている：単騎2、シャンポン1。
        assert_eq!(d[kind("4m")][0].tanki, 2);
        assert_eq!(d[kind("4m")][0].shanpon, 1);
        // 白は3枚見えている（二重に数えれば4枚になり0になる）：単騎1。下家に対して。
        assert_eq!(d[kind("5z")][0].tanki, 1);
    }

    #[test]
    fn game_records_discard_counts_at_riichi() {
        use crate::action::{Action, ActionType, Phase};
        use std::collections::HashMap;

        let mut state =
            crate::state::GameState::new(2, false, None, 0, crate::rule::GameRule::default());
        let pid = state.current_player;
        let p = pid as usize;
        // 123m 456m 789m 12p 11s ＋ ツモの赤5s。赤5sを切ると3p待ちのテンパイ。
        state.players[p].hand = vec![0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 72, 73, 88];
        state.players[p].melds.clear();
        state.players[p].score = 25000;
        state.players[p].riichi_declared = false;
        state.players[p].riichi_stage = false;
        state.players[p].forbidden_discards.clear();
        state.drawn_tile = Some(88);
        state.phase = Phase::WaitAct;
        state.active_players = vec![pid];

        let before = state.discard_counts();
        let mut actions = HashMap::new();
        actions.insert(pid, Action::new(ActionType::Riichi, None, vec![], None));
        state.step(&actions);
        let mut actions = HashMap::new();
        actions.insert(
            pid,
            Action::new(ActionType::Discard, Some(88), vec![], None),
        );
        state.step(&actions);

        let mut expected = before;
        expected[p] += 1; // 宣言牌を含む
        assert_eq!(state.players[p].riichi_discard_counts, Some(expected));

        // 宣言牌は、そのプレイヤーの最後の打牌でもある。
        assert_eq!(state.players[p].last_discard_counts, expected);

        let other = (pid + 1) % 4;
        let obs = state.get_observation(other);
        assert_eq!(obs.riichi_discard_counts[p], Some(expected));
        assert_eq!(obs.last_discard_counts[p], Some(expected));
    }
}
