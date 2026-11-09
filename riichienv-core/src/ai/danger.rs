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
//! - その相手がフリテンになる形は0として除く。フリテンになる牌は、その相手自身が捨てた牌と、
//!   その相手のリーチの後に誰かが捨ててロンされなかった牌である。
//!   - Xがそのような牌なら、すべての形が0（現物）。
//!   - 両面で、もう一方の待ちの牌がそのような牌なら、その形は0（スジ）。
//! - 形を作る牌の n が0なら、積が0になり、その形は出てこない（壁）。
//!
//! ここでは正規化しない生の値を出す。正規化（待ちの種類ごとの最大の値で割る）は、
//! トークンにするときに行う。

use crate::observation::Observation;
use crate::types::{Meld, TILE_MAX};

/// 1つの牌の種類 × 相手1人あたりの、待ちの種類ごとのコンボ数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
/// `own_discards` はその相手自身の捨て牌、`passed_after_riichi` はその相手のリーチの後に
/// 誰かが捨てた牌（ロンされずに通った牌）。どちらも136種の牌の番号。
pub fn furiten_kinds<I, J>(own_discards: I, passed_after_riichi: J) -> [bool; TILE_MAX]
where
    I: IntoIterator<Item = u32>,
    J: IntoIterator<Item = u32>,
{
    let mut furiten = [false; TILE_MAX];
    for t in own_discards.into_iter().chain(passed_after_riichi) {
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

/// 自分から見た、34種の牌それぞれの、相手3人（下家・対面・上家の順）ごとのコンボ数を出す。
pub fn danger_combos(obs: &Observation) -> [[ComboCounts; 3]; TILE_MAX] {
    let me = obs.player_id as usize;

    // 自分から見えている牌：自分の手牌・全員の捨て牌・全員の副露・ドラ表示牌。
    let seen = crate::ai::hand_state::seen_counts(
        obs.hands[me]
            .iter()
            .chain(obs.discards.iter().flatten())
            .chain(obs.dora_indicators.iter())
            .map(|&t| t as u8)
            .chain(
                obs.melds
                    .iter()
                    .flatten()
                    .flat_map(|m: &Meld| m.tiles.iter().copied()),
            ),
    );
    let unseen = unseen_counts(&seen);

    let mut out = [[ComboCounts::default(); 3]; TILE_MAX];
    for (slot, offset) in [1usize, 2, 3].into_iter().enumerate() {
        let opponent = (me + offset) % 4;
        let passed: Vec<u32> = match obs.riichi_discard_counts[opponent] {
            Some(counts) => (0..4)
                .flat_map(|p| {
                    obs.discards[p]
                        .iter()
                        .skip(counts[p])
                        .copied()
                        .collect::<Vec<_>>()
                })
                .collect(),
            None => Vec::new(),
        };
        let furiten = furiten_kinds(obs.discards[opponent].iter().copied(), passed);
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

    #[test]
    fn observation_uses_each_opponents_river_and_riichi() {
        // 自分は席0。下家（席1）がリーチしており、その後に上家（席3）が1pを切った。
        // 対面（席2）は、下家のリーチの前に9pを切っている。
        let discards = [
            vec![tid("1z")],
            vec![tid("2z"), tid("3z")], // 3zがリーチ宣言牌
            vec![tid("9p")],
            vec![tid("4z"), tid("1p")], // 1pはリーチの後
        ];
        let mut obs = observation(0, vec![], discards, Default::default());
        obs.riichi_discard_counts[1] = Some([1, 2, 1, 1]);
        let d = danger_combos(&obs);
        let (shimocha, toimen, kamicha) = (0, 1, 2);

        // 1p：下家にはリーチの後に通ったので0。上家には現物で0。対面には残る。
        assert_eq!(d[kind("1p")][shimocha], ComboCounts::default());
        assert_eq!(d[kind("1p")][kamicha], ComboCounts::default());
        assert_ne!(d[kind("1p")][toimen], ComboCounts::default());

        // 9p：対面の現物。下家のリーチの前に切られたので、下家には現物ではない。
        assert_eq!(d[kind("9p")][toimen], ComboCounts::default());
        assert_ne!(d[kind("9p")][shimocha], ComboCounts::default());

        // 4p：下家には、1pが通っているので「23pの両面」が出てこない（片スジ）。
        assert_eq!(d[kind("4p")][shimocha].ryanmen, 16);
        assert_eq!(d[kind("4p")][toimen].ryanmen, 32);
        // 上家は1pを自分で切っているので、上家にも片スジ。
        assert_eq!(d[kind("4p")][kamicha].ryanmen, 16);

        // 下家のリーチの前に自分が切った1zは、下家に対して現物ではない。
        assert_ne!(d[kind("1z")][shimocha], ComboCounts::default());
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
        let d = danger_combos(&obs);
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

        let other = (pid + 1) % 4;
        let obs = state.get_observation(other);
        assert_eq!(obs.riichi_discard_counts[p], Some(expected));
    }
}
