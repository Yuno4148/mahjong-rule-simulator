//! 川の情報加工機のうち、danger.rs の「切る牌の危険」以外の部分。
//!
//! 同じ数え方（コンボ数、danger.rs）を、誰の視点で数えるかを替えて出す。
//!
//! - 安全な牌の数：相手に対して、5つの形すべてのコンボ数が0の牌（現物・フリテン・壁）の枚数。
//! - 自分の待ちの見え方：相手が自分に当たるかを、全員に見えている牌だけで数える。
//! - 相手が切った牌の危険：捨て牌の1枚ごとに、切る直前に全員に見えていた牌だけで数え、
//!   [`DiscardRecord`] として、切られた時に1回だけ持つ。
//! - 愚形が出てきにくい印：リーチした相手が、宣言牌より前に切った数牌の近くの牌。
//! - 払い：カンチャン払い・ペンチャン払い・トイツ払い。
//!
//! どの値も、その席の観測にあるもの（自分の手牌と、全員に見えている牌）だけで数える。

use serde::{Deserialize, Serialize};

use crate::ai::danger::{ComboCounts, combo_counts, target_furiten, unseen_counts};
use crate::ai::hand_state::seen_counts;
use crate::observation::Observation;
use crate::rule::GameRule;
use crate::types::{Meld, TILE_MAX};

/// 払いの1つの牌あたりの次元（カンチャン払い9・ペンチャン払い9・トイツ払い5）。
pub const HARAI_DIM: usize = 23;
/// 払いの種類ごとの、[`HARAI_DIM`] の中の始まりの位置。
const HARAI_OFFSET: [usize; 3] = [0, 9, 18];

/// 捨て牌1枚の記録。切られた時に1回だけ作り、全員に見えている情報だけを持つ。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscardRecord {
    /// 切った人（絶対の席）。
    pub seat: u8,
    /// 切った牌（136種の番号）。
    pub tile: u8,
    /// ツモ切りか。
    pub tsumogiri: bool,
    /// 切る直前に全員に見えていた牌の、種類ごとの枚数（切る牌そのものは含めない）。
    #[serde(with = "seen_array")]
    pub seen: [u8; TILE_MAX],
    /// 切った人から見た下家・対面・上家のそれぞれに対する、切った牌のコンボ数。
    pub danger: [ComboCounts; 3],
}

/// serde は34個の配列を扱えないため、並びとして書き出す。
mod seen_array {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    use crate::types::TILE_MAX;

    pub fn serialize<S: Serializer>(v: &[u8; TILE_MAX], s: S) -> Result<S::Ok, S::Error> {
        v.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; TILE_MAX], D::Error> {
        Vec::<u8>::deserialize(d)?
            .try_into()
            .map_err(|_| D::Error::custom("seen must have 34 entries"))
    }
}

/// 全員に見えている牌の枚数（手牌を含まない）。
pub fn public_seen<T: Copy + Into<u32>>(
    discards: [&[T]; 4],
    melds: [&[Meld]; 4],
    dora: &[T],
) -> [u8; TILE_MAX] {
    seen_counts(
        [],
        discards
            .iter()
            .flat_map(|d| d.iter())
            .map(|&t| t.into() as u8),
        melds.iter().flat_map(|m| m.iter()),
        dora.iter().map(|&t| t.into() as u8),
    )
}

/// 全員に見えている情報の、ある時点の姿。
pub struct PublicState<'a, T> {
    pub discards: [&'a [T]; 4],
    pub melds: [&'a [Meld]; 4],
    pub dora: &'a [T],
    pub riichi_counts: [Option<[usize; 4]>; 4],
    pub last_counts: [Option<[usize; 4]>; 4],
}

/// `seat` が `tile` を切る直前の姿から、捨て牌の記録を作る。切る牌は、捨て牌に含めない。
pub fn record_discard<T: Copy + Into<u32>>(
    state: &PublicState<T>,
    seat: usize,
    tile: u8,
    tsumogiri: bool,
    rule: &GameRule,
) -> DiscardRecord {
    let seen = public_seen(state.discards, state.melds, state.dora);
    let unseen = unseen_counts(&seen);
    let kind = (tile / 4) as usize;
    let danger = [1usize, 2, 3].map(|offset| {
        let target = (seat + offset) % 4;
        let furiten = target_furiten(
            target,
            state.discards,
            state.riichi_counts[target],
            state.last_counts[target],
            rule.doujun_furiten,
        );
        combo_counts(&unseen, &furiten)[kind]
    });
    DiscardRecord {
        seat: seat as u8,
        tile,
        tsumogiri,
        seen,
        danger,
    }
}

/// 自分がフリテンになる牌の種類：自分の捨て牌と、見逃した牌（リーチ後・同巡内）。
pub fn own_furiten(obs: &Observation, rule: &GameRule) -> [bool; TILE_MAX] {
    let me = obs.player_id as usize;
    target_furiten(
        me,
        obs.discards.each_ref().map(|d| d.as_slice()),
        obs.riichi_discard_counts[me],
        obs.last_discard_counts[me],
        rule.doujun_furiten,
    )
}

/// 自分の待ちの見え方：相手が、34種の牌それぞれで自分に当たるかのコンボ数。
/// 全員に見えている牌だけで数え（自分の手牌は含めない）、フリテンは自分のもの。
pub fn visible_combos(obs: &Observation, rule: &GameRule) -> [ComboCounts; TILE_MAX] {
    let seen = public_seen(
        obs.discards.each_ref().map(|d| d.as_slice()),
        obs.melds.each_ref().map(|m| m.as_slice()),
        &obs.dora_indicators,
    );
    combo_counts(&unseen_counts(&seen), &own_furiten(obs, rule))
}

/// 手に残る牌のうち、相手に対して安全な牌の枚数。下家・対面・上家のそれぞれと、3人全員。
pub fn safe_counts(hand: &[u8], danger: &[[ComboCounts; 3]; TILE_MAX]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for &tile in hand {
        let safe = danger[(tile / 4) as usize].map(|c| c == ComboCounts::default());
        for (n, s) in out.iter_mut().zip(safe) {
            *n += u8::from(s);
        }
        out[3] += u8::from(safe.iter().all(|&s| s));
    }
    out
}

/// 愚形が出てきにくい印：相手3人（下家・対面・上家の順）× 34種。
/// リーチしている相手が、宣言牌より前に切った数牌の、両隣2つまでの牌に付ける。
pub fn hard_shape_marks(obs: &Observation) -> [[bool; TILE_MAX]; 3] {
    let me = obs.player_id as usize;
    let mut out = [[false; TILE_MAX]; 3];
    for (slot, mark) in out.iter_mut().enumerate() {
        let p = (me + slot + 1) % 4;
        let Some(counts) = obs.riichi_discard_counts[p] else {
            continue;
        };
        // 宣言牌は、リーチの直後の枚数が数える最後の1枚。
        let before = counts[p].saturating_sub(1);
        for &t in obs.discards[p].iter().take(before) {
            let kind = (t / 4) as usize;
            if kind >= 27 {
                continue;
            }
            let rank = kind % 9;
            let (low, high) = (kind - rank.min(2), kind + (8 - rank).min(2));
            for (near, marked) in mark.iter_mut().enumerate().take(high + 1).skip(low) {
                *marked |= near != kind;
            }
        }
    }
    out
}

/// 払いの種類。
#[derive(Clone, Copy)]
enum Harai {
    Kanchan,
    Penchan,
    Toitsu,
}

/// 2枚目（手出し）の牌の種類に対する、1枚目の牌の種類と受けの牌の種類。
fn harai_partners(kind: usize, harai: Harai) -> Vec<(usize, usize)> {
    let rank = kind % 9;
    match harai {
        Harai::Toitsu => vec![(kind, kind)],
        _ if kind >= 27 => vec![],
        Harai::Kanchan => [
            rank.checked_sub(2).map(|_| kind - 2),
            (rank + 2 <= 8).then_some(kind + 2),
        ]
        .into_iter()
        .flatten()
        .map(|first| (first, usize::midpoint(first, kind)))
        .collect(),
        // 12の受けは3、89の受けは7。
        Harai::Penchan => match rank {
            0 => vec![(kind + 1, kind + 2)],
            1 => vec![(kind - 1, kind + 1)],
            7 => vec![(kind + 1, kind - 1)],
            8 => vec![(kind - 1, kind - 2)],
            _ => vec![],
        },
    }
}

/// 払い：相手3人（下家・対面・上家の順）× 受けの牌34種 × [`HARAI_DIM`]。
///
/// 種類ごとに、回数と、1回目・2回目の詳細を並べる。詳細は、カンチャン払いとペンチャン払いが
/// 間隔・内から・外から・見えていた受けの牌の枚数、トイツ払いが間隔・見えていた受けの牌の枚数。
/// 間隔は、1枚目と2枚目の、その相手の捨て牌の番号の差（続けて切れば1）。内は5に近いほうで、
/// 内から・外からは1枚目が内か外か（5から等距離なら両方0）。
/// 見えていた枚数は、1枚目を切った時点のもの（トイツ払いは、その1枚目も含める）。
pub fn harai_table(river: &[DiscardRecord], me: usize) -> [[[u8; HARAI_DIM]; TILE_MAX]; 3] {
    let mut out = [[[0u8; HARAI_DIM]; TILE_MAX]; 3];
    for (slot, table) in out.iter_mut().enumerate() {
        let seat = ((me + slot + 1) % 4) as u8;
        let seq: Vec<&DiscardRecord> = river.iter().filter(|r| r.seat == seat).collect();
        // 払いの種類ごとに、使った捨て牌。
        let mut used = [
            vec![false; seq.len()],
            vec![false; seq.len()],
            vec![false; seq.len()],
        ];
        for (j, second) in seq.iter().enumerate() {
            if second.tsumogiri {
                continue;
            }
            let second_kind = (second.tile / 4) as usize;
            for (h, harai) in [Harai::Kanchan, Harai::Penchan, Harai::Toitsu]
                .into_iter()
                .enumerate()
            {
                let partners = harai_partners(second_kind, harai);
                // まだ使われていない候補のうち、いちばん最近に切ったものを1枚目とする。
                let found = (0..j).rev().find_map(|i| {
                    let kind = (seq[i].tile / 4) as usize;
                    let (_, cover) = partners.iter().find(|&&(first, _)| first == kind)?;
                    (!used[h][i]).then_some((i, *cover))
                });
                let Some((i, cover)) = found else { continue };
                used[h][i] = true;
                used[h][j] = true;
                let first_kind = (seq[i].tile / 4) as usize;
                let cell = &mut table[cover];
                let base = HARAI_OFFSET[h];
                cell[base] = cell[base].saturating_add(1);
                let n = cell[base] as usize;
                if n > 2 {
                    continue;
                }
                let interval = (j - i) as u8;
                if let Harai::Toitsu = harai {
                    let at = base + 1 + (n - 1) * 2;
                    cell[at] = interval;
                    cell[at + 1] = (seq[i].seen[cover] + 1).min(4);
                } else {
                    let at = base + 1 + (n - 1) * 4;
                    let distance = |k: usize| (k % 9).abs_diff(4);
                    cell[at] = interval;
                    cell[at + 1] = u8::from(distance(first_kind) < distance(second_kind));
                    cell[at + 2] = u8::from(distance(first_kind) > distance(second_kind));
                    cell[at + 3] = seq[i].seen[cover];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_tile;

    fn kind(text: &str) -> usize {
        (parse_tile(text).unwrap() / 4) as usize
    }

    /// 席 `seat` が `tiles`（"2m" など）を順に切った記録。`tedashi` に入る位置（0から）の牌は手出し、
    /// ほかはツモ切り。見えていた枚数は、見えていない（すべて0）ものとして作る。
    fn river(seat: u8, tiles: &[&str], tedashi: &[usize]) -> Vec<DiscardRecord> {
        tiles
            .iter()
            .enumerate()
            .map(|(i, t)| DiscardRecord {
                seat,
                tile: parse_tile(t).unwrap(),
                tsumogiri: !tedashi.contains(&i),
                seen: [0; TILE_MAX],
                danger: [ComboCounts::default(); 3],
            })
            .collect()
    }

    /// 自分が席0のとき、下家（席1）の払いの表。
    fn harai_of_shimocha(records: &[DiscardRecord]) -> [[u8; HARAI_DIM]; TILE_MAX] {
        harai_table(records, 0)[0]
    }

    #[test]
    fn harai_counts_follow_the_design_examples() {
        // 2→4→2：カンチャン払い（受けは3）は1回、トイツ払い（受けは2）は1回。
        let t = harai_of_shimocha(&river(1, &["2m", "4m", "2m"], &[1, 2]));
        assert_eq!(t[kind("3m")][0], 1);
        assert_eq!(t[kind("2m")][18], 1);
        assert_eq!(t[kind("4m")][18], 0);
        // 2→4→2→4：カンチャン払いは2回。
        let t = harai_of_shimocha(&river(1, &["2m", "4m", "2m", "4m"], &[1, 2, 3]));
        assert_eq!(t[kind("3m")][0], 2);
        // 2枚目がツモ切りなら、払いにしない。
        let t = harai_of_shimocha(&river(1, &["2m", "4m"], &[]));
        assert_eq!(t[kind("3m")][0], 0);
        // 1枚目はツモ切りでもよい。
        let t = harai_of_shimocha(&river(1, &["2m", "4m"], &[1]));
        assert_eq!(t[kind("3m")][0], 1);
    }

    #[test]
    fn harai_penchan_and_other_seats() {
        // 1→2：ペンチャン払い（受けは3）。8→9の受けは7。ほかの種類の牌や色をまたぐ組は数えない。
        let t = harai_of_shimocha(&river(1, &["1p", "2p", "9s", "8s", "3m", "5s"], &[1, 3, 5]));
        assert_eq!(t[kind("3p")][9], 1);
        assert_eq!(t[kind("7s")][9], 1);
        assert_eq!(t[kind("4s")][0], 0);
        assert_eq!(t[kind("3m")][0], 0);
        // 別の席の捨て牌は、下家の表に入らない。上家（席3）の表にだけ入る。
        let records = river(3, &["2m", "4m"], &[1]);
        assert_eq!(harai_table(&records, 0)[0][kind("3m")][0], 0);
        assert_eq!(harai_table(&records, 0)[2][kind("3m")][0], 1);
    }

    #[test]
    fn harai_details() {
        // 2→(間に1つ)→4：間隔2。1枚目の2は5から遠いので外から。1枚目を切った時点の見えていた3mは2枚。
        let mut records = river(1, &["2m", "7z", "4m"], &[1, 2]);
        records[0].seen[kind("3m")] = 2;
        records[1].seen[kind("3m")] = 3;
        let t = harai_of_shimocha(&records);
        assert_eq!(t[kind("3m")][..9], [1, 2, 0, 1, 2, 0, 0, 0, 0]);
        // 4→6は5から等距離：内外とも0。
        let t = harai_of_shimocha(&river(1, &["4m", "6m"], &[1]));
        assert_eq!(t[kind("5m")][..5], [1, 1, 0, 0, 0]);
        // 6→4の次に4を切るなどで、3回目以降は回数にだけ残る。
        let t = harai_of_shimocha(&river(
            1,
            &["2m", "4m", "2m", "4m", "2m", "4m"],
            &[1, 2, 3, 4, 5],
        ));
        assert_eq!(t[kind("3m")][0], 3);
        assert_eq!(t[kind("3m")][9], 0);
    }

    #[test]
    fn harai_toitsu_counts_the_first_tile_as_seen() {
        let mut records = river(1, &["5z", "5z"], &[1]);
        records[0].seen[kind("5z")] = 1;
        let t = harai_of_shimocha(&records);
        assert_eq!(t[kind("5z")][18..], [1, 1, 2, 0, 0]);
    }

    #[test]
    fn harai_picks_the_most_recent_first_tile() {
        // 2→2→4：1枚目の候補は2枚の2。いちばん最近の2（間隔1）を1枚目にする。
        let t = harai_of_shimocha(&river(1, &["2m", "2m", "4m"], &[1, 2]));
        assert_eq!(t[kind("3m")][1], 1);
    }

    /// 自分（席 `me`）の手牌を指定して、観測を作る。
    fn observation(me: u8, hand: Vec<u8>, discards: [Vec<u8>; 4]) -> Observation {
        let mut hands: [Vec<u8>; 4] = Default::default();
        hands[me as usize] = hand;
        Observation::new(
            me,
            hands,
            Default::default(),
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

    #[test]
    fn visible_combos_ignore_my_hand_and_use_my_furiten() {
        // 自分（席0）の手に4mが3枚。見えていないので、4枚として数える。自分が切った6pは0。
        let hand = vec![12, 13, 14];
        let discards = [vec![parse_tile("6p").unwrap()], vec![], vec![], vec![]];
        let obs = observation(0, hand, discards);
        let v = visible_combos(&obs, &GameRule::default_tenhou());
        assert_eq!((v[kind("4m")].tanki, v[kind("4m")].shanpon), (4, 6));
        assert_eq!(v[kind("6p")], ComboCounts::default());
        // 全員の捨て牌は見えている：6pは1枚見えている。7pの嵌張（6p・8p）は 3 × 4。
        assert_eq!(v[kind("7p")].kanchan, 12);
    }

    #[test]
    fn hard_shape_marks_follow_the_riichi_discards() {
        // 席1が 1m・9m・白・5p を切り、5pでリーチ宣言（宣言の直後の捨て牌の枚数は4）。
        let discards = [
            vec![],
            ["1m", "9m", "5z", "5p"]
                .map(|t| parse_tile(t).unwrap())
                .to_vec(),
            vec![],
            vec![],
        ];
        let mut obs = observation(0, vec![], discards);
        obs.riichi_discard_counts[1] = Some([0, 4, 0, 0]);
        let marks = hard_shape_marks(&obs);
        let marked: Vec<usize> = (0..TILE_MAX).filter(|&k| marks[0][k]).collect();
        // 1mは2m・3m、9mは7m・8m。字牌と宣言牌の5pは元にしない。色をまたがない。
        assert_eq!(marked, [kind("2m"), kind("3m"), kind("7m"), kind("8m")]);
        // リーチしていない相手には付かない。
        assert!(marks[1].iter().chain(&marks[2]).all(|&m| !m));
    }

    #[test]
    fn game_records_what_everyone_saw_at_each_discard() {
        use crate::replay::MjaiEvent;

        fn tiles(names: &[&str]) -> Vec<String> {
            names.iter().map(|s| s.to_string()).collect()
        }
        let mut state = crate::state::GameState::new(2, true, None, 0, GameRule::default());
        // 同巡内フリテンは、ここでは数えない。
        state.rule.doujun_furiten = false;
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
        let dahai = |actor: usize, pai: &str, tsumogiri: bool| MjaiEvent::Dahai {
            actor,
            pai: pai.to_string(),
            tsumogiri,
        };
        // 席0が1mを切る → 席1が1mをツモ切り → 席3が席1の發をポンして9pを切る。
        state.apply_mjai_event(tsumo(0, "S"));
        state.apply_mjai_event(dahai(0, "1m", false));
        state.apply_mjai_event(tsumo(1, "1m"));
        state.apply_mjai_event(dahai(1, "1m", true));
        state.apply_mjai_event(tsumo(2, "F"));
        state.apply_mjai_event(dahai(2, "F", true));
        state.apply_mjai_event(MjaiEvent::Pon {
            actor: 3,
            target: 2,
            pai: "F".to_string(),
            consumed: tiles(&["F", "F"]),
        });
        state.apply_mjai_event(dahai(3, "9p", false));
        let river = state.river.clone();
        assert_eq!(river.len(), 4);
        assert_eq!(
            river.iter().map(|r| r.seat).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(
            river.iter().map(|r| r.tsumogiri).collect::<Vec<_>>(),
            [false, true, true, false]
        );

        // 最初の1mは、何も見えていない時点：下家・対面・上家のすべてに、単騎4・シャンポン6。
        // 後から切られた1mは、数に入らない。
        assert_eq!(river[0].seen[kind("1m")], 0);
        for c in river[0].danger {
            assert_eq!((c.tanki, c.shanpon), (4, 6));
        }
        // 席1の1m：1枚見えている。席0（上家）は1mを切っているので0。切った本人（席1）は入らない。
        assert_eq!(river[1].seen[kind("1m")], 1);
        assert_eq!(river[1].danger[0].tanki, 3);
        assert_eq!(river[1].danger[1].tanki, 3);
        assert_eq!(river[1].danger[2], ComboCounts::default());
        // 席3の9pの時点：ポンされた發は、捨て牌と副露で1回だけ数え、3枚が見えている。
        assert_eq!(river[3].seen[kind("6z")], 3);
        assert_eq!(river[3].seen[kind("9p")], 0);

        // 観測は、手出しかツモ切りかと記録を持つ。どの席の観測でも同じ。
        let obs = state.get_observation(2);
        assert_eq!(obs.river, river);
        assert_eq!(obs.tsumogiri_flags[1], [true]);
        assert_eq!(obs.tsumogiri_flags[3], [false]);
        assert_eq!(state.get_observation(0).river, river);
        // 局が変わると、記録は空になる。
        state.river.clear();
        assert!(
            state
                .get_observation(0)
                .tsumogiri_flags
                .iter()
                .all(|f| f.is_empty())
        );
    }

    #[test]
    fn safe_tiles_are_genbutsu_and_exhausted_honors_but_not_suji() {
        use crate::ai::danger::danger_combos;
        // 席1が1mを切っていて、7zは4枚とも席2の川に出ている。
        let discards = [
            vec![],
            vec![parse_tile("1m").unwrap()],
            vec![132, 133, 134, 135],
            vec![],
        ];
        let obs = observation(0, vec![], discards);
        let danger = danger_combos(&obs, &GameRule::default_tenhou());
        // 手に 1m・7z・4m（1mの筋）。席1には1mと7zが安全、席2・席3には7zだけが安全。
        let hand = ["1m", "7z", "4m"].map(|t| parse_tile(t).unwrap());
        assert_eq!(safe_counts(&hand, &danger), [2, 1, 1, 1]);
    }

    #[test]
    fn replaying_the_record_gives_the_same_river() {
        use crate::ai::tokens::AiContext;
        use crate::ai::zentsuppa::zentsuppa_action;
        use crate::replay::MjaiEvent;
        use crate::state::GameState;
        use std::collections::HashMap;

        let rule = GameRule::default();
        let ctx = AiContext {
            rule: &rule,
            game_mode: 1,
        };
        let mut total = 0;
        for seed in 1..=4 {
            let mut live = GameState::new(1, false, Some(seed), 0, rule);
            while !live.is_done && !live.needs_initialize_next_round {
                let mut actions = HashMap::new();
                for pid in live.active_players.clone() {
                    let obs = live.get_observation(pid);
                    actions.insert(pid, zentsuppa_action(&obs, &ctx));
                }
                live.step(&actions);
            }
            let mut replay = GameState::new(1, true, Some(0), 0, rule);
            for line in &live.mjai_log {
                let event: MjaiEvent = serde_json::from_str(line).unwrap();
                replay.apply_mjai_event(event);
            }
            let discards: usize = live.players.iter().map(|p| p.discards.len()).sum();
            assert_eq!(live.river.len(), discards);
            // 牌譜では、同じ種類の牌が同じ番号になるため、番号は種類で比べる。
            let by_kind = |river: &[DiscardRecord]| {
                (river.iter())
                    .map(|r| DiscardRecord {
                        tile: r.tile / 4,
                        ..r.clone()
                    })
                    .collect::<Vec<_>>()
            };
            assert!(
                by_kind(&replay.river) == by_kind(&live.river),
                "seed {seed}"
            );
            total += discards;
        }
        assert!(total > 100);
    }
}
