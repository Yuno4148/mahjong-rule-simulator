//! 入力のトークンの組み立て（docs/sanma_zan_ai_design.md 3章）。
//!
//! トークンは7種類：局（1つ）、各者（3つ。自分・下家・上家の順）、捨て牌（1枚に1つ）、副露（1つに1つ）、
//! 牌の種類（35）、自分の手（1つ）、候補（選べる行動の組み合わせ1つに1つ）。値は決まった数で割って、おおよそ0〜1に
//! そろえる。入力は、その席の観測と、その席が選べる行動から作る（候補の組み合わせを作るのに、本体の規則の関数を使う）。

use crate::action::{Action, ActionType};
use crate::observation_3p::Observation3P;
use crate::state_3p::GameState3P;
use crate::state_3p::game_mode::GameSubMode3P;
use crate::state_3p::wall::{SHIRO_POCCHI, is_flower};
use crate::types::{Meld, MeldType, TILE_MAX};
use crate::zan_ai::bonus::{ippatsu_tsumo_prob, tobi, ura_expectation};
use crate::zan_ai::danger::{self, Combos, MAX, SHAPES};
use crate::zan_ai::hand;
use crate::zan_ai::points::{RiichiCase, WaitValue, wait_values};
use crate::zan_ai::profile::{self, timed};
use crate::zan_ai::standing::{places, rank_swap, settlement_band, settlement_now};
use crate::zan_ai::view::{FLOWER, KINDS, seen_counts, unseen_counts, unseen_total};
use crate::zan_eval::next_dora_kind;

/// 点数を割る数。
const SCORE_UNIT: f32 = 10000.0;
/// アガリの点数を割る数（親の役満のロン）。
const WIN_UNIT: f32 = 48000.0;
/// チップを割る数。
const CHIP_UNIT: f32 = 20.0;

/// 候補の行動の種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandKind {
    Discard = 0,
    RiichiDiscard = 1,
    OpenRiichiDiscard = 2,
    Ankan = 3,
    Kakan = 4,
    Pass = 5,
    PonDiscard = 6,
    Daiminkan = 7,
    Tsumo = 8,
    Ron = 9,
    Kita = 10,
    ContinueGame = 11,
    EndGame = 12,
    PocchiWin = 13,
}
pub const CAND_KINDS: usize = 14;

/// 候補1つ。`first` を本体に渡し、`second`（あれば）をそのあとに切る（リーチして切る、ポンして切る）。
#[derive(Debug, Clone)]
pub struct Candidate {
    pub kind: CandKind,
    pub first: Action,
    pub second: Option<u8>,
}

/// 1つの観測の入力。
#[derive(Debug, Clone, Default)]
pub struct ZanInputs {
    pub round: Vec<f32>,
    pub players: Vec<f32>,
    pub discards: Vec<f32>,
    pub n_discards: usize,
    pub melds: Vec<f32>,
    pub n_melds: usize,
    pub kinds: Vec<f32>,
    pub hand: Vec<f32>,
    pub cands: Vec<f32>,
    pub candidates: Vec<Candidate>,
    /// 候補ごとの、数のもとになる候補の番号（docs 4.2）。リーチして打牌・オープンリーチして打牌は、同じ牌を切るだけの
    /// 候補。もとになる候補がなければ -1。
    pub base: Vec<i16>,
    /// 候補ごとの、同点のときの順位（docs 4.3。0 が最も上）。
    pub tie: Vec<u16>,
    /// 精算の有利さの重み（いまの局の番号 + 1）÷ 半荘の局の数（半荘戦は東1局 1/6 〜 オーラス 1）。
    pub progress: f32,
    /// 場面（0：自分の番、1：他家の打牌への応答、2：搶槓・暗槓への応答、3：白ポッチの選択、4：オーラスの選択）。
    pub scene: usize,
    /// ツモれる山の残り枚数（docs 5.3：打牌の序盤・中盤・終盤の境目に使う）。
    pub wall_remaining: u8,
    /// オーラスの局か（docs 5.3：オーラスのアガリの判定に使う）。
    pub all_last: bool,
    /// 攻められているか（docs 5.1：自分以外に、リーチした席か、暗槓以外の副露が2つ以上の席がある）。
    pub attacked: bool,
    /// 攻められているときの、最も安全な打牌の候補番号（docs 5.4）。攻められていないか打牌候補がなければ None。
    pub safest_discard: Option<usize>,
}

fn onehot(out: &mut Vec<f32>, n: usize, i: Option<usize>) {
    let start = out.len();
    out.resize(start + n, 0.0);
    if let Some(i) = i.filter(|&i| i < n) {
        out[start + i] = 1.0;
    }
}

fn flag(out: &mut Vec<f32>, b: bool) {
    out.push(f32::from(u8::from(b)));
}

fn combos(out: &mut Vec<f32>, c: &Combos) {
    for i in 0..SHAPES {
        out.push(c[i] as f32 / MAX[i] as f32);
    }
}

/// 自分から見た席の並び（0＝自分、1＝下家、2＝上家）。
fn rel(seat: usize, me: usize) -> usize {
    (seat + 3 - me) % 3
}

/// 半荘の局の数と、いまの局が最初から何番目か。
fn round_index(st: &GameState3P) -> (usize, usize) {
    let total = match st.sub_mode {
        GameSubMode3P::Single => 1,
        GameSubMode3P::East => 3,
        GameSubMode3P::Half => 6,
    };
    let (so, sw) = st.zan.start.unwrap_or((0, 0));
    let idx = (st.round_wind as usize).saturating_sub(sw as usize) * 3
        + (st.oya as usize + 3 - so as usize) % 3;
    (total, idx.min(total - 1))
}

/// 各者の残りツモ（この後だれも鳴かず、カンもしないとして）と、海底の席。
fn remaining_draws(st: &GameState3P) -> ([u32; 3], Option<usize>) {
    let d = st.wall.drawable_count as usize;
    let next = (st.current_player as usize + 1) % 3;
    let mut out = [0u32; 3];
    for k in 0..d {
        out[(next + k) % 3] += 1;
    }
    let haitei = (d > 0).then(|| (next + d - 1) % 3);
    (out, haitei)
}

fn scene(obs: &Observation3P, legal: &[Action]) -> usize {
    match obs.zan_stage.as_str() {
        "pocchi" => return 3,
        "all_last" => return 4,
        _ => {}
    }
    let own = legal.iter().any(|a| {
        matches!(
            a.action_type,
            ActionType::Discard
                | ActionType::Tsumo
                | ActionType::Kita
                | ActionType::Riichi
                | ActionType::OpenRiichi
                | ActionType::Ankan
                | ActionType::Kakan
        )
    });
    if own {
        return 0;
    }
    let chankan = legal
        .iter()
        .any(|a| a.tile.is_some() && obs.last_discard != a.tile.map(|t| t as u32));
    if chankan { 2 } else { 1 }
}

/// 局のトークン。
fn round_token(st: &GameState3P, obs: &Observation3P, scene: usize) -> Vec<f32> {
    let me = obs.player_id as usize;
    let rule = &st.sanma;
    let mut t = Vec::new();
    let pl = places(&obs.scores, obs.start_oya);
    for k in 0..3 {
        let s = (me + k) % 3;
        t.push((obs.scores[s] - rule.starting_score) as f32 / SCORE_UNIT);
        onehot(&mut t, 3, Some(pl[s] as usize - 1));
        t.push(obs.chips[s] as f32 / CHIP_UNIT);
    }
    let now = settlement_now(obs, rule);
    for k in 0..3 {
        let s = (me + k) % 3;
        t.push(now.map_or(0.0, |v| v[s] as f32 / CHIP_UNIT));
    }
    flag(&mut t, now.is_some());
    for a in 0..3 {
        for b in a + 1..3 {
            let (sa, sb) = ((me + a) % 3, (me + b) % 3);
            t.push((obs.scores[sa] - obs.scores[sb]) as f32 / SCORE_UNIT);
        }
    }
    onehot(&mut t, 2, Some(obs.round_wind as usize));
    let (total, idx) = round_index(st);
    onehot(&mut t, 6, Some(idx));
    onehot(&mut t, 3, Some(rel(obs.oya as usize, me)));
    t.push(obs.honba as f32 / 5.0);
    t.push(obs.riichi_sticks as f32 / 4.0);
    t.push((total - idx) as f32 / 6.0);
    // 各者の残りの親番（いまの局を含む。連荘は数えない）。
    let so = st.zan.start.map_or(0, |(o, _)| o) as usize;
    for k in 0..3 {
        let s = (me + k) % 3;
        let turns = (idx..total).filter(|r| (so + r) % 3 == s).count();
        t.push(turns as f32 / 2.0);
    }
    flag(&mut t, obs.renchan);
    flag(&mut t, idx + 1 == total);
    let (draws, haitei) = remaining_draws(st);
    t.push(obs.wall_remaining as f32 / 62.0);
    for k in 0..3 {
        t.push(draws[(me + k) % 3] as f32 / 21.0);
    }
    onehot(&mut t, 3, haitei.map(|h| rel(h, me)));
    t.push(obs.discards[me].len() as f32 / 24.0);
    t.push(obs.river_zan.len() as f32 / 72.0);
    t.push(obs.dora_indicators.len() as f32 / 5.0);
    t.push(obs.kan_count as f32 / 4.0);
    t.push(obs.replacement_left as f32 / 8.0);
    onehot(&mut t, 5, Some(scene));
    t
}

/// 各者のトークン（自分・下家・上家）。
fn player_tokens(st: &GameState3P, obs: &Observation3P, draws: &[u32; 3]) -> Vec<f32> {
    let me = obs.player_id as usize;
    let rule = &st.sanma;
    let pl = places(&obs.scores, obs.start_oya);
    let band = settlement_band(obs);
    let mut t = Vec::new();
    for k in 0..3 {
        let s = (me + k) % 3;
        t.push((obs.scores[s] - rule.starting_score) as f32 / SCORE_UNIT);
        onehot(&mut t, 3, Some(pl[s] as usize - 1));
        t.push(obs.chips[s] as f32 / CHIP_UNIT);
        flag(&mut t, s == obs.oya as usize);
        onehot(&mut t, 3, Some(rel(s, obs.oya as usize)));
        flag(&mut t, obs.riichi_declared[s]);
        flag(&mut t, !obs.open_hands[s].is_empty());
        flag(&mut t, obs.double_riichi[s]);
        flag(&mut t, obs.ippatsu[s]);
        flag(
            &mut t,
            obs.melds[s].iter().all(|m| m.meld_type == MeldType::Ankan),
        );
        t.push(obs.melds[s].len() as f32 / 4.0);
        t.push(obs.discards[s].len() as f32 / 24.0);
        t.push(draws[s] as f32 / 21.0);
        t.push(obs.flowers[s].len() as f32 / 4.0);
        let mut open = [0f32; KINDS];
        for &x in &obs.open_hands[s] {
            open[(x / 4) as usize] += 0.25;
        }
        t.extend(open);
        // 点差：その相手に対する、着順が入れ替わる最小の点数（自分の所は0）。
        if s == me {
            t.extend([0.0; 12]);
        } else {
            let r = rank_swap(obs, rule, s);
            for v in r.up.iter().chain(r.down.iter()) {
                t.push(v.map_or(0.0, |x| x as f32 / WIN_UNIT));
                flag(&mut t, v.is_some());
            }
        }
        // 精算の帯（自分だけ）。
        if s == me {
            match band {
                Some((b, up, down)) => {
                    onehot(&mut t, 11, Some(b));
                    t.push(up.map_or(0.0, |x| x as f32 / WIN_UNIT));
                    t.push(down.map_or(0.0, |x| x as f32 / WIN_UNIT));
                }
                None => t.extend([0.0; 13]),
            }
        } else {
            t.extend([0.0; 13]);
        }
        // 河（鳴かれた牌を含む）の枚数：筒子と索子は上（123）・中（456）・下（789）に分け、萬子と字牌はそれぞれまとめて数える。
        let mut bands = [0f32; 8];
        for row in obs.river_zan.iter().filter(|r| r[0] as usize == s) {
            let k = (row[1] / 4) as usize;
            let i = match k {
                0..=8 => 6,
                9..=26 => (k / 9 - 1) * 3 + (k % 9) / 3,
                27..=33 => 7,
                _ => continue,
            };
            bands[i] += 1.0;
        }
        t.extend(bands.iter().map(|v| v / 6.0));
    }
    t
}

/// 捨て牌のトークン（切られた順）。
fn discard_tokens(obs: &Observation3P) -> (Vec<f32>, usize) {
    let me = obs.player_id as usize;
    let mut t = Vec::new();
    let mut per_seat = [0usize; 3];
    let mut riichi_at = [None::<usize>; 3];
    for row in &obs.river_zan {
        let s = row[0] as usize;
        let tile = row[1] as u8;
        let index = per_seat[s];
        per_seat[s] += 1;
        if row[4] == 1 {
            riichi_at[s] = Some(index);
        }
        onehot(&mut t, 3, Some(rel(s, me)));
        onehot(&mut t, KINDS, Some((tile / 4) as usize));
        flag(
            &mut t,
            crate::rule_3p::is_red(tile, crate::rule_3p::RedFives::All),
        );
        t.push(index as f32 / 24.0);
        t.push(row[2] as f32 / 72.0);
        flag(&mut t, row[3] == 1);
        flag(&mut t, row[4] == 1);
        flag(&mut t, riichi_at[s].is_some_and(|r| index > r));
        flag(&mut t, row[5] == 1);
        for k in 0..3 {
            let target = (me + k) % 3;
            for i in 0..SHAPES {
                t.push(row[6 + target * SHAPES + i] as f32 / MAX[i] as f32);
            }
        }
    }
    (t, obs.river_zan.len())
}

/// 副露のトークン。
fn meld_tokens(obs: &Observation3P) -> (Vec<f32>, usize) {
    let me = obs.player_id as usize;
    let mut t = Vec::new();
    let mut n = 0;
    for k in 0..3 {
        let s = (me + k) % 3;
        for m in &obs.melds[s] {
            onehot(&mut t, 3, Some(k));
            let ty = match m.meld_type {
                MeldType::Pon => 0,
                MeldType::Daiminkan => 1,
                MeldType::Ankan => 2,
                _ => 3,
            };
            onehot(&mut t, 4, Some(ty));
            let mut c = [0f32; KINDS];
            for &x in &m.tiles {
                c[(x / 4) as usize] += 0.25;
            }
            t.extend(c);
            onehot(&mut t, KINDS, m.called_tile.map(|x| (x / 4) as usize));
            onehot(
                &mut t,
                3,
                (m.from_who >= 0 && m.opened).then(|| rel(m.from_who as usize, me)),
            );
            flag(
                &mut t,
                m.tiles
                    .iter()
                    .any(|&x| crate::rule_3p::is_red(x, crate::rule_3p::RedFives::All)),
            );
            n += 1;
        }
    }
    (t, n)
}

/// 牌の種類のトークン（35）。
fn kind_tokens(obs: &Observation3P, danger_now: &[[Combos; TILE_MAX]; 3]) -> Vec<f32> {
    let me = obs.player_id as usize;
    let seen = seen_counts(obs);
    let n = unseen_counts(&seen);
    let visibility = danger::own_visibility(obs);
    let mut mine = [0u8; KINDS];
    for &x in &obs.hands[me] {
        mine[(x / 4) as usize] += 1;
    }
    let mut dora = [0u8; KINDS];
    for &d in &obs.dora_indicators {
        dora[next_dora_kind(d as u8) as usize] += 1;
    }
    let red_seen: Vec<usize> = obs
        .river_zan
        .iter()
        .map(|r| r[1] as u8)
        .chain(
            obs.melds
                .iter()
                .flatten()
                .flat_map(|m| m.tiles.iter().copied()),
        )
        .chain(obs.hands[me].iter().map(|&x| x as u8))
        .chain(obs.dora_indicators.iter().map(|&x| x as u8))
        .filter(|&x| crate::rule_3p::is_red(x, crate::rule_3p::RedFives::All))
        .map(|x| (x / 4) as usize)
        .collect();
    let mut t = Vec::new();
    for k in 0..KINDS {
        onehot(&mut t, KINDS, Some(k));
        t.push(seen[k] as f32 / 4.0);
        t.push(mine[k] as f32 / 4.0);
        t.push(n[k] as f32 / 4.0);
        flag(&mut t, red_seen.contains(&k));
        flag(
            &mut t,
            obs.discards[me].iter().any(|&x| (x / 4) as usize == k),
        );
        for o in 1..3 {
            let target = (me + o) % 3;
            if k < TILE_MAX {
                combos(&mut t, &danger_now[target][k]);
            } else {
                t.extend([0.0; SHAPES]);
            }
        }
        if k < TILE_MAX {
            combos(&mut t, &visibility[k]);
        } else {
            t.extend([0.0; SHAPES]);
        }
        onehot(&mut t, 4, Some((dora[k] as usize).min(3)));
    }
    t
}

/// 手の値（自分の手のトークンと、候補のトークンに入れる。docs 3.6・3.9）。
fn hand_values(
    st: &GameState3P,
    obs: &Observation3P,
    hand_tiles: &[u8],
    melds: &[Meld],
    n: &[u8; KINDS],
    total: u32,
) -> Vec<f32> {
    timed(profile::HV_TOTAL, || {
        hand_values_body(st, obs, hand_tiles, melds, n, total)
    })
}

fn hand_values_body(
    st: &GameState3P,
    obs: &Observation3P,
    hand_tiles: &[u8],
    melds: &[Meld],
    n: &[u8; KINDS],
    total: u32,
) -> Vec<f32> {
    let me = obs.player_id as usize;
    let rule = &st.sanma;
    let mut t = Vec::new();
    let ev = hand::evaluate(hand_tiles, melds, rule, n, &obs.discards[me]);
    if profile::checking() {
        profile::checked(hand::matches_reference(
            &ev,
            hand_tiles,
            melds,
            rule,
            n,
            &obs.discards[me],
        ));
    }
    t.push((ev.shanten as f32 + 1.0) / 7.0);
    let mut mask = [0f32; KINDS];
    for &k in &ev.ukeire {
        mask[k as usize] = 1.0;
    }
    t.extend(mask);
    t.push(ev.ukeire.iter().map(|&k| n[k as usize] as f32).sum::<f32>() / 40.0);
    flag(&mut t, !ev.waits.is_empty());
    let mut wmask = [0f32; KINDS];
    for &w in &ev.waits {
        wmask[w as usize] = 1.0;
    }
    t.extend(wmask);
    flag(&mut t, ev.furiten);
    flag(&mut t, ev.good_shape);
    t.push(ev.good_tenpai_rate.unwrap_or(0.0));
    flag(&mut t, ev.good_tenpai_rate.is_some());
    t.push(ev.flowers as f32 / 4.0);
    let waits = ev.waits;
    // 待ちの牌ごとの値：3つのリーチの場合 × （ツモ・ロンのアガリ、翻数、点数、役満）、裏ドラの見込み、相手ごとの飛び。
    let menzen = melds.iter().all(|m| m.meld_type == MeldType::Ankan);
    let can_riichi_cases = !obs.riichi_declared[me] && menzen;
    let cases = [RiichiCase::AsIs, RiichiCase::Riichi, RiichiCase::OpenRiichi];
    let per_case: Vec<Vec<WaitValue>> = timed(profile::HV_WAIT_VALUES, || {
        cases
            .iter()
            .map(|&c| {
                if waits.is_empty() || (c != RiichiCase::AsIs && !can_riichi_cases) {
                    Vec::new()
                } else {
                    wait_values(obs, rule, hand_tiles, melds, &waits, n, c)
                }
            })
            .collect()
    });
    for k in 0..KINDS {
        let pos = waits.iter().position(|&w| w as usize == k);
        let prob = pos.and_then(|i| per_case[0].get(i)).map_or(0.0, |v| v.prob);
        t.push(prob);
        for vals in &per_case {
            match pos.and_then(|i| vals.get(i)) {
                Some(v) => {
                    flag(&mut t, v.tsumo.win);
                    t.push(v.tsumo.han as f32 / 13.0);
                    // ツモの払い：下家から、上家から。
                    t.push(v.tsumo.from[(me + 1) % 3] as f32 / WIN_UNIT);
                    t.push(v.tsumo.from[(me + 2) % 3] as f32 / WIN_UNIT);
                    flag(&mut t, v.tsumo.yakuman);
                    flag(&mut t, v.ron.win);
                    t.push(v.ron.han as f32 / 13.0);
                    t.push(v.ron.from.iter().copied().max().unwrap_or(0) as f32 / WIN_UNIT);
                    flag(&mut t, v.ron.yakuman);
                }
                None => t.extend([0.0; 9]),
            }
        }
        match pos {
            Some(_) => timed(profile::HV_URA_TOBI_IPPATSU, || {
                t.push(ura_expectation(obs, hand_tiles, melds, k as u8, n, total) / 4.0);
                let v = pos
                    .and_then(|i| per_case[0].get(i))
                    .cloned()
                    .unwrap_or_default();
                for o in 1..3 {
                    let (ts, rn) = tobi(obs, &v, (me + o) % 3);
                    flag(&mut t, ts);
                    flag(&mut t, rn);
                }
            }),
            None => t.extend([0.0; 5]),
        }
    }
    let ip = if obs.ippatsu[me] {
        timed(profile::HV_URA_TOBI_IPPATSU, || {
            ippatsu_tsumo_prob(obs, &waits, n, total)
        })
    } else {
        0.0
    };
    t.push(ip);
    t
}

/// 自分の手のトークン。
fn hand_token(
    st: &GameState3P,
    obs: &Observation3P,
    n: &[u8; KINDS],
    total: u32,
    legal: &[Action],
    scene: usize,
) -> Vec<f32> {
    let me = obs.player_id as usize;
    let tiles: Vec<u8> = obs.hands[me].iter().map(|&x| x as u8).collect();
    let mut t = Vec::new();
    let mut c = [0f32; KINDS];
    for &x in &tiles {
        c[(x / 4) as usize] += 0.25;
    }
    t.extend(c);
    onehot(&mut t, KINDS, obs.drawn_tile.map(|d| (d / 4) as usize));
    t.push(
        tiles
            .iter()
            .filter(|&&x| crate::rule_3p::is_red(x, crate::rule_3p::RedFives::All))
            .count() as f32
            / 8.0,
    );
    flag(&mut t, tiles.contains(&SHIRO_POCCHI));
    // 白ポッチ：まだ見えていないか、リーチ中なら1回引くごとに白ポッチを引く確率（1 ÷ N）。
    let pocchi_unseen = !crate::zan_ai::view::pocchi_seen(obs);
    flag(&mut t, pocchi_unseen);
    t.push(if pocchi_unseen && obs.riichi_declared[me] && total > 0 {
        1.0 / total as f32
    } else {
        0.0
    });
    t.push(hand::flowers_in_hand(&tiles) as f32 / 4.0);
    t.push((hand::shanten(&tiles) as f32 + 1.0) / 7.0);
    flag(
        &mut t,
        legal.iter().any(|a| a.action_type == ActionType::Riichi),
    );
    flag(
        &mut t,
        legal
            .iter()
            .any(|a| a.action_type == ActionType::OpenRiichi),
    );
    // ドラ・赤・華牌の枚数（手牌・副露・抜いた華牌）。
    let mut dora_kinds = [0u8; KINDS];
    for &d in &obs.dora_indicators {
        dora_kinds[next_dora_kind(d as u8) as usize] += 1;
    }
    let all: Vec<u8> = tiles
        .iter()
        .copied()
        .chain(obs.melds[me].iter().flat_map(|m| m.tiles.iter().copied()))
        .collect();
    let dora: u32 = all
        .iter()
        .filter(|&&x| !is_flower(x))
        .map(|&x| dora_kinds[(x / 4) as usize] as u32)
        .sum::<u32>()
        + obs.flowers[me].len() as u32 * dora_kinds[FLOWER] as u32;
    t.push(dora as f32 / 8.0);
    t.push(obs.flowers[me].len() as f32 / 4.0);
    // 13枚の手（自分の番でない場面）の値。自分の番は、候補のトークンに入れる。
    let values_len = hand_values_len();
    if scene == 0 {
        t.extend(std::iter::repeat_n(0.0, values_len));
    } else {
        // 白ポッチの場面は、白ポッチを除いた手（テンパイの手）の値。
        let mut h = tiles.clone();
        if scene == 3
            && let Some(i) = h.iter().position(|&x| x == SHIRO_POCCHI)
        {
            h.remove(i);
        }
        t.extend(hand_values(st, obs, &h, &obs.melds[me], n, total));
    }
    t
}

fn hand_values_len() -> usize {
    1 + KINDS + 1 + 1 + KINDS + 1 + 1 + 1 + 1 + 1 + KINDS * (1 + 27 + 5) + 1
}

fn remove_tiles(hand: &[u8], tiles: &[u8]) -> Vec<u8> {
    let mut h = hand.to_vec();
    for t in tiles {
        if let Some(i) = h.iter().position(|x| x == t) {
            h.remove(i);
        }
    }
    h
}

/// 選べる行動から、候補（2段の行動は組み合わせ）を作る。
pub fn candidates(st: &GameState3P, obs: &Observation3P, legal: &[Action]) -> Vec<Candidate> {
    let me = obs.player_id;
    let mut out = Vec::new();
    for a in legal {
        let kind = match a.action_type {
            ActionType::Discard => CandKind::Discard,
            ActionType::Riichi | ActionType::OpenRiichi => {
                let open = a.action_type == ActionType::OpenRiichi;
                for d in st.allowed_riichi_discards(me, open) {
                    out.push(Candidate {
                        kind: if open {
                            CandKind::OpenRiichiDiscard
                        } else {
                            CandKind::RiichiDiscard
                        },
                        first: a.clone(),
                        second: Some(d),
                    });
                }
                continue;
            }
            ActionType::Pon => {
                let k = a.tile.map_or(0, |t| t / 4);
                for d in st.pon_discard_candidates(me, &a.consume_tiles, k) {
                    out.push(Candidate {
                        kind: CandKind::PonDiscard,
                        first: a.clone(),
                        second: Some(d),
                    });
                }
                continue;
            }
            ActionType::Ankan => CandKind::Ankan,
            ActionType::Kakan => CandKind::Kakan,
            ActionType::Pass => CandKind::Pass,
            ActionType::Daiminkan => CandKind::Daiminkan,
            ActionType::Tsumo => CandKind::Tsumo,
            ActionType::Ron => CandKind::Ron,
            ActionType::Kita => CandKind::Kita,
            ActionType::ContinueGame => CandKind::ContinueGame,
            ActionType::EndGame => CandKind::EndGame,
            ActionType::PocchiWin => CandKind::PocchiWin,
            _ => continue,
        };
        out.push(Candidate {
            kind,
            first: a.clone(),
            second: None,
        });
    }
    out
}

/// 候補の、同点のときの順（docs 4.3）に使う値。
#[derive(Debug, Clone, Copy, Default)]
struct CandOrder {
    /// 行動の後の手の、向聴数（割る前の値に戻したもの）と、受け入れの枚数（40 で割った値）。
    shanten: f32,
    ukeire: f32,
    /// アガリの行動の、役満か、裏ドラの枚数、翻数。
    yakuman: bool,
    ura: f32,
    han: f32,
}

/// 候補のトークンと、同点のときの順に使う値。
#[allow(clippy::too_many_arguments)]
fn cand_token(
    st: &GameState3P,
    obs: &Observation3P,
    c: &Candidate,
    n: &[u8; KINDS],
    total: u32,
    danger_now: &[[Combos; TILE_MAX]; 3],
) -> (Vec<f32>, CandOrder) {
    let mut order = CandOrder::default();
    let me = obs.player_id as usize;
    let tiles: Vec<u8> = obs.hands[me].iter().map(|&x| x as u8).collect();
    let melds = &obs.melds[me];
    let mut t = Vec::new();
    onehot(&mut t, CAND_KINDS, Some(c.kind as usize));
    let first_kind = c.first.tile.or(c.first.consume_tiles.first().copied());
    onehot(&mut t, KINDS, first_kind.map(|x| (x / 4) as usize));
    onehot(&mut t, KINDS, c.second.map(|x| (x / 4) as usize));
    // 行動の後の手と、切る牌。
    let (after, after_melds, cut): (Option<Vec<u8>>, Vec<Meld>, Option<u8>) = match c.kind {
        CandKind::Discard | CandKind::RiichiDiscard | CandKind::OpenRiichiDiscard => {
            let d = c.second.or(c.first.tile).unwrap_or(0);
            (Some(remove_tiles(&tiles, &[d])), melds.clone(), Some(d))
        }
        CandKind::PonDiscard => {
            let d = c.second.unwrap_or(0);
            let mut h = remove_tiles(&tiles, &c.first.consume_tiles);
            h = remove_tiles(&h, &[d]);
            let mut ms = melds.clone();
            let mut mt = c.first.consume_tiles.clone();
            mt.extend(c.first.tile);
            ms.push(Meld::new(MeldType::Pon, mt, true, -1, c.first.tile));
            (Some(h), ms, Some(d))
        }
        CandKind::Ankan | CandKind::Daiminkan => {
            let h = remove_tiles(&tiles, &c.first.consume_tiles);
            let mut ms = melds.clone();
            let mut mt = c.first.consume_tiles.clone();
            if c.kind == CandKind::Daiminkan {
                mt.extend(c.first.tile);
            }
            let ty = if c.kind == CandKind::Ankan {
                MeldType::Ankan
            } else {
                MeldType::Daiminkan
            };
            ms.push(Meld::new(ty, mt, c.kind != CandKind::Ankan, -1, None));
            (Some(h), ms, None)
        }
        CandKind::Kakan => {
            let x = c.first.tile.unwrap_or(0);
            let h = remove_tiles(&tiles, &[x]);
            let mut ms = melds.clone();
            if let Some(m) = ms
                .iter_mut()
                .find(|m| m.meld_type == MeldType::Pon && m.tiles[0] / 4 == x / 4)
            {
                m.meld_type = MeldType::Kakan;
                m.tiles.push(x);
            }
            (Some(h), ms, Some(x))
        }
        CandKind::Kita => {
            let f = c.first.tile.unwrap_or(0);
            (Some(remove_tiles(&tiles, &[f])), melds.clone(), None)
        }
        CandKind::Pass | CandKind::ContinueGame | CandKind::EndGame => {
            (Some(tiles.clone()), melds.clone(), None)
        }
        CandKind::Tsumo | CandKind::Ron | CandKind::PocchiWin => (None, melds.clone(), None),
    };
    match &after {
        Some(h) => {
            let hv = hand_values(st, obs, h, &after_melds, n, total);
            // 手の値の並び（hand_values_body）：先頭が（向聴数 + 1）÷ 7、受け入れの印（KINDS 個）の次が、受け入れの枚数 ÷ 40。
            order.shanten = hv[0] * 7.0 - 1.0;
            order.ukeire = hv[1 + KINDS];
            t.extend(hv);
        }
        None => t.extend(std::iter::repeat_n(0.0, hand_values_len())),
    }
    // アガリの行動：そのアガリの値。
    let win = st.zan_win_value(me as u8, &c.first);
    match &win {
        Some(w) if w.is_win => {
            flag(&mut t, true);
            t.push(w.han as f32 / 13.0);
            let dealer = me == obs.oya as usize;
            let (ron, ko, oya_pay) = crate::zan_eval::table_points(&st.sanma, w.han, dealer);
            // 払い：下家から、上家から。ロンは放銃者の所だけ。
            let mut from = [0i32; 3];
            if c.kind == CandKind::Ron {
                let discarder = match &st.pending_kan {
                    Some((d, _)) => Some(*d),
                    None => st.last_discard.map(|(d, _)| d),
                };
                if let Some(d) = discarder {
                    from[d as usize] = ron + obs.honba as i32 * st.sanma.honba_ron;
                }
            } else {
                for (q, f) in from.iter_mut().enumerate() {
                    if q != me {
                        let base = if !dealer && q == obs.oya as usize {
                            oya_pay
                        } else {
                            ko
                        };
                        *f = base + obs.honba as i32 * st.sanma.honba_tsumo_each;
                    }
                }
            }
            t.push(from[(me + 1) % 3] as f32 / WIN_UNIT);
            t.push(from[(me + 2) % 3] as f32 / WIN_UNIT);
            flag(&mut t, w.yakuman);
            let win_kind = match c.kind {
                CandKind::Tsumo => obs.drawn_tile.map(|d| d / 4),
                _ => c.first.tile.map(|x| x / 4),
            }
            .unwrap_or(0);
            let base = match c.kind {
                CandKind::Tsumo => obs.drawn_tile.map(|d| remove_tiles(&tiles, &[d])),
                CandKind::PocchiWin => Some(remove_tiles(&tiles, &[SHIRO_POCCHI])),
                _ => Some(tiles.clone()),
            }
            .unwrap_or_default();
            let ura = if c.kind == CandKind::PocchiWin {
                w.ura as f32
            } else if obs.riichi_declared[me] {
                ura_expectation(obs, &base, melds, win_kind, n, total)
            } else {
                0.0
            };
            t.push(ura / 4.0);
            order.yakuman = w.yakuman;
            order.ura = ura;
            order.han = w.han as f32;
            // 一発の祝儀は、一発の巡目なら役満でも付く（本体の精算と同じ）。
            flag(&mut t, obs.ippatsu[me]);
            flag(&mut t, c.kind == CandKind::PocchiWin);
        }
        _ => t.extend([0.0; 8]),
    }
    // 切る牌の危険度（相手2人）、切る牌がない印、切った後の手に残る安牌の枚数（相手ごと）。
    match cut {
        Some(x) => {
            for o in 1..3 {
                let target = (me + o) % 3;
                combos(&mut t, &danger_now[target][(x / 4) as usize]);
            }
            flag(&mut t, false);
        }
        None => {
            t.extend([0.0; 2 * SHAPES]);
            flag(&mut t, true);
        }
    }
    let rest = after.clone().unwrap_or_else(|| tiles.clone());
    for o in 1..3 {
        let target = (me + o) % 3;
        let safe = rest
            .iter()
            .filter(|&&x| !is_flower(x) && danger_now[target][(x / 4) as usize] == [0; SHAPES])
            .count();
        t.push(safe as f32 / 14.0);
    }
    (t, order)
}

/// 候補ごとの、数のもとになる候補の番号（docs 4.2）。リーチして打牌・オープンリーチして打牌は、同じ牌を切るだけの候補
/// （同じ牌がなければ、同じ種類の牌を切る候補）。ほかの候補と、もとになる候補がないときは -1。
fn cand_base(candidates: &[Candidate]) -> Vec<i16> {
    let plain = |tile: u8, exact: bool| {
        candidates.iter().position(|c| {
            c.kind == CandKind::Discard
                && c.first
                    .tile
                    .is_some_and(|t| if exact { t == tile } else { t / 4 == tile / 4 })
        })
    };
    candidates
        .iter()
        .map(|c| match (c.kind, c.second) {
            (CandKind::RiichiDiscard | CandKind::OpenRiichiDiscard, Some(d)) => plain(d, true)
                .or_else(|| plain(d, false))
                .map_or(-1, |i| i as i16),
            _ => -1,
        })
        .collect()
}

/// 候補ごとの、同点のときの順位（docs 4.3。0 が最も上）。
/// 1. アガリの行動（白ポッチのアガリ牌どうしは、祝儀の多いもの、点数の高いもの）、2. 華牌を抜く、3. 打牌（向聴数が小さい
/// もの、受け入れの枚数が多いもの、リーチ・オープンリーチが付かないもの）、4. 見送り・終える、5. ポンして打牌（向聴数が
/// 小さいもの、受け入れの枚数が多いもの）、6. そのほか。どれも、最後は候補の並びの順。
fn cand_tie(candidates: &[Candidate], orders: &[CandOrder]) -> Vec<u16> {
    let key = |i: usize| -> (u8, [f32; 4]) {
        let (c, o) = (&candidates[i], &orders[i]);
        match c.kind {
            CandKind::Tsumo | CandKind::Ron => (0, [0.0; 4]),
            CandKind::PocchiWin => (0, [if o.yakuman { 0.0 } else { 1.0 }, -o.ura, -o.han, 0.0]),
            CandKind::Kita => (1, [0.0; 4]),
            CandKind::Discard => (2, [o.shanten, -o.ukeire, 0.0, 0.0]),
            CandKind::RiichiDiscard => (2, [o.shanten, -o.ukeire, 1.0, 0.0]),
            CandKind::OpenRiichiDiscard => (2, [o.shanten, -o.ukeire, 2.0, 0.0]),
            CandKind::Pass | CandKind::EndGame => (3, [0.0; 4]),
            CandKind::PonDiscard => (4, [o.shanten, -o.ukeire, 0.0, 0.0]),
            CandKind::Ankan | CandKind::Kakan | CandKind::Daiminkan | CandKind::ContinueGame => {
                (5, [0.0; 4])
            }
        }
    };
    let mut idx: Vec<usize> = (0..candidates.len()).collect();
    idx.sort_by(|&a, &b| {
        let (ka, kb) = (key(a), key(b));
        ka.0.cmp(&kb.0)
            .then(ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.cmp(&b))
    });
    let mut rank = vec![0u16; candidates.len()];
    for (r, &i) in idx.iter().enumerate() {
        rank[i] = r as u16;
    }
    rank
}

/// 1つの観測の入力を作る。`legal` はその席の選べる行動。
pub fn build(st: &GameState3P, obs: &Observation3P, legal: &[Action]) -> ZanInputs {
    let sc = scene(obs, legal);
    let seen = seen_counts(obs);
    let n = unseen_counts(&seen);
    let total = unseen_total(&n);
    let danger_now = timed(profile::DANGER_NOW, || danger::current(obs, &st.sanma));
    let (draws, _) = remaining_draws(st);
    let round = timed(profile::ROUND_PLAYERS, || round_token(st, obs, sc));
    let players = timed(profile::ROUND_PLAYERS, || player_tokens(st, obs, &draws));
    let (discards, n_discards) = timed(profile::DISCARDS_MELDS, || discard_tokens(obs));
    let (melds, n_melds) = timed(profile::DISCARDS_MELDS, || meld_tokens(obs));
    let kinds = timed(profile::KIND_TOKENS, || kind_tokens(obs, &danger_now));
    let hand = timed(profile::HAND, || hand_token(st, obs, &n, total, legal, sc));
    let candidates = timed(profile::CANDIDATES, || candidates(st, obs, legal));
    let mut cands = Vec::new();
    let mut orders = Vec::with_capacity(candidates.len());
    timed(profile::CAND_TOKENS, || {
        for c in &candidates {
            let (token, order) = cand_token(st, obs, c, &n, total, &danger_now);
            cands.extend(token);
            orders.push(order);
        }
    });
    let base = cand_base(&candidates);
    let tie = cand_tie(&candidates, &orders);
    let (total_rounds, idx) = round_index(st);
    let me = obs.player_id as usize;
    let mut attackers = [false; 3];
    for (s, att) in attackers.iter_mut().enumerate() {
        if s == me {
            continue;
        }
        let open_melds = obs.melds[s]
            .iter()
            .filter(|m| m.meld_type != MeldType::Ankan)
            .count();
        *att = obs.riichi_declared[s] || !obs.open_hands[s].is_empty() || open_melds >= 2;
    }
    let attacked = attackers.iter().any(|&a| a);
    let safest_discard = if attacked {
        let genbutsu = [
            danger::genbutsu_of(obs, 0),
            danger::genbutsu_of(obs, 1),
            danger::genbutsu_of(obs, 2),
        ];
        candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == CandKind::Discard)
            .min_by_key(|&(i, c)| {
                let k = c.first.tile.map_or(0, |x| (x / 4) as usize);
                let non_gen_riichi: usize = (0..3)
                    .filter(|&s| {
                        s != me
                            && (obs.riichi_declared[s] || !obs.open_hands[s].is_empty())
                            && (k >= TILE_MAX || !genbutsu[s][k])
                    })
                    .count();
                let max_danger: u32 = (0..3)
                    .filter(|&s| attackers[s])
                    .map(|s| {
                        if k < TILE_MAX {
                            danger_now[s][k].iter().map(|&v| v as u32).sum::<u32>()
                        } else {
                            0
                        }
                    })
                    .max()
                    .unwrap_or(0);
                (non_gen_riichi, max_danger, tie[i])
            })
            .map(|(i, _)| i)
    } else {
        None
    };
    ZanInputs {
        round,
        players,
        discards,
        n_discards,
        melds,
        n_melds,
        kinds,
        hand,
        cands,
        candidates,
        base,
        tie,
        // 精算の重み：半荘の局の数で等分し、東1局で 1/6、1局進むごとに 1/6 ずつ増やして、オーラスで1（半荘戦の場合）。
        // 連荘では局の番号が変わらないので、重みも変わらない。
        progress: (idx + 1) as f32 / total_rounds as f32,
        scene: sc,
        wall_remaining: obs.wall_remaining as u8,
        all_last: idx + 1 == total_rounds,
        attacked,
        safest_discard,
    }
}

/// トークンの次元（局、各者1つ、捨て牌1つ、副露1つ、牌の種類1つ、自分の手、候補1つ）。
pub fn dims() -> [usize; 7] {
    // 持ち点、着順3、チップ、親か、自風3、リーチ、オープン、ダブル、一発、門前、副露数、捨て牌数、残りツモ、華牌、
    // 見せた手、点差12、精算の帯13、河の枚数（筒子・索子の上・中・下6、萬子、字牌）。
    let player = 1 + 3 + 1 + 1 + 3 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + KINDS + 12 + 13 + 8;
    let round =
        3 * 5 + 3 + 1 + 3 + 2 + 6 + 3 + 2 + 1 + 3 + 1 + 1 + 1 + 3 + 3 + 1 + 1 + 1 + 1 + 1 + 5;
    let discard = 3 + KINDS + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 3 * SHAPES;
    let meld = 3 + 4 + KINDS + KINDS + 3 + 1;
    let kind = KINDS + 3 + 1 + 1 + 2 * SHAPES + SHAPES + 4;
    let hand = KINDS + KINDS + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + hand_values_len();
    let cand = CAND_KINDS + KINDS + KINDS + hand_values_len() + 8 + 2 * SHAPES + 1 + 2;
    [round, player, discard, meld, kind, hand, cand]
}
