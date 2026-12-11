//! 本番のモデルの入力の組み立て。
//!
//! 規則の計算機の出力を、決まった次元のトークン（f32 の並び）に詰める。トークンは6種類：
//! 局（1つ）、各者（4つ。自分・下家・対面・上家の順）、捨て牌（捨てた牌1枚につき1つ。切られた順）、
//! 副露（副露1つにつき1つ）、牌の種類（34個）、候補（選べる行動1つにつき1つ）。
//!
//! 入力を作る関数は、観測とルールと対局の長さ（[`AiContext`]）だけを受け取る。見えない情報は使わない。
//! 値は決まった数（下の定数）で割って、おおよそ0〜1にそろえる。データから測った値では割らない。
//! トークンの種類ごとに、名前の付いたまとまり（名前、始まり、長さ）の一覧（`*_GROUPS`）を持つ。
//! Python の側で、まとまりごとに入力から外せるようにするため（外すときは、その範囲を0にする）。

use crate::action::{Action, ActionType};
use crate::ai::candidates::{CandidateBase, call_options_in, discard_options_in, kan_options_in};
use crate::ai::conditions::{ConditionTable, Situation};
use crate::ai::danger::{ComboCounts, danger_combos};
use crate::ai::hand_state::{HandState, remaining_counts, tile_counts};
use crate::ai::river::{
    HARAI_DIM, harai_table, hard_shape_marks, own_furiten, safe_counts, visible_combos,
};
use crate::ai::schedule::round_schedule;
use crate::ai::shape::{ShapeCache, shape_report};
use crate::ai::tokens::AiContext;
use crate::ai::value::{ValueContext, draw_yaku, tenpai_values};
use crate::observation::Observation;
use crate::types::{Meld, MeldType, TILE_MAX, is_red_five};

/// 点数（持ち点・点差）を割る数。
pub const SCORE_UNIT: f32 = 10000.0;
/// 牌の枚数を割る数。
pub const COUNT_UNIT: f32 = 4.0;
/// 5つの形（両面・嵌張・辺張・シャンポン・単騎）のコンボ数の最大。それぞれ、この数で割る。
pub const COMBO_MAX: [f32; 5] = [32.0, 16.0, 16.0, 6.0, 4.0];
/// 点数の段を割る数（条件計算機の、1つの「誰が、誰から」の段の数）。
pub const TIER_UNIT: f32 = 22.0;
/// 巡目（捨て牌の数）を割る数。
pub const TURN_UNIT: f32 = 24.0;
/// 残りのツモの数を割る数。
pub const DRAW_UNIT: f32 = 18.0;
/// 残りの牌山を割る数。
pub const WALL_UNIT: f32 = 70.0;
/// 向聴数を割る数。
pub const SHANTEN_UNIT: f32 = 6.0;
/// 手全体の取り方の数を割る数。
pub const COMBO_COUNT_UNIT: f32 = 100.0;
/// 候補のトークンに入れる、手全体の取り方の数（向聴数の小さい順）。
pub const TOP_COMBOS: usize = 8;
/// 候補のトークンに入れる、最短でない（向聴数がいちばん小さい取り方より遠い）取り方の数。
pub const FAR_COMBOS: usize = 8;
/// 取り方1つの値の数（まとまりの数6、過不足、雀頭の候補、向聴数、弱いブロックの残り枚数、あるか）。
const COMBO_DIM: usize = 11;

/// 名前の付いたまとまり（名前、始まり、長さ）。
pub type Groups = &'static [(&'static str, usize, usize)];

pub const ROUND_DIM: usize = 62;
pub const ROUND_GROUPS: Groups = &[("situation", 0, 49), ("progress", 49, 11), ("dora", 60, 2)];
pub const PLAYER_DIM: usize = 85;
pub const PLAYER_GROUPS: Groups = &[("seat", 0, 17), ("conditions", 17, 68)];
pub const DISCARD_DIM: usize = 65;
pub const DISCARD_GROUPS: Groups = &[("tile", 0, 45), ("danger", 45, 20)];
pub const MELD_DIM: usize = 82;
pub const MELD_GROUPS: Groups = &[("meld", 0, 82)];
pub const KIND_DIM: usize = 135;
pub const KIND_GROUPS: Groups = &[
    ("kind", 0, 39),
    ("danger", 39, 15),
    ("hard_shape", 54, 3),
    ("harai", 57, 69),
    ("visible", 126, 5),
    ("dora", 131, 4),
];
pub const CAND_DIM: usize = 692;
pub const CAND_GROUPS: Groups = &[
    ("action", 0, 115),
    ("state", 115, 9),
    ("waits", 124, 34),
    ("draws", 158, 15),
    ("draw_tiles", 173, 102),
    ("dora", 275, 1),
    ("points", 276, 170),
    ("danger", 446, 15),
    ("safe", 461, 4),
    ("visible", 465, 10),
    ("combos", 475, 177),
    ("riichi_conditions", 652, 40),
];
/// 候補の手全体の取り方のうち、いちばん向聴数の小さいもののブロックの位置（色4 × 種類7 × 9）と、
/// 副露の面子の位置（色4 × 順子・刻子 × 9）。1バイトの整数。手の進行を読むモデルが使う。
pub const BLOCK_DIM: usize = 2 * 4 * 7 * 9 + 4 * 2 * 9;

/// 候補の行動の種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandKind {
    Discard = 0,
    RiichiDiscard = 1,
    Ankan = 2,
    Kakan = 3,
    Kyushu = 4,
    Pass = 5,
    ChiDiscard = 6,
    PonDiscard = 7,
    Daiminkan = 8,
    /// ツモでアガる。手の値は、引いた牌を除いた13枚で数える。
    Tsumo = 9,
    /// ロンでアガる。手の値は、今の13枚で数える。
    Ron = 10,
}
pub const CAND_KINDS: usize = 11;

/// 候補1つ。`first` を本体に渡し、`second`（あれば）をそのあとに切る（リーチして切る、鳴いて切る）。
#[derive(Debug, Clone)]
pub struct Candidate {
    pub kind: CandKind,
    pub first: Action,
    pub second: Option<u8>,
}

/// 1つの観測の入力。トークンは行ごとに並べた f32、`blocks` は候補ごとの1バイトの整数。
pub struct Inputs {
    pub round: Vec<f32>,
    pub players: Vec<f32>,
    pub discards: Vec<f32>,
    pub n_discards: usize,
    pub melds: Vec<f32>,
    pub n_melds: usize,
    pub kinds: Vec<f32>,
    pub candidates: Vec<Candidate>,
    pub cand: Vec<f32>,
    pub blocks: Vec<u8>,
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

fn combos(out: &mut Vec<f32>, c: &ComboCounts) {
    for (v, m) in c.to_array().iter().zip(COMBO_MAX) {
        out.push(*v as f32 / m);
    }
}

/// 自分から見た席の並び（0＝自分、1＝下家、2＝対面、3＝上家）。
fn rel(seat: usize, me: usize) -> usize {
    (seat + 4 - me) % 4
}

/// 本体の対局の長さの番号（1＝東風戦、2＝半荘戦。それ以外は1局だけ）。
fn length_index(game_mode: u8) -> Option<usize> {
    match game_mode {
        1 => Some(0),
        2 => Some(1),
        _ => None,
    }
}

fn situation(obs: &Observation, game_mode: u8, scores: [i32; 4], sticks: u32) -> Situation {
    Situation {
        scores,
        oya: obs.oya,
        round_wind: obs.round_wind,
        honba: obs.honba,
        sticks,
        game_mode,
    }
}

/// いまの点数での、席 `seat` から見た着順・点差・境目（条件計算機）を詰める（68個）。
/// 各着順（1〜4着）の人との点差4、「誰が、誰から」16通りの、着順が上がる・下がる最小の点数の段と
/// あるかの印（16 × 4）。流局のまとまりは使わない。
fn condition_view(out: &mut Vec<f32>, table: &ConditionTable, seat: usize) {
    let scores = table.situation.scores;
    let order = crate::ranking::seat_order(&scores);
    for &s in order.iter() {
        out.push((scores[s] - scores[seat]) as f32 / SCORE_UNIT);
    }
    let view = table.seat_view(seat as u8);
    for g in 0..16 {
        for row in [view.up[g], view.down[g]] {
            match row {
                Some(i) => {
                    out.push((table.rows[i].tier as f32 + 1.0) / TIER_UNIT);
                    out.push(1.0);
                }
                None => out.extend([0.0, 0.0]),
            }
        }
    }
}

/// 局のトークン（[`ROUND_DIM`]）。
fn round_token(obs: &Observation, ctx: &AiContext, table: &ConditionTable) -> Vec<f32> {
    let me = obs.player_id as usize;
    let rule = ctx.rule;
    let mut t = Vec::with_capacity(ROUND_DIM);
    // situation（49）
    for k in 0..4 {
        let s = (me + k) % 4;
        t.push((obs.scores[s] - rule.starting_score) as f32 / SCORE_UNIT);
    }
    for k in 0..4 {
        let s = (me + k) % 4;
        onehot(&mut t, 4, Some(table.current_ranks[s] as usize - 1));
    }
    for a in 0..4 {
        for b in a + 1..4 {
            let (sa, sb) = ((me + a) % 4, (me + b) % 4);
            t.push((obs.scores[sa] - obs.scores[sb]) as f32 / SCORE_UNIT);
        }
    }
    onehot(&mut t, 4, Some(rel(obs.oya as usize, me)));
    onehot(&mut t, 4, Some(obs.round_wind as usize));
    let sch = round_schedule(ctx.game_mode, obs.round_wind, obs.oya, rule);
    t.push(sch.remaining.min(8) as f32 / 8.0);
    for k in 0..4 {
        t.push(sch.dealer_turns[(me + k) % 4] as f32 / 3.0);
    }
    flag(&mut t, sch.in_extension);
    t.push(sch.extension_left.unwrap_or(0) as f32 / 4.0);
    t.push(obs.honba as f32 / 5.0);
    t.push(obs.riichi_sticks as f32 / 4.0);
    onehot(&mut t, 2, length_index(ctx.game_mode));
    onehot(&mut t, 4, Some(me));
    // progress（11）
    let p = crate::ai::progress::round_progress(obs);
    t.push(p.wall_remaining as f32 / WALL_UNIT);
    for k in 0..4 {
        t.push(p.remaining_draws[(me + k) % 4] as f32 / DRAW_UNIT);
    }
    onehot(&mut t, 4, Some(rel(p.haitei_seat as usize, me)));
    t.push(obs.discards[me].len() as f32 / TURN_UNIT);
    t.push(obs.discards.iter().map(Vec::len).sum::<usize>() as f32 / (4.0 * TURN_UNIT));
    // dora（2）：ドラ表示牌の枚数と、赤5がドラになるルールか。赤の印は、赤5が見えるまで、どこにも出ない。
    // この印がないと、赤のある局とない局が、同じ場面に見える（5の周りの価値を、使い分けられない）
    t.push(obs.dora_indicators.len() as f32 / 5.0);
    flag(&mut t, rule.aka_dora);
    debug_assert_eq!(t.len(), ROUND_DIM);
    t
}

/// 各者のトークン（[`PLAYER_DIM`] × 4。自分・下家・対面・上家）。
fn player_tokens(obs: &Observation, table: &ConditionTable) -> Vec<f32> {
    let me = obs.player_id as usize;
    let p = crate::ai::progress::round_progress(obs);
    let mut t = Vec::with_capacity(PLAYER_DIM * 4);
    for k in 0..4 {
        let s = (me + k) % 4;
        let start = t.len();
        // seat（17）
        t.push((obs.scores[s] - 25000) as f32 / SCORE_UNIT);
        onehot(&mut t, 4, Some(table.current_ranks[s] as usize - 1));
        flag(&mut t, s == obs.oya as usize);
        onehot(&mut t, 4, Some(rel(s, obs.oya as usize)));
        flag(&mut t, obs.riichi_declared[s]);
        flag(&mut t, obs.ippatsu[s]);
        flag(&mut t, obs.melds[s].iter().all(|m| !m.opened));
        t.push(obs.melds[s].len() as f32 / 4.0);
        t.push(obs.discards[s].len() as f32 / TURN_UNIT);
        t.push(p.remaining_draws[s] as f32 / DRAW_UNIT);
        flag(&mut t, k == 0);
        // conditions（68）
        condition_view(&mut t, table, s);
        debug_assert_eq!(t.len() - start, PLAYER_DIM);
    }
    t
}

/// 捨て牌のトークン（[`DISCARD_DIM`]。捨てた牌1枚につき1つ、切られた順）。
fn discard_tokens(obs: &Observation, ctx: &AiContext) -> (Vec<f32>, usize) {
    let me = obs.player_id as usize;
    let mut t = Vec::with_capacity(DISCARD_DIM * obs.river.len());
    let mut per_seat = [0usize; 4];
    for (n, r) in obs.river.iter().enumerate() {
        let s = r.seat as usize;
        let index = per_seat[s];
        per_seat[s] += 1;
        let start = t.len();
        // tile（45）
        onehot(&mut t, 4, Some(rel(s, me)));
        onehot(&mut t, 34, Some(r.tile as usize / 4));
        flag(&mut t, is_red_five(r.tile, ctx.rule.aka_dora));
        t.push(index as f32 / TURN_UNIT);
        t.push(n as f32 / (4.0 * TURN_UNIT));
        flag(&mut t, r.tsumogiri);
        let decl = obs.riichi_discard_counts[s].map(|c| c[s]);
        flag(&mut t, decl.is_some_and(|c| c >= 1 && index == c - 1));
        flag(&mut t, decl.is_some_and(|c| index >= c));
        let called = obs.melds.iter().enumerate().any(|(o, ms)| {
            o != s
                && ms
                    .iter()
                    .any(|m| m.from_who == s as i8 && m.called_tile == Some(r.tile))
        });
        flag(&mut t, called);
        // danger（20）：当たる側を自分から見た並びに直す（切った本人の所は0）。
        let mut by_target = [ComboCounts::default(); 4];
        for (j, c) in r.danger.iter().enumerate() {
            by_target[rel((s + 1 + j) % 4, me)] = *c;
        }
        for (k, c) in by_target.iter().enumerate() {
            if rel(s, me) == k {
                t.extend([0.0; 5]);
            } else {
                combos(&mut t, c);
            }
        }
        debug_assert_eq!(t.len() - start, DISCARD_DIM);
    }
    (t, obs.river.len())
}

fn meld_type_index(m: &Meld) -> usize {
    match m.meld_type {
        MeldType::Chi => 0,
        MeldType::Pon => 1,
        MeldType::Daiminkan => 2,
        MeldType::Ankan => 3,
        MeldType::Kakan => 4,
    }
}

/// 副露のトークン（[`MELD_DIM`]。副露1つにつき1つ）。
fn meld_tokens(obs: &Observation, ctx: &AiContext) -> (Vec<f32>, usize) {
    let me = obs.player_id as usize;
    let mut t = Vec::new();
    let mut n = 0;
    for k in 0..4 {
        let s = (me + k) % 4;
        for m in &obs.melds[s] {
            let start = t.len();
            onehot(&mut t, 4, Some(k));
            onehot(&mut t, 5, Some(meld_type_index(m)));
            let counts = tile_counts(m.tiles.iter().copied());
            t.extend(counts.iter().map(|&c| c as f32 / COUNT_UNIT));
            onehot(&mut t, 34, m.called_tile.map(|c| c as usize / 4));
            onehot(
                &mut t,
                4,
                (m.from_who >= 0 && m.opened).then(|| rel(m.from_who as usize, me)),
            );
            flag(
                &mut t,
                m.tiles.iter().any(|&x| is_red_five(x, ctx.rule.aka_dora)),
            );
            debug_assert_eq!(t.len() - start, MELD_DIM);
            n += 1;
        }
    }
    (t, n)
}

/// 牌の種類のトークン（[`KIND_DIM`] × 34）。
fn kind_tokens(
    obs: &Observation,
    ctx: &AiContext,
    base: &CandidateBase,
    danger: &[[ComboCounts; 3]; TILE_MAX],
) -> Vec<f32> {
    let me = obs.player_id as usize;
    let hand = tile_counts(base.hand.iter().copied());
    let hard = hard_shape_marks(obs);
    let harai = harai_table(&obs.river, me);
    let visible = visible_combos(obs, ctx.rule);
    let mut dora = [0u8; TILE_MAX];
    for &d in &base.dora_indicators {
        dora[crate::types::standard_next_dora_tile(d / 4) as usize] += 1;
    }
    let red_seen: Vec<u8> = obs
        .discards
        .iter()
        .flatten()
        .map(|&x| x as u8)
        .chain(
            obs.melds
                .iter()
                .flatten()
                .flat_map(|m| m.tiles.iter().copied()),
        )
        .chain(base.hand.iter().copied())
        .chain(base.dora_indicators.iter().copied())
        .filter(|&x| is_red_five(x, ctx.rule.aka_dora))
        .collect();
    let mut t = Vec::with_capacity(KIND_DIM * TILE_MAX);
    for k in 0..TILE_MAX {
        let start = t.len();
        // kind（39）
        onehot(&mut t, 34, Some(k));
        t.push(base.seen[k] as f32 / COUNT_UNIT);
        t.push(hand[k] as f32 / COUNT_UNIT);
        t.push(4u8.saturating_sub(base.seen[k]) as f32 / COUNT_UNIT);
        flag(&mut t, red_seen.iter().any(|&x| x as usize / 4 == k));
        flag(
            &mut t,
            obs.discards[me].iter().any(|&x| x as usize / 4 == k),
        );
        // danger（15）
        for c in &danger[k] {
            combos(&mut t, c);
        }
        // hard_shape（3）
        for marks in &hard {
            flag(&mut t, marks[k]);
        }
        // harai（69）
        for table in &harai {
            t.extend(table[k].iter().map(|&v| v as f32 / COUNT_UNIT));
        }
        // visible（5）
        combos(&mut t, &visible[k]);
        // dora（4）
        onehot(&mut t, 4, Some((dora[k] as usize).min(3)));
        debug_assert_eq!(t.len() - start, KIND_DIM, "harai dim {HARAI_DIM}");
    }
    t
}

/// 候補1つの元（手と副露と手の状態、切る牌）。
struct Raw {
    cand: Candidate,
    hand: Vec<u8>,
    melds: Vec<Meld>,
    state: HandState,
    discarded: Option<u8>,
    tsumogiri: bool,
    called: Option<u8>,
    consumed: Vec<u8>,
}

/// 選べる行動を、1つの並び（候補）にする。アガリ（ツモ・ロン）も、候補の1つとして入れる
/// （アガるか見送るかは、行動を選ぶモデルが決める）。
fn raw_candidates(base: &CandidateBase) -> Vec<Raw> {
    let legal = base.obs.legal_actions_method();
    let has = |t: ActionType| legal.iter().any(|a| a.action_type == t);
    let find = |t: ActionType| legal.iter().find(|a| a.action_type == t).cloned();
    let mut out = Vec::new();
    // 今の手のまま（何も切らない）候補：ロン、ロンだけができるときの見送り。
    let as_is = |kind, first: Action| Raw {
        cand: Candidate {
            kind,
            first: first.clone(),
            second: None,
        },
        hand: base.hand.clone(),
        melds: base.melds.clone(),
        state: base.hand_state(&base.hand, &base.melds),
        discarded: None,
        tsumogiri: false,
        called: first.tile.filter(|_| kind == CandKind::Ron),
        consumed: vec![],
    };
    let ron = find(ActionType::Ron);
    let calls = call_options_in(base);
    if calls.is_empty()
        && let Some(r) = ron.clone()
    {
        // 鳴けないがロンはできる：ロンと見送りの2つ。
        if let Some(pass) = find(ActionType::Pass) {
            out.push(as_is(CandKind::Pass, pass));
        }
        out.push(as_is(CandKind::Ron, r));
        return out;
    }
    if !calls.is_empty() {
        for c in calls {
            let kind = match c.call.action_type {
                ActionType::Chi => CandKind::ChiDiscard,
                ActionType::Pon => CandKind::PonDiscard,
                ActionType::Daiminkan => CandKind::Daiminkan,
                _ => CandKind::Pass,
            };
            out.push(Raw {
                cand: Candidate {
                    kind,
                    first: c.call.clone(),
                    second: c.discard,
                },
                discarded: c.discard,
                tsumogiri: false,
                called: c.call.tile.filter(|_| kind != CandKind::Pass),
                consumed: c.call.consume_tiles.clone(),
                hand: c.hand,
                melds: c.melds,
                state: c.state,
            });
        }
        if let Some(r) = ron {
            out.push(as_is(CandKind::Ron, r));
        }
        return out;
    }
    if !has(ActionType::Discard) && !has(ActionType::Riichi) {
        return out;
    }
    let riichi = legal
        .iter()
        .find(|a| a.action_type == ActionType::Riichi)
        .cloned();
    for d in discard_options_in(base) {
        let tile = d.action.tile;
        let raw = |kind, first, second| Raw {
            cand: Candidate {
                kind,
                first,
                second,
            },
            hand: d.hand.clone(),
            melds: d.melds.clone(),
            state: d.state.clone(),
            discarded: tile,
            tsumogiri: d.tsumogiri,
            called: None,
            consumed: vec![],
        };
        if has(ActionType::Discard) {
            out.push(raw(CandKind::Discard, d.action.clone(), None));
        }
        if let Some(r) = riichi.as_ref().filter(|_| d.state.riichi_possible) {
            out.push(raw(CandKind::RiichiDiscard, r.clone(), tile));
        }
    }
    for k in kan_options_in(base) {
        let kind = if k.action.action_type == ActionType::Ankan {
            CandKind::Ankan
        } else {
            CandKind::Kakan
        };
        out.push(Raw {
            cand: Candidate {
                kind,
                first: k.action.clone(),
                second: None,
            },
            hand: k.hand,
            melds: k.melds,
            state: k.state,
            discarded: None,
            tsumogiri: false,
            called: None,
            consumed: k.action.consume_tiles.clone(),
        });
    }
    if let Some(a) = legal
        .iter()
        .find(|a| a.action_type == ActionType::KyushuKyuhai)
    {
        // 九種九牌は手を崩さずに流す。手の値は、引いた牌を除いた13枚で数える。
        let drawn: Vec<u8> = base
            .obs
            .drawn_tile
            .or(base.hand.last().copied())
            .into_iter()
            .collect();
        let hand = crate::ai::candidates::remove_tiles(&base.hand, &drawn);
        let state = base.hand_state(&hand, &base.melds);
        out.push(Raw {
            cand: Candidate {
                kind: CandKind::Kyushu,
                first: a.clone(),
                second: None,
            },
            hand,
            melds: base.melds.clone(),
            state,
            discarded: None,
            tsumogiri: false,
            called: None,
            consumed: vec![],
        });
    }
    if let Some(a) = find(ActionType::Tsumo) {
        // ツモでアガる。手の値は、引いた牌を除いた13枚で数える。
        let drawn: Vec<u8> = base
            .obs
            .drawn_tile
            .or(base.hand.last().copied())
            .into_iter()
            .collect();
        let hand = crate::ai::candidates::remove_tiles(&base.hand, &drawn);
        let state = base.hand_state(&hand, &base.melds);
        out.push(Raw {
            cand: Candidate {
                kind: CandKind::Tsumo,
                first: a,
                second: None,
            },
            hand,
            melds: base.melds.clone(),
            state,
            discarded: None,
            tsumogiri: false,
            called: None,
            consumed: vec![],
        });
    }
    out
}

/// 候補のトークン（[`CAND_DIM`]）と、ブロックの位置（[`BLOCK_DIM`]）。
#[allow(clippy::too_many_arguments)]
fn cand_token(
    r: &Raw,
    base: &CandidateBase,
    ctx: &AiContext,
    danger: &[[ComboCounts; 3]; TILE_MAX],
    visible: &[ComboCounts; TILE_MAX],
    furiten0: &[bool; TILE_MAX],
    cache: &mut ShapeCache,
    vc: &ValueContext,
    riichi_view: &[f32],
    draw_max_shanten: Option<i8>,
) -> (Vec<f32>, Vec<u8>) {
    let mut t = Vec::with_capacity(CAND_DIM);
    // action（115）
    onehot(&mut t, CAND_KINDS, Some(r.cand.kind as usize));
    onehot(&mut t, 34, r.discarded.map(|x| x as usize / 4));
    flag(&mut t, r.discarded.is_some_and(|x| base.red(x)));
    flag(&mut t, r.tsumogiri);
    onehot(&mut t, 34, r.called.map(|x| x as usize / 4));
    let consumed = tile_counts(r.consumed.iter().copied());
    t.extend(consumed.iter().map(|&c| c as f32 / COUNT_UNIT));
    debug_assert_eq!(t.len(), 115);

    let hand_counts = tile_counts(r.hand.iter().copied());
    let meld_counts = tile_counts(r.melds.iter().flat_map(|m| m.tiles.iter().copied()));
    let remaining = remaining_counts(&hand_counts, &meld_counts, &base.seen);
    let mut furiten = *furiten0;
    if let Some(x) = r.discarded {
        furiten[x as usize / 4] = true;
    }
    let thirteen = r.hand.len() % 3 == 1;
    let report = thirteen.then(|| {
        shape_report(
            &r.hand,
            &r.melds,
            &remaining,
            &furiten,
            cache,
            draw_max_shanten,
        )
    });
    let riichi_after = base.obs.riichi_declared[base.me] || r.cand.kind == CandKind::RiichiDiscard;
    // state（9）
    let forms = [&r.state.general, &r.state.chiitoitsu, &r.state.kokushi];
    for f in forms {
        t.push(f.shanten.map_or(1.0, |s| s.min(6) as f32 / SHANTEN_UNIT));
    }
    let tenpai = report.as_ref().is_some_and(|x| x.shanten == 0);
    flag(&mut t, tenpai);
    flag(&mut t, report.as_ref().is_some_and(|x| x.furiten));
    flag(&mut t, report.as_ref().is_some_and(|x| x.good_shape));
    flag(&mut t, r.melds.iter().all(|m| !m.opened));
    t.push(r.melds.len() as f32 / 4.0);
    flag(&mut t, riichi_after);
    // waits（34）：テンパイなら待ちの残り枚数、そうでなければ進む牌の残り枚数。
    let best_ukeire = forms
        .iter()
        .filter(|f| f.shanten.is_some())
        .min_by_key(|f| f.shanten)
        .map(|f| f.ukeire)
        .unwrap_or([0; TILE_MAX]);
    for k in 0..TILE_MAX {
        let v = match &report {
            Some(rep) if tenpai => {
                if rep.wait_kinds[k] {
                    remaining[k]
                } else {
                    0
                }
            }
            _ => best_ukeire[k],
        };
        t.push(v as f32 / COUNT_UNIT);
    }
    // draws（15）：進む・良くなる・進んで好形のテンパイ・テンパイのまま好形・役のあるテンパイになる牌の、
    // 種類の数・枚数・率。
    let draws = report.as_ref().and_then(|x| x.draws.as_ref());
    let unseen: u16 = remaining.iter().map(|&x| x as u16).sum::<u16>().max(1);
    let put_summary = |t: &mut Vec<f32>, kinds: u8, total: u16| {
        t.push(kinds as f32 / 34.0);
        t.push(total as f32 / 40.0);
        t.push(total as f32 / unseen as f32);
    };
    // draw_tiles（102）：引く牌の種類ごとの、進む牌か、良くなる牌（好形になるものを含む）か、
    // 役のあるテンパイになる牌か（どの牌を引けば良くなるかを、牌ごとに見る）。
    let mut tiles = [[0.0f32; 3]; TILE_MAX];
    match draws {
        Some(d) => {
            for &(kinds, total) in &d.summary {
                put_summary(&mut t, kinds, total);
            }
            let y = draw_yaku(&hand_counts, &r.melds, &remaining, d, cache, vc);
            put_summary(&mut t, y.summary[1].0, y.summary[1].1);
            for e in &d.entries {
                let k = e.tile as usize;
                tiles[k][0] = f32::from(u8::from(e.class & crate::ai::shape::ADVANCE != 0));
                // 良くなる牌：IMPROVE・GOOD_ADVANCE・GOOD_TENPAI のどれか（進んで好形になる牌は、進む牌とも重なる）
                tiles[k][1] = f32::from(u8::from(e.class & !crate::ai::shape::ADVANCE != 0));
                // 役ありのテンパイになる（すでに役ありのテンパイなら、それを保つ）牌
                tiles[k][2] = f32::from(u8::from(y.keep[k]));
            }
        }
        None => t.extend([0.0; 15]),
    }
    t.extend(tiles.iter().flatten());
    // dora（1）
    t.push(r.state.dora_count as f32 / 8.0);
    // points（170）：待ちの牌の種類ごとに、4通り（ロン・リーチなし、ロン・リーチ、ツモ・リーチなし、
    // ツモ・リーチ）の点数の段（なしは0）と、フリテンの印。
    let mut points = vec![0.0f32; 170];
    if tenpai {
        let riichi_possible = r.cand.kind == CandKind::RiichiDiscard;
        for w in tenpai_values(&r.hand, &r.melds, &remaining, &furiten, riichi_possible, vc) {
            let k = w.kind as usize;
            for (i, way) in w.ways.iter().enumerate() {
                if let Some(way) = way.filter(|x| x.yaku) {
                    points[k * 5 + i] = way.tier.map_or(1.0, |x| (x as f32 + 1.0) / TIER_UNIT);
                }
            }
            points[k * 5 + 4] = f32::from(u8::from(w.furiten));
        }
    }
    t.extend(points);
    // danger（15）
    match r.discarded {
        Some(x) => {
            for c in &danger[x as usize / 4] {
                combos(&mut t, c);
            }
        }
        None => t.extend([0.0; 15]),
    }
    // safe（4）
    let safe = safe_counts(&r.hand, danger);
    t.extend(safe.iter().map(|&x| x as f32 / 14.0));
    // visible（10）：待ちの牌の、自分の待ちの見え方の合計と最小。
    if tenpai {
        let waits: Vec<usize> = (0..TILE_MAX)
            .filter(|&k| report.as_ref().unwrap().wait_kinds[k])
            .collect();
        let mut sum = [0.0f32; 5];
        let mut min = [f32::MAX; 5];
        for &k in &waits {
            for (i, v) in visible[k].to_array().iter().enumerate() {
                let v = *v as f32 / COMBO_MAX[i];
                sum[i] += v;
                min[i] = min[i].min(v);
            }
        }
        t.extend(sum);
        t.extend(min.map(|x| if x == f32::MAX { 0.0 } else { x }));
    } else {
        t.extend([0.0; 10]);
    }
    // combos（177）：向聴数がいちばん小さい取り方を TOP_COMBOS 個、それより遠い取り方を FAR_COMBOS 個（遠回りの
    // 取り方も見えるように）と、取り方の総数。ブロックの位置は、いちばん近い取り方と、いちばん近い遠回りの取り方の2つ。
    let mut blocks = vec![0u8; BLOCK_DIM];
    let combos_list = report.as_ref().map(|x| x.combos.as_slice()).unwrap_or(&[]);
    let best = combos_list.first().map_or(0, |c| c.shanten);
    let near: Vec<_> = combos_list
        .iter()
        .filter(|c| c.shanten == best)
        .take(TOP_COMBOS)
        .collect();
    let far: Vec<_> = combos_list
        .iter()
        .filter(|c| c.shanten > best)
        .take(FAR_COMBOS)
        .collect();
    for (list, n) in [(&near, TOP_COMBOS), (&far, FAR_COMBOS)] {
        for i in 0..n {
            match list.get(i) {
                Some(c) => {
                    t.extend(c.counts.iter().map(|&x| x as f32 / 4.0));
                    t.push(c.surplus as f32 / 4.0);
                    t.push(c.jantou as f32 / 4.0);
                    t.push(c.shanten.max(0) as f32 / SHANTEN_UNIT);
                    t.push(c.weakest.map_or(0.0, |w| w.remaining as f32 / 8.0));
                    t.push(1.0);
                }
                None => t.extend([0.0; COMBO_DIM]),
            }
        }
    }
    t.push(combos_list.len() as f32 / COMBO_COUNT_UNIT);
    if let Some(rep) = &report {
        for (slot, c) in [near.first(), far.first()].into_iter().enumerate() {
            let Some(c) = c else { continue };
            for color in 0..4 {
                let pos = rep.splits[color][c.picks[color]].positions();
                for (kind, row) in pos.iter().enumerate() {
                    for (i, &v) in row.iter().enumerate() {
                        blocks[slot * 4 * 7 * 9 + (color * 7 + kind) * 9 + i] = v;
                    }
                }
            }
        }
        for (color, kinds) in rep.melds.iter().enumerate() {
            for (kind, row) in kinds.iter().enumerate() {
                for (i, &v) in row.iter().enumerate() {
                    blocks[2 * 4 * 7 * 9 + (color * 2 + kind) * 9 + i] = v;
                }
            }
        }
    }
    // riichi_conditions（40）：リーチ棒を出した後の、自分の着順・点差・境目（リーチして切る候補だけ）。
    if r.cand.kind == CandKind::RiichiDiscard {
        t.extend_from_slice(riichi_view);
    } else {
        t.extend(std::iter::repeat_n(0.0, 40));
    }
    debug_assert_eq!(t.len(), CAND_DIM);
    let _ = ctx;
    (t, blocks)
}

/// 観測 `obs` の入力をすべて作る。`draw_max_shanten` は、1枚引いて変わる範囲を数える手を向聴数で絞る
/// （None なら絞らない）。
pub fn build_inputs(obs: &Observation, ctx: &AiContext, draw_max_shanten: Option<i8>) -> Inputs {
    let me = obs.player_id as usize;
    let base = CandidateBase::new(obs, ctx);
    let table = ConditionTable::new(
        situation(obs, ctx.game_mode, obs.scores, obs.riichi_sticks),
        ctx.rule,
    );
    let danger = danger_combos(obs, ctx.rule);
    let visible = visible_combos(obs, ctx.rule);
    let furiten = own_furiten(obs, ctx.rule);
    let vc = ValueContext::new(&base, ctx.game_mode);
    let (discards, n_discards) = discard_tokens(obs, ctx);
    let (melds, n_melds) = meld_tokens(obs, ctx);
    let raws = raw_candidates(&base);
    // リーチ棒を出した後の、自分の着順（4）・各着順の人との点差（4）・「誰が、誰から」16通りの、自分の
    // 着順が上がる最小の点数の段と、下がる最小の点数の段（16 × 2）。合わせて40。
    let riichi_view = if raws.iter().any(|r| r.cand.kind == CandKind::RiichiDiscard) {
        let mut scores = obs.scores;
        scores[me] -= 1000;
        let t2 = ConditionTable::new(
            situation(obs, ctx.game_mode, scores, obs.riichi_sticks + 1),
            ctx.rule,
        );
        let mut v = Vec::with_capacity(40);
        onehot(&mut v, 4, Some(t2.current_ranks[me] as usize - 1));
        let order = crate::ranking::seat_order(&scores);
        for &s in order.iter().take(4) {
            v.push((scores[s] - scores[me]) as f32 / SCORE_UNIT);
        }
        let view = t2.seat_view(me as u8);
        for g in 0..16 {
            let tier = |row: Option<usize>| {
                row.map_or(0.0, |i| (t2.rows[i].tier as f32 + 1.0) / TIER_UNIT)
            };
            v.push(tier(view.up[g]));
            v.push(tier(view.down[g]));
        }
        debug_assert_eq!(v.len(), 40);
        v
    } else {
        vec![0.0; 40]
    };
    let mut cache = ShapeCache::default();
    let mut cand = Vec::with_capacity(CAND_DIM * raws.len());
    let mut blocks = Vec::with_capacity(BLOCK_DIM * raws.len());
    for r in &raws {
        let (t, b) = cand_token(
            r,
            &base,
            ctx,
            &danger,
            &visible,
            &furiten,
            &mut cache,
            &vc,
            &riichi_view,
            draw_max_shanten,
        );
        cand.extend(t);
        blocks.extend(b);
    }
    Inputs {
        round: round_token(obs, ctx, &table),
        players: player_tokens(obs, &table),
        discards,
        n_discards,
        melds,
        n_melds,
        kinds: kind_tokens(obs, ctx, &base, &danger),
        candidates: raws.into_iter().map(|r| r.cand).collect(),
        cand,
        blocks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn covers(groups: Groups, dim: usize) {
        let mut at = 0;
        for &(_, start, len) in groups {
            assert_eq!(start, at);
            at += len;
        }
        assert_eq!(at, dim);
    }

    #[test]
    fn groups_cover_each_token() {
        covers(ROUND_GROUPS, ROUND_DIM);
        covers(PLAYER_GROUPS, PLAYER_DIM);
        covers(DISCARD_GROUPS, DISCARD_DIM);
        covers(MELD_GROUPS, MELD_DIM);
        covers(KIND_GROUPS, KIND_DIM);
        covers(CAND_GROUPS, CAND_DIM);
    }
}
