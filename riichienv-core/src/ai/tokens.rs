//! 第1段階のトークン（局・各者・切る候補・鳴きの候補・カンの候補）を作る。
//!
//! 中身と並びは「対局AI 設計メモ」の表のとおり。入力は、そのプレイヤーの観測
//! （見えている事実だけ）と、遊んでいるルール・対局の長さである。
//!
//! - 正規化は、表で決まっているもの（0か1、2のマイナス s 乗、÷34、÷136、÷70、
//!   待ちの種類ごとの最大の値、ドラの理論上の上限）をここで行う。
//! - 対局のデータから分布を測って決める正規化（供託・本場・持ち点）は、まだ値が
//!   決まっていないため、生の値（持ち点は開始点との差）を入れ、学習の側で割る。
//! - 押し度（押し引きモデルの出力）と宣言の種類（呼ぶ場面で決まる）は、ここでは
//!   入れず、学習の側で候補のトークンすべてに足す。

use std::collections::HashSet;

use crate::action::{Action, ActionType};
use crate::ai::danger::{ComboCounts, danger_combos};
use crate::ai::hand_state::{
    HandState, HandStateContext, ShapeState, compute_hand_state, seen_counts,
};
use crate::observation::Observation;
use crate::rule::{GameRule, KanDora};
use crate::state::game_mode::last_round_wind;
use crate::types::{Meld, MeldType, TILE_MAX, Wind, is_red_five};

/// 局のトークンの次元。
pub const ROUND_DIM: usize = 49;
/// 各者のトークンの次元。
pub const PLAYER_DIM: usize = 17;
/// 手の状態の次元（手の形114・ドラの枚数1・リーチ可能1・役のつくアガリ牌72）。
pub const HAND_STATE_DIM: usize = 188;
/// 切る候補のトークンの次元（押し度を足すと240）。
pub const DISCARD_DIM: usize = 239;
/// 鳴きの候補のトークンの次元（押し度を足すと283）。
pub const CALL_DIM: usize = 282;
/// カンの候補のトークンの次元（押し度と宣言の種類を足すと228）。
pub const KAN_DIM: usize = 224;

/// 遊んでいる対局の設定。AIはプリセットごとに作るため、ルールと対局の長さは既知である。
#[derive(Debug, Clone, Copy)]
pub struct AiContext<'a> {
    pub rule: &'a GameRule,
    /// 対局の長さ（0・3：1局だけ、1・4：東風戦、2・5：半荘戦）。
    pub game_mode: u8,
}

/// 切る候補：切り方（打牌の行動）と、そのトークン。
#[derive(Debug, Clone)]
pub struct DiscardCandidate {
    pub action: Action,
    /// ツモ切りの候補か。mjai の牌譜では同じ種類の牌が同じ番号になり、手出しとツモ切りが
    /// 行動の番号では区別できないため、候補として持たせる。
    pub tsumogiri: bool,
    pub token: Vec<f32>,
}

/// 鳴きの候補：鳴き方（見送りならパスの行動）、鳴いた後に切る牌、そのトークン。
#[derive(Debug, Clone)]
pub struct CallCandidate {
    pub call: Action,
    /// 鳴いた後に切る牌。見送りと大明槓では None。
    pub discard: Option<u8>,
    pub token: Vec<f32>,
}

/// カンの候補：カンの行動と、そのトークン。
#[derive(Debug, Clone)]
pub struct KanCandidate {
    pub action: Action,
    pub token: Vec<f32>,
}

/// ドラの枚数（ドラである牌の枚数）の理論上の上限。
///
/// - カンドラがあるとき：手の状態（切った後の形）で牌がいちばん多いのは、槓子4つと手牌1枚の
///   17枚。表示牌は5枚まで増え、5種類の牌がドラになりうるので、17枚すべてがドラになりうる。
/// - カンドラがないとき：ドラは1種類で4枚。赤ドラがあれば、ほかの種類の赤5の3枚を足せる。
pub fn theoretical_max_dora(rule: &GameRule) -> u8 {
    if rule.kan_dora != KanDora::Disabled {
        17
    } else if rule.aka_dora {
        4 + 3
    } else {
        4
    }
}

/// 親が流れ続けた場合に、この局より後に来る局の親（席の番号）を順に並べる。
/// 1局だけの対局、オーラス、延長（西入など）では空になる。
pub fn future_dealers(game_mode: u8, round_wind: u8, oya: u8) -> Vec<u8> {
    let Some(last) = last_round_wind(game_mode) else {
        return Vec::new();
    };
    let total = (last as usize + 1) * 4;
    let current = round_wind as usize * 4 + oya as usize;
    (current + 1..total).map(|k| (k % 4) as u8).collect()
}

/// 局のトークン（49次元）。
pub fn round_token(obs: &Observation, ctx: &AiContext) -> Vec<f32> {
    let mut t = Vec::with_capacity(ROUND_DIM);
    let remaining = future_dealers(ctx.game_mode, obs.round_wind, obs.oya).len();
    push_one_hot(&mut t, remaining.min(7), 8);
    push_one_hot(&mut t, obs.round_wind as usize % 4, 4);
    t.push(obs.riichi_sticks as f32);
    t.push(obs.honba as f32);
    t.push(obs.wall_remaining as f32 / 70.0);
    let mut indicators = [0f32; TILE_MAX];
    for &d in &obs.dora_indicators {
        indicators[(d / 4) as usize] += 1.0;
    }
    t.extend(indicators);
    debug_assert_eq!(t.len(), ROUND_DIM);
    t
}

/// 各者のトークン（17次元 × 4人）。自分・下家・対面・上家の順に並べる。
pub fn player_tokens(obs: &Observation, ctx: &AiContext) -> Vec<Vec<f32>> {
    let me = obs.player_id as usize;
    let future = future_dealers(ctx.game_mode, obs.round_wind, obs.oya);
    // この後誰も鳴かずに順番どおりツモが進んだ場合に、最後の1枚を引く人。
    let haitei = (obs.current_player as usize + obs.wall_remaining as usize) % 4;
    (0..4)
        .map(|rel| {
            let seat = (me + rel) % 4;
            let mut t = Vec::with_capacity(PLAYER_DIM);
            t.push((obs.scores[seat] - ctx.rule.starting_score) as f32);
            push_one_hot(&mut t, rel, 4);
            push_one_hot(&mut t, (seat + 4 - obs.oya as usize) % 4, 4);
            // 残りの親番の数：今の局も数える（今の親がアガれば親が続くため）。
            let current = usize::from(seat == obs.oya as usize);
            let later = future.iter().filter(|&&d| d as usize == seat).count();
            t.push((current + later) as f32);
            t.push(flag(obs.riichi_declared[seat]));
            t.push(flag(seat == haitei));
            t.push(flag(obs.ippatsu[seat]));
            t.extend(meld_counts(&obs.melds[seat]));
            debug_assert_eq!(t.len(), PLAYER_DIM);
            t
        })
        .collect()
}

/// 自分の手番（14枚）の切る候補。切り方（牌の種類・赤5か・ツモ切りか）が同じものは1つにまとめる。
pub fn discard_candidates(obs: &Observation, ctx: &AiContext) -> Vec<DiscardCandidate> {
    let view = View::new(obs, ctx);
    let me = obs.player_id as usize;
    let key = |t: u8| (t / 4, view.red(t));
    // 合法な打牌を、切る牌の（種類・赤5か）ごとにまとめる（並びは合法手の順）。
    let mut groups: Vec<((u8, bool), Vec<Action>)> = Vec::new();
    for action in obs.legal_actions_method() {
        if action.action_type != ActionType::Discard {
            continue;
        }
        let Some(tile) = action.tile else { continue };
        match groups.iter_mut().find(|(k, _)| *k == key(tile)) {
            Some((_, actions)) => actions.push(action),
            None => groups.push((key(tile), vec![action])),
        }
    }

    let mut out = Vec::new();
    for (group, actions) in groups {
        // 引いた牌がこの（種類・赤5か）で、合法に切れるなら、ツモ切りの候補がある。
        let drawn = obs
            .drawn_tile
            .filter(|&d| !obs.forced_tedashi && key(d) == group)
            .filter(|&d| actions.iter().any(|a| a.tile == Some(d)));
        let mut cuts: Vec<(Action, bool)> = Vec::new();
        match drawn {
            None => cuts.push((actions[0].clone(), false)),
            Some(d) => {
                let tsumogiri = actions.iter().find(|a| a.tile == Some(d)).unwrap();
                cuts.push((tsumogiri.clone(), true));
                // 手出しの候補：引いた牌と番号の違う写しが合法なら、それを切る。mjai の牌譜の
                // ように写しがすべて同じ番号なら、手に同じ（種類・赤5か）がもう1枚以上あり、
                // リーチの後（ツモ切りしかできない）でなければ、手出しとして切れる。
                if let Some(other) = actions.iter().find(|a| a.tile != Some(d)) {
                    cuts.push((other.clone(), false));
                } else {
                    let copies = view.hand.iter().filter(|&&t| key(t) == group).count();
                    let same_number = view
                        .hand
                        .iter()
                        .filter(|&&t| key(t) == group)
                        .all(|&t| t == d);
                    if copies >= 2 && same_number && !obs.riichi_declared[me] {
                        cuts.push((tsumogiri.clone(), false));
                    }
                }
            }
        }
        for (action, tsumogiri) in cuts {
            let tile = action.tile.unwrap();
            let hand = remove_tiles(&view.hand, &[tile]);
            let state = view.hand_state(&hand, &view.melds);
            let mut token = Vec::with_capacity(DISCARD_DIM);
            view.push_discard_mark(&mut token, Some((tile, tsumogiri)));
            view.push_hand_state(&mut token, &state);
            view.push_danger(&mut token, Some(tile));
            debug_assert_eq!(token.len(), DISCARD_DIM);
            out.push(DiscardCandidate {
                action,
                tsumogiri,
                token,
            });
        }
    }
    out
}

/// 他家の捨て牌に対する鳴きの候補。「この形で鳴いて、この牌を切る」の組み合わせを、鳴き方
/// ごとに切れる牌すべてについて並べ（喰い替えで切れない牌は除く）、大明槓と見送りを加える。
/// 鳴けないときは空。
pub fn call_candidates(obs: &Observation, ctx: &AiContext) -> Vec<CallCandidate> {
    let legal = obs.legal_actions_method();
    let is_call = |a: &Action| {
        matches!(
            a.action_type,
            ActionType::Chi | ActionType::Pon | ActionType::Daiminkan
        )
    };
    if !legal.iter().any(is_call) {
        return Vec::new();
    }
    let view = View::new(obs, ctx);
    let discarder = obs.current_player;
    let discarder_rel = (discarder as usize + 4 - view.me) % 4;
    let mut call_keys = HashSet::new();
    let mut out = Vec::new();

    for action in legal.iter().filter(|a| is_call(a)) {
        let Some(called) = action.tile else { continue };
        let consumed = &action.consume_tiles;
        let red = consumed.iter().any(|&t| view.red(t));
        let mut consumed_kinds: Vec<u8> = consumed.iter().map(|&t| t / 4).collect();
        consumed_kinds.sort();
        if !call_keys.insert((action.action_type, consumed_kinds, red)) {
            continue;
        }
        let hand_after = remove_tiles(&view.hand, consumed);
        let mut meld_tiles = consumed.clone();
        meld_tiles.push(called);
        meld_tiles.sort();
        let meld_type = match action.action_type {
            ActionType::Chi => MeldType::Chi,
            ActionType::Pon => MeldType::Pon,
            _ => MeldType::Daiminkan,
        };
        let mut melds = view.melds.clone();
        melds.push(Meld::new(
            meld_type,
            meld_tiles,
            true,
            discarder as i8,
            Some(called),
        ));

        if action.action_type == ActionType::Daiminkan {
            // 嶺上牌を引いてから切るため、切る牌は並べず、カンした後の手の状態を持つ。
            let state = view.hand_state(&hand_after, &melds);
            out.push(CallCandidate {
                call: action.clone(),
                discard: None,
                token: view.call_token(&state, None, action, discarder_rel),
            });
            continue;
        }

        let forbidden = ctx
            .rule
            .kuikae_forbidden_discards(action.action_type, called, consumed);
        let mut discard_keys = HashSet::new();
        for &discard in &hand_after {
            if forbidden.iter().any(|&f| f / 4 == discard / 4) {
                continue;
            }
            if !discard_keys.insert((discard / 4, view.red(discard))) {
                continue;
            }
            let hand = remove_tiles(&hand_after, &[discard]);
            let state = view.hand_state(&hand, &melds);
            out.push(CallCandidate {
                call: action.clone(),
                discard: Some(discard),
                token: view.call_token(&state, Some(discard), action, discarder_rel),
            });
        }
    }

    // 見送り：今の13枚の手の状態を持ち、切る牌はない。
    let pass = legal
        .iter()
        .find(|a| a.action_type == ActionType::Pass)
        .cloned()
        .unwrap_or_else(|| Action::new(ActionType::Pass, None, vec![], Some(obs.player_id)));
    let state = view.hand_state(&view.hand, &view.melds);
    out.push(CallCandidate {
        token: view.call_token(&state, None, &pass, discarder_rel),
        call: pass,
        discard: None,
    });
    out
}

/// 自分の手番の暗槓・加槓の候補。カンした後の手の状態と、カンの種類・カンする牌を持つ。
pub fn kan_candidates(obs: &Observation, ctx: &AiContext) -> Vec<KanCandidate> {
    let view = View::new(obs, ctx);
    let mut keys = HashSet::new();
    let mut out = Vec::new();
    for action in obs.legal_actions_method() {
        let (hand, melds, kind) = match action.action_type {
            ActionType::Ankan => {
                let mut tiles = action.consume_tiles.clone();
                tiles.sort();
                let kind = tiles[0] / 4;
                let hand = remove_tiles(&view.hand, &tiles);
                let mut melds = view.melds.clone();
                melds.push(Meld::new(MeldType::Ankan, tiles, false, -1, None));
                (hand, melds, kind)
            }
            ActionType::Kakan => {
                let Some(added) = action.tile else { continue };
                let kind = added / 4;
                let hand = remove_tiles(&view.hand, &[added]);
                let mut melds = view.melds.clone();
                if let Some(pon) = melds
                    .iter_mut()
                    .find(|m| m.meld_type == MeldType::Pon && m.tiles[0] / 4 == kind)
                {
                    pon.meld_type = MeldType::Kakan;
                    pon.tiles.push(added);
                    pon.tiles.sort();
                }
                (hand, melds, kind)
            }
            _ => continue,
        };
        if !keys.insert((action.action_type, kind)) {
            continue;
        }
        let state = view.hand_state(&hand, &melds);
        let mut token = Vec::with_capacity(KAN_DIM);
        view.push_hand_state(&mut token, &state);
        token.push(flag(action.action_type == ActionType::Ankan));
        token.push(flag(action.action_type == ActionType::Kakan));
        push_one_hot(&mut token, kind as usize, TILE_MAX);
        debug_assert_eq!(token.len(), KAN_DIM);
        out.push(KanCandidate { action, token });
    }
    out
}

/// 1つの観測から候補を作るための、共通の下ごしらえ。
struct View<'a> {
    obs: &'a Observation,
    rule: &'a GameRule,
    me: usize,
    hand: Vec<u8>,
    melds: Vec<Meld>,
    dora_indicators: Vec<u8>,
    seen: [u8; TILE_MAX],
    danger: [[ComboCounts; 3]; TILE_MAX],
    riichi_conditions_met: bool,
    max_dora: f32,
}

impl<'a> View<'a> {
    fn new(obs: &'a Observation, ctx: &AiContext<'a>) -> Self {
        let me = obs.player_id as usize;
        let hand: Vec<u8> = obs.hands[me].iter().map(|&t| t as u8).collect();
        let dora_indicators: Vec<u8> = obs.dora_indicators.iter().map(|&t| t as u8).collect();
        let seen = seen_counts(
            hand.iter().copied(),
            obs.discards.iter().flatten().map(|&t| t as u8),
            obs.melds.iter().flatten(),
            dora_indicators.iter().copied(),
        );
        // 手の形以外のリーチの条件は、今の残り牌山で判定する。見送り・カンの候補では、実際に
        // リーチを宣言するのは次のツモの後（見送りなら次の自分の手番、カンなら嶺上牌の後）なので、
        // その間に牌山がリーチできる境目を割る局面に限り、1でも実際にはリーチできない。
        let riichi_conditions_met = !obs.riichi_declared[me]
            && obs.scores[me] >= 1000
            && ctx.rule.riichi_allowed_with_drawable(obs.wall_remaining);
        Self {
            obs,
            rule: ctx.rule,
            me,
            hand,
            melds: obs.melds[me].clone(),
            dora_indicators,
            seen,
            danger: danger_combos(obs, ctx.rule),
            riichi_conditions_met,
            max_dora: theoretical_max_dora(ctx.rule) as f32,
        }
    }

    fn red(&self, tile: u8) -> bool {
        is_red_five(tile, self.rule.aka_dora)
    }

    fn hand_state(&self, hand: &[u8], melds: &[Meld]) -> HandState {
        let ctx = HandStateContext {
            rule: self.rule,
            seat_wind: Wind::from((self.me as u8 + 4 - self.obs.oya) % 4),
            round_wind: Wind::from(self.obs.round_wind),
            dora_indicators: &self.dora_indicators,
            seen_counts: &self.seen,
            riichi: self.obs.riichi_declared[self.me],
            double_riichi: false,
            riichi_conditions_met: self.riichi_conditions_met,
        };
        compute_hand_state(hand, melds, &ctx)
    }

    /// 手の状態（188次元）。
    fn push_hand_state(&self, t: &mut Vec<f32>, state: &HandState) {
        for shape in [&state.general, &state.chiitoitsu, &state.kokushi] {
            push_shape(t, shape);
        }
        t.push(state.dora_count as f32 / self.max_dora);
        t.push(flag(state.riichi_possible));
        t.extend(state.yaku_win_ron.iter().map(|&n| n as f32));
        t.push(state.yaku_win_ron_kinds() as f32 / 34.0);
        t.push(state.yaku_win_ron_total() as f32 / 136.0);
        t.extend(state.yaku_win_tsumo.iter().map(|&n| n as f32));
        t.push(state.yaku_win_tsumo_kinds() as f32 / 34.0);
        t.push(state.yaku_win_tsumo_total() as f32 / 136.0);
    }

    /// 切る牌の印（36次元：牌の種類34・ツモ切りになるか・赤5か）。切る牌がなければすべて0。
    fn push_discard_mark(&self, t: &mut Vec<f32>, discard: Option<(u8, bool)>) {
        match discard {
            Some((tile, tsumogiri)) => {
                push_one_hot(t, (tile / 4) as usize, TILE_MAX);
                t.push(flag(tsumogiri));
                t.push(flag(self.red(tile)));
            }
            None => t.extend([0.0; TILE_MAX + 2]),
        }
    }

    /// 危険度の事実の部分（15次元：下家・対面・上家 × 両面・嵌張・辺張・シャンポン・単騎）。
    /// 切る牌がなければすべて0。
    fn push_danger(&self, t: &mut Vec<f32>, discard: Option<u8>) {
        match discard {
            Some(tile) => {
                for combos in &self.danger[(tile / 4) as usize] {
                    for (n, max) in combos.to_array().iter().zip(ComboCounts::MAX) {
                        t.push(*n as f32 / max as f32);
                    }
                }
            }
            None => t.extend([0.0; 15]),
        }
    }

    /// 鳴きの候補のトークン（282次元）。
    fn call_token(
        &self,
        state: &HandState,
        discard: Option<u8>,
        call: &Action,
        discarder_rel: usize,
    ) -> Vec<f32> {
        let mut t = Vec::with_capacity(CALL_DIM);
        self.push_hand_state(&mut t, state);
        // 鳴いた後の打牌は、引いた牌を切るのではないので、ツモ切りは常に0。
        self.push_discard_mark(&mut t, discard.map(|d| (d, false)));
        self.push_danger(&mut t, discard);
        for kind in [
            ActionType::Chi,
            ActionType::Pon,
            ActionType::Daiminkan,
            ActionType::Pass,
        ] {
            t.push(flag(call.action_type == kind));
        }
        let mut consumed = [0f32; TILE_MAX];
        for &c in &call.consume_tiles {
            consumed[(c / 4) as usize] += 1.0;
        }
        t.extend(consumed);
        t.push(flag(call.consume_tiles.iter().any(|&c| self.red(c))));
        push_one_hot(&mut t, discarder_rel, 4);
        debug_assert_eq!(t.len(), CALL_DIM);
        t
    }
}

/// 1つの手の形（38次元：向聴数・テンパイ・受け入れ34・種類数・合計枚数）。
fn push_shape(t: &mut Vec<f32>, shape: &ShapeState) {
    // 向聴数は2のマイナス s 乗。その形になりえない手は0。
    t.push(shape.shanten.map_or(0.0, |s| 0.5f32.powi(s as i32)));
    t.push(flag(shape.is_tenpai()));
    t.extend(shape.ukeire.iter().map(|&n| n as f32));
    t.push(shape.ukeire_kinds() as f32 / 34.0);
    t.push(shape.ukeire_total() as f32 / 136.0);
}

/// 副露の数（ポン・チー・明槓・暗槓）。加槓は明槓に数える（ポンからは外れている）。
fn meld_counts(melds: &[Meld]) -> [f32; 4] {
    let mut counts = [0f32; 4];
    for m in melds {
        let i = match m.meld_type {
            MeldType::Pon => 0,
            MeldType::Chi => 1,
            MeldType::Daiminkan | MeldType::Kakan => 2,
            MeldType::Ankan => 3,
        };
        counts[i] += 1.0;
    }
    counts
}

/// 手牌から、指定した牌（番号）を1枚ずつ取り除く。
fn remove_tiles(hand: &[u8], tiles: &[u8]) -> Vec<u8> {
    let mut rest = hand.to_vec();
    for t in tiles {
        if let Some(i) = rest.iter().position(|x| x == t) {
            rest.remove(i);
        }
    }
    rest
}

fn push_one_hot(t: &mut Vec<f32>, index: usize, len: usize) {
    for i in 0..len {
        t.push(flag(i == index));
    }
}

fn flag(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Phase;
    use crate::state::GameState;
    use std::collections::HashMap;

    /// 決まった局面を作るための土台。手牌は、誰も鳴いたりアガったりできない形にする。
    fn fresh(game_mode: u8, rule: GameRule) -> GameState {
        let mut state = GameState::new(game_mode, false, Some(3), 0, rule);
        for (pid, player) in state.players.iter_mut().enumerate() {
            // 4p 5p 6p 8p 1s 3s 5s 7s 9s 東南西北（席ごとに別の写し）
            player.hand = [12, 13, 14, 16, 18, 20, 22, 24, 26, 27, 28, 29, 30]
                .iter()
                .map(|t| t * 4 + pid as u8)
                .collect();
            player.melds.clear();
            player.discards.clear();
        }
        state.current_player = 0;
        state.active_players = vec![0];
        state.phase = Phase::WaitAct;
        state.needs_tsumo = false;
        state.is_first_turn = false;
        state
    }

    fn kind(text: &str) -> usize {
        (crate::parser::parse_tile(text).unwrap() / 4) as usize
    }

    #[test]
    fn theoretical_max_dora_of_presets() {
        let max = |name: &str| theoretical_max_dora(&GameRule::preset(name).unwrap());
        // カンドラあり：槓子4つと手牌1枚の17枚すべて。
        for name in ["tenhou", "mjsoul", "saikouisen", "kyoukai", "wrc"] {
            assert_eq!(max(name), 17, "{name}");
        }
        // カンドラも赤ドラもない：ドラ1種類の4枚。
        assert_eq!(max("renmei"), 4);
        // カンドラなし・赤ドラあり：ドラ1種類の4枚と、ほかの種類の赤5の3枚。
        let rule = GameRule {
            kan_dora: KanDora::Disabled,
            ..GameRule::default_tenhou()
        };
        assert_eq!(theoretical_max_dora(&rule), 7);
    }

    #[test]
    fn future_dealers_follow_the_game_length() {
        // 半荘戦の東1局：東2〜南4の7局。親は 1,2,3,0,1,2,3。
        assert_eq!(future_dealers(2, 0, 0), vec![1, 2, 3, 0, 1, 2, 3]);
        // 半荘戦の南4局（オーラス）と西場：後の局はない。
        assert!(future_dealers(2, 1, 3).is_empty());
        assert!(future_dealers(2, 2, 0).is_empty());
        // 東風戦の東3局：東4局だけ。
        assert_eq!(future_dealers(1, 0, 2), vec![3]);
        // 1局だけの対局。
        assert!(future_dealers(0, 0, 0).is_empty());
    }

    #[test]
    fn round_and_player_tokens() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        // 半荘戦の東2局（親は席1）、1本場、供託2本、残りの牌山60枚、ドラ表示牌は1m。
        state.round_wind = 0;
        state.oya = 1;
        state.kyoku_idx = 1;
        state.honba = 1;
        state.riichi_sticks = 2;
        state.wall.drawable_count = 60;
        state.wall.dora_indicators = vec![0];
        state.current_player = 1;
        state.active_players = vec![1];
        for (p, score) in [25000, 30000, 20000, 25000].into_iter().enumerate() {
            state.players[p].score = score;
        }
        // 席3はリーチして一発が残っている。席0は白をポンし、發を加槓している。
        state.players[3].riichi_declared = true;
        state.players[3].ippatsu_cycle = true;
        state.players[0].melds = vec![
            Meld::new(MeldType::Pon, vec![124, 125, 126], true, 1, Some(124)),
            Meld::new(
                MeldType::Kakan,
                vec![128, 129, 130, 131],
                true,
                1,
                Some(128),
            ),
        ];
        let obs = state.get_observation(2);
        let ctx = AiContext {
            rule: &rule,
            game_mode: 2,
        };

        let round = round_token(&obs, &ctx);
        assert_eq!(round.len(), ROUND_DIM);
        // 残りの局数：東3〜南4の6局。
        let mut remaining = [0.0; 8];
        remaining[6] = 1.0;
        assert_eq!(round[0..8], remaining);
        assert_eq!(round[8..12], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(round[12], 2.0);
        assert_eq!(round[13], 1.0);
        assert!((round[14] - 60.0 / 70.0).abs() < 1e-6);
        assert_eq!(round[15 + kind("1m")], 1.0);
        assert_eq!(round[15..].iter().sum::<f32>(), 1.0);

        let players = player_tokens(&obs, &ctx);
        assert_eq!(players.len(), 4);
        assert!(players.iter().all(|t| t.len() == PLAYER_DIM));
        // 並びは自分（席2）・下家（席3）・対面（席0）・上家（席1）。
        let [me, shimocha, toimen, kamicha] = [&players[0], &players[1], &players[2], &players[3]];
        // 持ち点は開始点との差。
        assert_eq!(me[0], -5000.0);
        assert_eq!(kamicha[0], 5000.0);
        // 席の関係。
        assert_eq!(me[1..5], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kamicha[1..5], [0.0, 0.0, 0.0, 1.0]);
        // 自風：親（席1）が東、自分（席2）は南。
        assert_eq!(kamicha[5..9], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(me[5..9], [0.0, 1.0, 0.0, 0.0]);
        // 残りの親番：今の東2局の親（席1）に、東3〜南4の親 2,3,0,1,2,3 を足す。
        assert_eq!(
            [me[9], shimocha[9], toimen[9], kamicha[9]],
            [2.0, 2.0, 1.0, 2.0]
        );
        // リーチと一発。
        assert_eq!([shimocha[10], shimocha[12]], [1.0, 1.0]);
        assert_eq!([me[10], me[12]], [0.0, 0.0]);
        // 海底：手番の席1から60枚進むと、席1が最後の1枚を引く。
        assert_eq!(
            [me[11], shimocha[11], toimen[11], kamicha[11]],
            [0.0, 0.0, 0.0, 1.0]
        );
        // 副露の数（ポン・チー・明槓・暗槓）。加槓は明槓に数える。
        assert_eq!(toimen[13..17], [1.0, 0.0, 1.0, 0.0]);

        // 一発のないルール（連盟）では、一発は常に0。
        let renmei = GameRule::default_renmei();
        state.rule = renmei;
        let obs = state.get_observation(2);
        let players = player_tokens(
            &obs,
            &AiContext {
                rule: &renmei,
                game_mode: 2,
            },
        );
        assert_eq!(players[1][12], 0.0);
    }

    #[test]
    fn remaining_dealer_turns_count_the_current_round() {
        let rule = GameRule::default_tenhou();
        // (対局の長さ, 場風, 親, 席0〜3の残りの親番の数)
        let cases = [
            // 半荘戦の南3局：今の親（席2）と、南4局の親（席3）。
            (2, 1, 2, [0.0, 0.0, 1.0, 1.0]),
            // 半荘戦のオーラス：今の親（席3）だけ。
            (2, 1, 3, [0.0, 0.0, 0.0, 1.0]),
            // 西入した西1局：今の親（席0）だけ。
            (2, 2, 0, [1.0, 0.0, 0.0, 0.0]),
            // 1局だけの対局：今の親（席0）だけ。
            (0, 0, 0, [1.0, 0.0, 0.0, 0.0]),
        ];
        for (game_mode, round_wind, oya, expected) in cases {
            let mut state = fresh(game_mode, rule);
            state.round_wind = round_wind;
            state.oya = oya;
            state.kyoku_idx = oya;
            let obs = state.get_observation(0);
            let players = player_tokens(
                &obs,
                &AiContext {
                    rule: &rule,
                    game_mode,
                },
            );
            // 自分が席0なので、並び（自分・下家・対面・上家）は席0〜3の順。
            let counts: Vec<f32> = players.iter().map(|t| t[9]).collect();
            assert_eq!(
                counts, expected,
                "mode {game_mode} wind {round_wind} oya {oya}"
            );
        }
    }

    #[test]
    fn discard_candidates_merge_the_same_cut() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        // 123456789m 11p 5p 赤5p ＋ ツモの9s
        state.players[0].hand = vec![0, 4, 8, 12, 17, 20, 24, 28, 32, 36, 37, 53, 52, 104];
        state.drawn_tile = Some(104);
        let obs = state.get_observation(0);
        let candidates = discard_candidates(
            &obs,
            &AiContext {
                rule: &rule,
                game_mode: 2,
            },
        );

        // 1m〜9mの9つ、1pは2枚あっても切り方は1つ、5pは赤と赤でないので2つ、9sのツモ切り。
        assert_eq!(candidates.len(), 13);
        assert!(candidates.iter().all(|c| c.token.len() == DISCARD_DIM));

        let nine_sou = candidates
            .iter()
            .find(|c| c.action.tile == Some(104))
            .unwrap();
        assert_eq!(nine_sou.token[kind("9s")], 1.0);
        assert_eq!(nine_sou.token[34], 1.0, "ツモ切り");
        assert_eq!(nine_sou.token[35], 0.0, "赤5ではない");
        // 9sを切ると 123m456m789m 11p 55p のテンパイで、リーチできる。
        let riichi = 36 + 114 + 1;
        assert_eq!(nine_sou.token[riichi], 1.0);
        // 一般手のテンパイのフラグと、向聴数（2の0乗）。
        assert_eq!(nine_sou.token[36], 1.0);
        assert_eq!(nine_sou.token[37], 1.0);
        // 危険度：誰も何も捨てていないので、9sの両面（78s）は 16/32。
        let danger = &nine_sou.token[DISCARD_DIM - 15..];
        assert_eq!(danger[0], 0.5);

        let red_five = candidates
            .iter()
            .find(|c| c.action.tile == Some(52))
            .unwrap();
        assert_eq!(red_five.token[35], 1.0, "赤5");
        assert_eq!(red_five.token[34], 0.0, "ツモ切りではない");
        // 1mを切るとテンパイしないので、リーチできない。
        let one_man = candidates
            .iter()
            .find(|c| c.action.tile == Some(0))
            .unwrap();
        assert_eq!(one_man.token[riichi], 0.0);
    }

    /// 席0の手番の切る候補。
    fn own_discards(state: &mut GameState, rule: &GameRule) -> Vec<DiscardCandidate> {
        let obs = state.get_observation(0);
        discard_candidates(&obs, &AiContext { rule, game_mode: 2 })
    }

    #[test]
    fn tedashi_and_tsumogiri_of_the_same_tile_are_separate_cuts() {
        let rule = GameRule::default_tenhou();
        let five_man = |c: &[DiscardCandidate]| -> Vec<(u8, bool)> {
            c.iter()
                .filter(|c| c.action.tile.map(|t| t / 4) == Some(4))
                .map(|c| (c.action.tile.unwrap(), c.tsumogiri))
                .collect()
        };

        // 本体の対局（写しの番号が違う）：手の5m(17)と、引いた5m(18)。
        let mut state = fresh(2, rule);
        state.players[0].hand = vec![0, 4, 8, 12, 17, 18, 20, 24, 28, 32, 36, 37, 104, 108];
        state.drawn_tile = Some(18);
        let candidates = own_discards(&mut state, &rule);
        assert_eq!(five_man(&candidates), vec![(18, true), (17, false)]);
        let tsumogiri = candidates.iter().find(|c| c.tsumogiri).unwrap();
        assert_eq!(tsumogiri.token[34], 1.0);
        let tedashi = candidates
            .iter()
            .find(|c| c.action.tile == Some(17))
            .unwrap();
        assert_eq!(tedashi.token[34], 0.0);

        // mjai の牌譜（同じ種類の牌が同じ番号）：5mが3枚とも17で、引いた牌も17。
        let mut state = fresh(2, rule);
        state.players[0].hand = vec![0, 4, 8, 12, 17, 17, 17, 20, 24, 28, 32, 36, 37, 104];
        state.drawn_tile = Some(17);
        let candidates = own_discards(&mut state, &rule);
        assert_eq!(five_man(&candidates), vec![(17, true), (17, false)]);

        // リーチの後はツモ切りしかできないので、手出しの候補は作らない。
        state.players[0].riichi_declared = true;
        let candidates = own_discards(&mut state, &rule);
        assert_eq!(candidates.len(), 1);
        assert_eq!(five_man(&candidates), vec![(17, true)]);
    }

    #[test]
    fn riichi_gives_ron_yaku_in_the_discard_token() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        // 23m 456p 789p 123s 白白 ＋ ツモの9s。9sを切ると1m・4m待ち（ダマでは役がない）。
        state.players[0].hand = vec![4, 8, 48, 53, 56, 60, 64, 68, 72, 76, 80, 124, 125, 104];
        state.drawn_tile = Some(104);
        let ron = 36 + 114 + 1 + 1;
        let nine_sou = |c: Vec<DiscardCandidate>| {
            c.into_iter()
                .find(|c| c.action.tile == Some(104))
                .unwrap()
                .token
        };
        let dama = nine_sou(own_discards(&mut state, &rule));
        assert_eq!(dama[ron + kind("1m")], 0.0);
        assert_eq!(dama[ron + kind("4m")], 0.0);

        state.players[0].riichi_declared = true;
        let riichi = nine_sou(own_discards(&mut state, &rule));
        assert_eq!(riichi[ron + kind("1m")], 4.0);
        assert_eq!(riichi[ron + kind("4m")], 4.0);
    }

    #[test]
    fn dora_is_normalized_by_the_preset_maximum() {
        // 123456789m 11p 5p 赤5p ＋ ツモの9s、ドラ表示牌は9p（ドラは1p）。9sを切った後の手。
        let hand = vec![0, 4, 8, 12, 17, 20, 24, 28, 32, 36, 37, 53, 52, 104];
        let dora = 36 + 114;
        for (rule, expected) in [
            // 連盟：1pが2枚（赤ドラなし）÷ 4
            (GameRule::default_renmei(), 2.0 / 4.0),
            // 天鳳：1pが2枚と赤5p ÷ 17
            (GameRule::default_tenhou(), 3.0 / 17.0),
        ] {
            let mut state = fresh(2, rule);
            state.players[0].hand = hand.clone();
            state.drawn_tile = Some(104);
            state.wall.dora_indicators = vec![71];
            let candidates = own_discards(&mut state, &rule);
            let token = &candidates
                .iter()
                .find(|c| c.action.tile == Some(104))
                .unwrap()
                .token;
            assert!(
                (token[dora] - expected).abs() < 1e-6,
                "{}",
                rule.starting_score
            );
        }
    }

    #[test]
    fn haitei_follows_the_turn_and_the_wall() {
        let rule = GameRule::default_tenhou();
        // (手番の席, 残りの牌山, 最後の1枚を引く席)
        for (current, wall, last) in [(0, 70, 2), (3, 1, 0), (2, 0, 2), (1, 5, 2)] {
            let mut state = fresh(2, rule);
            state.current_player = current;
            state.active_players = vec![current];
            state.wall.drawable_count = wall;
            let obs = state.get_observation(0);
            let players = player_tokens(
                &obs,
                &AiContext {
                    rule: &rule,
                    game_mode: 2,
                },
            );
            // 自分が席0なので、並びは席0〜3の順。
            let haitei: Vec<f32> = players.iter().map(|t| t[11]).collect();
            let mut expected = vec![0.0; 4];
            expected[last] = 1.0;
            assert_eq!(haitei, expected, "current {current} wall {wall}");
        }
    }

    /// 席0が3mを切り、席 `me` が応答するときの鳴きの候補。
    fn calls_on_three_man(me: u8, hand: Vec<u8>) -> Vec<CallCandidate> {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        state.players[me as usize].hand = hand;
        state.players[0].hand.push(8);
        state.drawn_tile = Some(8);
        state.step(&HashMap::from([(
            0,
            Action::new(ActionType::Discard, Some(8), vec![], Some(0)),
        )]));
        assert_eq!(state.active_players, vec![me]);
        let obs = state.get_observation(me);
        call_candidates(
            &obs,
            &AiContext {
                rule: &rule,
                game_mode: 2,
            },
        )
    }

    #[test]
    fn chi_from_a_sequence_end_cannot_discard_the_suji_tile() {
        // 12m 456m 99p 2p 東南西北中。3mを45mでチーすると6mは切れないが、12m・24mのチーなら切れる。
        let candidates = calls_on_three_man(
            1,
            vec![0, 4, 12, 17, 20, 68, 69, 41, 109, 113, 117, 121, 132],
        );
        let discards_of = |consumed: [u8; 2]| -> Vec<u8> {
            candidates
                .iter()
                .filter(|c| {
                    c.call.action_type == ActionType::Chi && c.call.consume_tiles == consumed
                })
                .map(|c| c.discard.unwrap() / 4)
                .collect()
        };
        let six_man = kind("6m") as u8;
        assert!(!discards_of([12, 17]).contains(&six_man));
        assert_eq!(discards_of([12, 17]).len(), 9);
        assert!(discards_of([0, 4]).contains(&six_man));
        assert!(discards_of([4, 12]).contains(&six_man));
    }

    #[test]
    fn daiminkan_candidate_has_no_discard() {
        // 対面（席2）：333m 999p 111m 東南西中。3mの大明槓とポンができる。
        let candidates =
            calls_on_three_man(2, vec![9, 10, 11, 68, 69, 70, 0, 1, 2, 109, 113, 117, 132]);
        let kan: Vec<&CallCandidate> = candidates
            .iter()
            .filter(|c| c.call.action_type == ActionType::Daiminkan)
            .collect();
        assert_eq!(kan.len(), 1);
        let token = &kan[0].token;
        assert_eq!(kan[0].discard, None);
        let call_part = HAND_STATE_DIM + 36 + 15;
        // 切る牌の印と危険度はすべて0。
        assert!(token[HAND_STATE_DIM..call_part].iter().all(|&v| v == 0.0));
        // 鳴きの種類は大明槓、手牌から出す牌は3mが3枚、捨てた人は対面。
        assert_eq!(token[call_part..call_part + 4], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(token[call_part + 4 + kind("3m")], 3.0);
        assert_eq!(token[CALL_DIM - 4..], [0.0, 0.0, 1.0, 0.0]);
        assert!(
            candidates
                .iter()
                .any(|c| c.call.action_type == ActionType::Pon)
        );
    }

    #[test]
    fn chi_with_a_red_five_is_a_separate_way_to_call() {
        // 44m 5m 赤5m 99p 2p3p 東南西北中。3mを45mでチーする形は、赤5を出すかで2通り。
        // 4mが2枚あっても、どちらの4mを出すかは区別しない。
        let candidates = calls_on_three_man(
            1,
            vec![12, 13, 17, 16, 68, 69, 41, 44, 109, 113, 117, 121, 132],
        );
        let call_part = HAND_STATE_DIM + 36 + 15;
        let red_index = call_part + 4 + 34;
        let mut ways: Vec<(Vec<u8>, bool)> = candidates
            .iter()
            .filter(|c| c.call.action_type == ActionType::Chi)
            .map(|c| {
                let mut kinds: Vec<u8> = c.call.consume_tiles.iter().map(|t| t / 4).collect();
                kinds.sort();
                (kinds, c.token[red_index] == 1.0)
            })
            .collect();
        ways.sort();
        ways.dedup();
        assert_eq!(ways, vec![(vec![3, 4], false), (vec![3, 4], true)]);
        // 同じ鳴き方の中では、切る牌（種類・赤5か）ごとに1つずつ。
        for red in [false, true] {
            let mut discards: Vec<(u8, bool)> = candidates
                .iter()
                .filter(|c| {
                    c.call.action_type == ActionType::Chi && (c.token[red_index] == 1.0) == red
                })
                .map(|c| {
                    let d = c.discard.unwrap();
                    (d / 4, is_red_five(d, true))
                })
                .collect();
            let len = discards.len();
            discards.sort();
            discards.dedup();
            assert_eq!(discards.len(), len);
        }
    }

    #[test]
    fn call_candidates_pair_each_call_with_each_discard() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        // 席1（自分）：12m 4m 5m 33m 99p 東南西北中。席0（上家）が3mを切る。
        state.players[1].hand = vec![0, 4, 12, 17, 9, 10, 68, 69, 109, 113, 117, 121, 132];
        state.players[0].hand.push(8);
        state.drawn_tile = Some(8);
        state.step(&HashMap::from([(
            0,
            Action::new(ActionType::Discard, Some(8), vec![], Some(0)),
        )]));
        assert_eq!(state.active_players, vec![1]);
        let obs = state.get_observation(1);
        let candidates = call_candidates(
            &obs,
            &AiContext {
                rule: &rule,
                game_mode: 2,
            },
        );

        // チー12m・24m・45mはそれぞれ8通り、ポンは10通り（喰い替えの3mを除く）、見送りが1つ。
        let count = |kind: ActionType| {
            candidates
                .iter()
                .filter(|c| c.call.action_type == kind)
                .count()
        };
        assert_eq!(count(ActionType::Chi), 24);
        assert_eq!(count(ActionType::Pon), 10);
        assert_eq!(count(ActionType::Pass), 1);
        assert_eq!(candidates.len(), 35);
        assert!(candidates.iter().all(|c| c.token.len() == CALL_DIM));

        // 喰い替え：鳴いた3mは切れない（スジの側の喰い替えは
        // chi_from_a_sequence_end_cannot_discard_the_suji_tile で確かめる）。
        assert!(
            candidates
                .iter()
                .all(|c| c.discard.is_none_or(|d| d / 4 != kind("3m") as u8))
        );

        let call_part = HAND_STATE_DIM + 36 + 15;
        let pass = candidates
            .iter()
            .find(|c| c.call.action_type == ActionType::Pass)
            .unwrap();
        // 見送り：切る牌の印と危険度はすべて0、鳴きの種類は見送り、捨てた人は上家。
        assert!(
            pass.token[HAND_STATE_DIM..call_part]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(pass.token[call_part..call_part + 4], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(pass.token[CALL_DIM - 4..], [0.0, 0.0, 0.0, 1.0]);

        // ポンして9pを切る候補：手牌から出す牌は3mが2枚、鳴いたのでリーチはできない。
        let pon = candidates
            .iter()
            .find(|c| c.call.action_type == ActionType::Pon && c.discard.map(|d| d / 4) == Some(17))
            .unwrap();
        assert_eq!(pon.token[call_part..call_part + 4], [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(pon.token[call_part + 4 + kind("3m")], 2.0);
        assert_eq!(pon.token[114 + 1], 0.0, "リーチ可能");
        // 切る牌の印は9p、ツモ切りは0。
        assert_eq!(pon.token[HAND_STATE_DIM + kind("9p")], 1.0);
        assert_eq!(pon.token[HAND_STATE_DIM + 34], 0.0);
    }

    #[test]
    fn kan_candidates_hold_the_hand_after_the_kan() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(2, rule);
        // 1mが4枚、白のポンと白1枚、234p、678s。
        state.players[0].melds = vec![Meld::new(
            MeldType::Pon,
            vec![124, 125, 126],
            true,
            2,
            Some(124),
        )];
        state.players[0].hand = vec![0, 1, 2, 3, 127, 40, 44, 48, 92, 96, 100];
        state.drawn_tile = Some(127);
        let obs = state.get_observation(0);
        let candidates = kan_candidates(
            &obs,
            &AiContext {
                rule: &rule,
                game_mode: 2,
            },
        );

        assert_eq!(candidates.len(), 2);
        assert!(candidates.iter().all(|c| c.token.len() == KAN_DIM));
        let ankan = candidates
            .iter()
            .find(|c| c.action.action_type == ActionType::Ankan)
            .unwrap();
        assert_eq!(ankan.token[HAND_STATE_DIM..HAND_STATE_DIM + 2], [1.0, 0.0]);
        assert_eq!(ankan.token[HAND_STATE_DIM + 2 + kind("1m")], 1.0);
        let kakan = candidates
            .iter()
            .find(|c| c.action.action_type == ActionType::Kakan)
            .unwrap();
        assert_eq!(kakan.token[HAND_STATE_DIM..HAND_STATE_DIM + 2], [0.0, 1.0]);
        assert_eq!(kakan.token[HAND_STATE_DIM + 2 + kind("5z")], 1.0);
        // 暗槓した後の手（白・234p・678s）は、白の単騎待ちのテンパイ。
        assert_eq!(ankan.token[1], 1.0);
    }
}
