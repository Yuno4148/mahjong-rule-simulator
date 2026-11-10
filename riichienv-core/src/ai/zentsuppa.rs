//! 全ツッパの機械。対局AIの学習相手として、決まった規則だけで打つ。
//!
//! 入力は観測とルール（[`AiContext`]）だけで、本体の状態は使わない。見えない牌を使わないこと
//! が、これで保証される。4人打ち専用。
//!
//! 判断の順は、アガリ → 九種九牌（選ばない）→ カン → リーチ → 打牌。リーチ中は
//! アガリ → 合法な暗槓 → ツモ切り（本体が、リーチ後に合法な打牌をツモ切りだけにする）。
//! 他家の捨て牌に対しては、ロン → 鳴き（役があって向聴数が進むときだけ）→ 見送り。
//!
//! 数え方：
//! - 向聴数：一般手・七対子・国士無双のうち、なりうる形の向聴数の最小。
//! - 受け入れ：その最小の向聴数を取る形のどれかで向聴数を進める牌の、残り枚数の合計。
//!   牌の種類ごとに1回だけ数え、形ごとに足し合わせない。

use std::cmp::Reverse;

use crate::action::{Action, ActionType};
use crate::ai::candidates::{
    CallOption, CandidateBase, DiscardOption, call_options_in, discard_options_in, kan_options_in,
};
use crate::ai::hand_state::HandState;
use crate::ai::tokens::AiContext;
use crate::observation::Observation;
use crate::types::{Meld, MeldType, TILE_MAX, Wind};

/// なりうる形が1つもないときの向聴数（どの手でも起きないが、番兵として最悪にしておく）。
const NO_SHAPE: u8 = u8::MAX;

/// 向聴数と受け入れの比較の鍵（小さいほど良い）。
type ValueKey = (u8, Reverse<u32>);
/// 牌の全順序の鍵（[`tile_order`]）。
type TileKey = (u8, u8, bool);

/// 手の価値：向聴数（小さいほど良い）と受け入れの枚数（多いほど良い）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Value {
    shanten: u8,
    ukeire: u32,
}

impl Value {
    /// 比較のための鍵。小さいほど良い。
    fn key(self) -> ValueKey {
        (self.shanten, Reverse(self.ukeire))
    }
}

/// 手の状態の向聴数と受け入れ。
fn value_of(state: &HandState) -> Value {
    let shapes = [&state.general, &state.chiitoitsu, &state.kokushi];
    let shanten = shapes
        .iter()
        .filter_map(|s| s.shanten)
        .min()
        .unwrap_or(NO_SHAPE);
    let mut ukeire = 0u32;
    for kind in 0..TILE_MAX {
        // 残り枚数は形によらず同じなので、最大を取れば、種類ごとに1回だけ数えたことになる。
        let n = shapes
            .iter()
            .filter(|s| s.shanten == Some(shanten))
            .map(|s| s.ukeire[kind])
            .max()
            .unwrap_or(0);
        ukeire += n as u32;
    }
    Value { shanten, ukeire }
}

/// 同点のときの牌の全順序。小さいほど先に切る。
/// 牌の組（字牌 → 1・9 → 2・8 → 3〜7）→ 牌の種類の番号 → 赤5でない牌が先。
fn tile_order(tile: u8, red: bool) -> TileKey {
    let kind = tile / 4;
    let group = if kind >= 27 {
        0
    } else {
        match kind % 9 {
            0 | 8 => 1,
            1 | 7 => 2,
            _ => 3,
        }
    };
    (group, kind, red)
}

/// 副露のある手（門前でない手）か。暗槓だけの手は門前である。
fn is_open(melds: &[Meld]) -> bool {
    melds.iter().any(|m| m.meld_type != MeldType::Ankan)
}

/// 役の判定に必要な、局面の事実。
struct YakuContext {
    /// 役牌の種類（三元牌・自風・場風）。
    yakuhai: [bool; TILE_MAX],
    kuitan: bool,
}

impl YakuContext {
    fn new(base: &CandidateBase) -> Self {
        let mut yakuhai = [false; TILE_MAX];
        yakuhai[31..34].fill(true);
        let seat_wind = Wind::from((base.me as u8 + 4 - base.obs.oya) % 4);
        yakuhai[27 + seat_wind as usize] = true;
        yakuhai[27 + (base.obs.round_wind % 4) as usize] = true;
        Self {
            yakuhai,
            kuitan: base.rule.kuitan,
        }
    }

    /// 手牌と副露に役があるか（鳴いた後の手、または副露のある手の打牌後の手）。
    ///
    /// 次のどれかを満たせば役がある。
    /// (a) 役牌の刻子か槓子が、副露にあるか、手牌に3枚以上ある
    /// (b) 手牌と副露がすべて中張牌で、ルールが喰いタンありのとき
    /// (c) 手牌と副露の数牌がすべて1色（字牌はあってよい）
    /// (d) どれも満たさず、テンパイで、役のつくアガリ牌（ロンかツモ）が1種類以上ある
    fn has_yaku(&self, hand: &[u8], melds: &[Meld], state: &HandState) -> bool {
        let meld_kinds = |m: &Meld| -> Vec<u8> { m.tiles.iter().map(|t| t / 4).collect() };
        let all_kinds: Vec<u8> = hand
            .iter()
            .map(|t| t / 4)
            .chain(melds.iter().flat_map(meld_kinds))
            .collect();

        // (a)
        let in_melds = melds
            .iter()
            .any(|m| m.meld_type != MeldType::Chi && self.yakuhai[(m.tiles[0] / 4) as usize]);
        let in_hand = (0..TILE_MAX as u8)
            .any(|k| self.yakuhai[k as usize] && hand.iter().filter(|&&t| t / 4 == k).count() >= 3);
        if in_melds || in_hand {
            return true;
        }
        // (b)
        let is_chuuchan = |k: &u8| *k < 27 && !matches!(*k % 9, 0 | 8);
        if self.kuitan && all_kinds.iter().all(is_chuuchan) {
            return true;
        }
        // (c) 数牌が1色もない（字牌だけの）手も、1色に含める。
        let mut suits = all_kinds.iter().filter(|&&k| k < 27).map(|&k| k / 9);
        let first = suits.next();
        if first.is_none() || suits.all(|s| Some(s) == first) {
            return true;
        }
        // (d)
        value_of(state).shanten == 0
            && (state.yaku_win_ron_kinds() > 0 || state.yaku_win_tsumo_kinds() > 0)
    }
}

/// 打牌の鍵。小さいほど先に切る。向聴数 → 受け入れ → 牌の全順序 → ツモ切りが先。
fn discard_key(o: &DiscardOption, base: &CandidateBase) -> (ValueKey, TileKey, bool) {
    let tile = o.action.tile.unwrap_or(0);
    (
        value_of(&o.state).key(),
        tile_order(tile, base.red(tile)),
        !o.tsumogiri,
    )
}

/// 打牌の規則で選んだ切り方。副露のある手では、役が残る切り方があればそれに絞る。
fn best_discard<'a>(
    options: &'a [DiscardOption],
    base: &CandidateBase,
    yaku: &YakuContext,
) -> Option<&'a DiscardOption> {
    let with_yaku: Vec<&DiscardOption> = if is_open(&base.melds) {
        options
            .iter()
            .filter(|o| yaku.has_yaku(&o.hand, &o.melds, &o.state))
            .collect()
    } else {
        Vec::new()
    };
    let pool: Vec<&DiscardOption> = if with_yaku.is_empty() {
        options.iter().collect()
    } else {
        with_yaku
    };
    pool.into_iter().min_by_key(|o| discard_key(o, base))
}

/// 鳴きの候補の鍵。小さいほど良い。
/// 向聴数 → 受け入れ → ポンが先 → チーは手牌から出す牌の小さい順 → 赤5を晒さない方が先 →
/// 切る牌の全順序。
fn call_key(o: &CallOption, base: &CandidateBase) -> (ValueKey, u8, Vec<u8>, bool, TileKey) {
    let mut consumed: Vec<u8> = o.call.consume_tiles.iter().map(|t| t / 4).collect();
    consumed.sort();
    let red = o.call.consume_tiles.iter().any(|&t| base.red(t));
    let discard = o.discard.unwrap_or(0);
    (
        value_of(&o.state).key(),
        u8::from(o.call.action_type != ActionType::Pon),
        consumed,
        red,
        tile_order(discard, base.red(discard)),
    )
}

/// 観察用：機械が選んだ打牌の後の手が「副露があり、テンパイしている」とき、その手に役が
/// あるか（役の判定は機械が鳴きと打牌で使うものと同じ）を返す。門前の手、テンパイでない手、
/// 打牌でない行動では None。対局の統計（鳴いた手が役なしでテンパイした割合）のために使う。
pub fn open_tenpai_has_yaku(obs: &Observation, ctx: &AiContext, chosen: &Action) -> Option<bool> {
    if chosen.action_type != ActionType::Discard {
        return None;
    }
    let base = CandidateBase::new(obs, ctx);
    if !is_open(&base.melds) {
        return None;
    }
    let option = discard_options_in(&base)
        .into_iter()
        .find(|o| o.action == *chosen)?;
    if value_of(&option.state).shanten != 0 {
        return None;
    }
    let yaku = YakuContext::new(&base);
    Some(yaku.has_yaku(&option.hand, &option.melds, &option.state))
}

/// 全ツッパの機械の行動。観測の合法手から1つを選んで返す。
pub fn zentsuppa_action(obs: &Observation, ctx: &AiContext) -> Action {
    let legal = obs.legal_actions_method();
    let find = |kind: ActionType| legal.iter().find(|a| a.action_type == kind);
    let pass = || Action::new(ActionType::Pass, None, vec![], Some(obs.player_id));

    // アガリ：見送りなし。点数や順位は見ない。
    if let Some(a) = find(ActionType::Tsumo).or_else(|| find(ActionType::Ron)) {
        return a.clone();
    }

    let base = CandidateBase::new(obs, ctx);
    let yaku = YakuContext::new(&base);

    // 他家の捨て牌に対する鳴き。
    if legal
        .iter()
        .any(|a| matches!(a.action_type, ActionType::Chi | ActionType::Pon))
    {
        let options = call_options_in(&base);
        let now = options
            .iter()
            .find(|o| o.call.action_type == ActionType::Pass)
            .map(|o| value_of(&o.state).shanten)
            .unwrap_or(NO_SHAPE);
        let best = options
            .iter()
            .filter(|o| {
                matches!(o.call.action_type, ActionType::Chi | ActionType::Pon)
                    && value_of(&o.state).shanten < now
                    && yaku.has_yaku(&o.hand, &o.melds, &o.state)
            })
            .min_by_key(|o| call_key(o, &base));
        return best.map_or_else(pass, |o| o.call.clone());
    }

    let discards = discard_options_in(&base);
    let best = best_discard(&discards, &base, &yaku);

    // カン：カンした後の向聴数が、カンしない場合（いちばん良い牌を切った後）より悪くならなければする。
    let no_kan = best.map_or(NO_SHAPE, |o| value_of(&o.state).shanten);
    let kan = kan_options_in(&base)
        .into_iter()
        .filter(|o| value_of(&o.state).shanten <= no_kan)
        .min_by_key(|o| (value_of(&o.state).key(), o.kind));
    if let Some(o) = kan {
        return o.action;
    }

    // リーチ：合法なら必ず宣言する。テンパイを保つ打牌は、次の判断で打牌の規則が選ぶ。
    if let Some(a) = find(ActionType::Riichi) {
        return a.clone();
    }

    if let Some(o) = best {
        return o.action.clone();
    }
    // 切る候補も鳴きもなければ、見送り（九種九牌は選ばない）。
    legal
        .iter()
        .find(|a| a.action_type == ActionType::Pass)
        .cloned()
        .unwrap_or_else(pass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Phase;
    use crate::ai::hand_state::ShapeState;
    use crate::parser::parse_hand_internal;
    use crate::rule::GameRule;
    use crate::state::GameState;
    use std::collections::HashMap;

    fn ctx(rule: &GameRule) -> AiContext<'_> {
        AiContext { rule, game_mode: 2 }
    }

    /// 誰も鳴いたりアガったりできない土台。手牌は席ごとに別の写しの、役のないノーテン。
    fn fresh(rule: GameRule) -> GameState {
        let mut state = GameState::new(2, false, Some(3), 0, rule);
        for (pid, player) in state.players.iter_mut().enumerate() {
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

    /// 席0の手番。`text` は手牌と副露で、最後の牌がツモ牌。
    fn own_turn(rule: GameRule, text: &str) -> (GameState, Observation) {
        let mut state = fresh(rule);
        let (mut tiles, melds) = parse_hand_internal(text).unwrap();
        let drawn = *tiles.last().unwrap();
        state.players[0].hand = std::mem::take(&mut tiles);
        state.players[0].melds = melds;
        state.drawn_tile = Some(drawn);
        let obs = state.get_observation(0);
        (state, obs)
    }

    /// 席1が、席0の捨て牌を鳴けるか聞かれる場面。`text` は席1の手牌（13枚相当）と副露で、
    /// `discard` は席0が切る牌。
    fn call_turn(rule: GameRule, text: &str, discard: &str) -> Observation {
        let mut state = fresh(rule);
        let (mut tiles, melds) = parse_hand_internal(&format!("{text}{discard}")).unwrap();
        let tile = tiles.pop().unwrap();
        state.players[1].hand = tiles;
        state.players[1].melds = melds;
        state.players[0].hand.push(tile);
        state.drawn_tile = Some(tile);
        state.step(&HashMap::from([(
            0,
            Action::new(ActionType::Discard, Some(tile), vec![], Some(0)),
        )]));
        assert_eq!(state.last_error, None);
        assert_eq!(state.active_players, vec![1]);
        state.get_observation(1)
    }

    fn kind(text: &str) -> u8 {
        crate::parser::parse_tile(text).unwrap() / 4
    }

    fn types(obs: &Observation) -> Vec<ActionType> {
        obs.legal_actions_method()
            .iter()
            .map(|a| a.action_type)
            .collect()
    }

    fn shape(shanten: Option<u8>, ukeire: &[(usize, u8)]) -> ShapeState {
        let mut s = ShapeState {
            shanten,
            ukeire: [0; TILE_MAX],
        };
        for &(k, n) in ukeire {
            s.ukeire[k] = n;
        }
        s
    }

    #[test]
    fn value_takes_the_best_shanten_and_counts_each_tile_kind_once() {
        let state = HandState {
            general: shape(Some(1), &[(0, 3), (1, 2)]),
            chiitoitsu: shape(Some(1), &[(0, 3), (5, 4)]),
            kokushi: shape(Some(4), &[(9, 4), (10, 4)]),
            dora_count: 0,
            riichi_possible: false,
            yaku_win_ron: [0; TILE_MAX],
            yaku_win_tsumo: [0; TILE_MAX],
        };
        // 国士無双は向聴数が大きいので使わない。1m は両方の形にあるが1回だけ数える。
        assert_eq!(
            value_of(&state),
            Value {
                shanten: 1,
                ukeire: 3 + 2 + 4
            }
        );
        // 副露のある手など、なりえない形は使わない。
        let state = HandState {
            chiitoitsu: shape(None, &[]),
            kokushi: shape(None, &[]),
            general: shape(Some(2), &[(3, 1)]),
            ..state
        };
        assert_eq!(
            value_of(&state),
            Value {
                shanten: 2,
                ukeire: 1
            }
        );
    }

    #[test]
    fn tile_order_is_honors_then_terminals_then_twos_and_eights_then_the_rest() {
        let order = |t: &str| tile_order(crate::parser::parse_tile(t).unwrap(), false);
        let sorted = [
            "1z", "7z", "1m", "9m", "1s", "2m", "8m", "2s", "3m", "5m", "7m", "7s",
        ];
        for pair in sorted.windows(2) {
            assert!(order(pair[0]) < order(pair[1]), "{} < {}", pair[0], pair[1]);
        }
        // 同じ種類では、赤5でない牌が先。
        let plain = crate::parser::parse_tile("5m").unwrap();
        let red = crate::parser::parse_tile("0m").unwrap();
        assert!(tile_order(plain, false) < tile_order(red, true));
    }

    #[test]
    fn ties_are_broken_by_tile_then_red_then_tsumogiri() {
        let rule = GameRule::default_tenhou();
        let (_, obs) = own_turn(rule, "123m456p789s1155z3z");
        let base = CandidateBase::new(&obs, &ctx(&rule));
        let options = discard_options_in(&base);
        let template = options[0].clone();
        let fake = |tile: &str, tsumogiri: bool| {
            let mut o = template.clone();
            o.action.tile = Some(crate::parser::parse_tile(tile).unwrap());
            o.tsumogiri = tsumogiri;
            o
        };
        let key = |o: &DiscardOption| discard_key(o, &base);
        // 字牌が1・9より先、1・9が2・8より先。
        assert!(key(&fake("5z", false)) < key(&fake("1m", false)));
        assert!(key(&fake("9s", false)) < key(&fake("2p", false)));
        assert!(key(&fake("2p", false)) < key(&fake("4p", false)));
        // 同じ種類なら、番号の小さい順、赤5でない牌が先。
        assert!(key(&fake("3z", false)) < key(&fake("5z", false)));
        assert!(key(&fake("5m", false)) < key(&fake("0m", false)));
        // 同じ牌なら、ツモ切りが先。
        assert!(key(&fake("5m", true)) < key(&fake("5m", false)));
        // 向聴数・受け入れが先に効く。
        let mut worse = fake("5z", false);
        worse.state.general.shanten = Some(5);
        assert!(key(&fake("4p", false)) < key(&worse));
    }

    #[test]
    fn discard_prefers_lower_shanten_then_more_ukeire() {
        // 席0は持ち点が足りずリーチできない。
        let rule = GameRule::default_tenhou();
        // 3面子と2対子（1z・2z）。9m は不要なので、9m を切ってテンパイを保つ。
        let (mut state, _) = own_turn(rule, "123m456p789s1122z9m");
        state.players[0].score = 500;
        let obs = state.get_observation(0);
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Discard);
        assert_eq!(a.tile.map(|t| t / 4), Some(kind("9m")));

        // 1向聴で孤立牌が3つ（9m・2z・5z）。受け入れが多くなるように、字牌の2z（先に切る字牌）を切る。
        // 2z を切ると 9m・5z が残り、5z を切ると 9m・2z が残って受け入れは同じ。9m を切ると
        // 受け入れが少なくなるので切らない。
        let (mut state, _) = own_turn(rule, "123m456p789s11z25z9m");
        state.players[0].score = 500;
        let obs = state.get_observation(0);
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.tile.map(|t| t / 4), Some(kind("2z")));
    }

    #[test]
    fn open_hand_keeps_a_cut_that_leaves_a_yaku() {
        let rule = GameRule::default_tenhou();
        // 123m をチーした手。5p 以外は萬子と字牌だけで、5p を切れば混一色になる。
        // 向聴数と受け入れだけで選ぶと、5p が残る 2z か 3z を切ってしまう。
        let (_, obs) = own_turn(rule, "(123m)456m789m11z5p3z2z");
        let base = CandidateBase::new(&obs, &ctx(&rule));
        let yaku = YakuContext::new(&base);
        let options = discard_options_in(&base);
        let plain = options
            .iter()
            .min_by_key(|o| discard_key(o, &base))
            .unwrap();
        assert!(plain.action.tile.unwrap() / 4 != kind("5p"));
        assert!(!yaku.has_yaku(&plain.hand, &plain.melds, &plain.state));

        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Discard);
        assert_eq!(a.tile.map(|t| t / 4), Some(kind("5p")));
    }

    #[test]
    fn closed_hand_does_not_filter_by_yaku() {
        let rule = GameRule::default_tenhou();
        // 門前なら、役が残るかを見ずに向聴数・受け入れだけで選ぶ。
        let (mut state, _) = own_turn(rule, "123m456m789m11z5p3z2z");
        state.players[0].score = 500;
        let obs = state.get_observation(0);
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert!(a.tile.unwrap() / 4 != kind("5p"));
    }

    #[test]
    fn yaku_rules() {
        let rule = GameRule::default_tenhou();
        let check = |rule: GameRule, text: &str| {
            let (_, obs) = own_turn(rule, text);
            let base = CandidateBase::new(&obs, &ctx(&rule));
            let yaku = YakuContext::new(&base);
            let hand: Vec<u8> = base.hand.clone();
            let state = base.hand_state(&hand[..hand.len() - 1], &base.melds);
            yaku.has_yaku(&hand[..hand.len() - 1], &base.melds, &state)
        };
        // (a) 役牌（三元牌、自風＝東、場風＝東）の刻子が副露にある・手牌に3枚ある。南（他家の風）は役牌でない。
        assert!(check(rule, "(p5z)123m456p79s28s7z"));
        assert!(check(rule, "(123m)555z79s2s246p5p7z"));
        assert!(check(rule, "(123m)111z79s2s246p5p7z"));
        assert!(!check(rule, "(p2z)123m456p79s28s7z"));
        assert!(!check(rule, "(123m)222z79s2s246p5p7z"));
        // (b) すべて中張牌。喰いタンなしのルールでは役でない。
        assert!(check(rule, "(234m)567p678s55s2p8p7z"));
        let no_kuitan = GameRule {
            kuitan: false,
            ..rule
        };
        assert!(!check(no_kuitan, "(234m)567p678s55s2p8p7z"));
        // (c) 1色と字牌。
        assert!(check(rule, "(123m)456m789m11z2z3z7z"));
        // どれもなく、テンパイでもない。
        assert!(!check(rule, "(123m)456p789s11z2z3z7z"));
    }

    fn call_of(rule: GameRule, text: &str, discard: &str) -> Action {
        let obs = call_turn(rule, text, discard);
        zentsuppa_action(&obs, &ctx(&rule))
    }

    #[test]
    fn pon_of_a_yakuhai_when_it_moves_the_hand_forward() {
        let rule = GameRule::default_tenhou();
        let a = call_of(rule, "123m456p789s5z5z2z3z", "5z");
        assert_eq!(a.action_type, ActionType::Pon);
        assert_eq!(a.consume_tiles.len(), 2);
        assert!(a.consume_tiles.iter().all(|t| t / 4 == kind("5z")));
    }

    #[test]
    fn chi_for_tanyao_when_it_moves_the_hand_forward() {
        let rule = GameRule::default_tenhou();
        let a = call_of(rule, "34m456p678s55s2p8p7z", "2m");
        assert_eq!(a.action_type, ActionType::Chi);
        let mut kinds: Vec<u8> = a.consume_tiles.iter().map(|t| t / 4).collect();
        kinds.sort();
        assert_eq!(kinds, vec![kind("3m"), kind("4m")]);
        // 喰いタンなしでは役がないので鳴かない。
        let no_kuitan = GameRule {
            kuitan: false,
            ..rule
        };
        let a = call_of(no_kuitan, "34m456p678s55s2p8p7z", "2m");
        assert_eq!(a.action_type, ActionType::Pass);
    }

    #[test]
    fn no_call_without_a_yaku() {
        let rule = GameRule::default_tenhou();
        // 123m をチーすれば向聴数は進むが、1m があって中張牌だけでなく、色も混ざり、テンパイでもない。
        let obs = call_turn(rule, "12m456p678s55s2p8p7z", "3m");
        assert!(types(&obs).contains(&ActionType::Chi));
        assert_eq!(
            zentsuppa_action(&obs, &ctx(&rule)).action_type,
            ActionType::Pass
        );
    }

    #[test]
    fn no_call_that_does_not_move_the_hand_forward() {
        let rule = GameRule::default_tenhou();
        // 345m の塊を崩す456mのチーは、役（タンヤオ）があっても向聴数が進まない。
        let obs = call_turn(rule, "345m456p678s55s2p8p", "6m");
        assert!(types(&obs).contains(&ActionType::Chi));
        assert_eq!(
            zentsuppa_action(&obs, &ctx(&rule)).action_type,
            ActionType::Pass
        );
    }

    #[test]
    fn never_daiminkan() {
        let rule = GameRule::default_tenhou();
        // 白の暗刻を持つ1向聴。大明槓もできるが、しない。ポンも向聴数が進まないので見送る。
        let obs = call_turn(rule, "555z123m456p78s2z9m", "5z");
        let kinds = types(&obs);
        assert!(kinds.contains(&ActionType::Daiminkan));
        assert_eq!(
            zentsuppa_action(&obs, &ctx(&rule)).action_type,
            ActionType::Pass
        );
    }

    #[test]
    fn call_ties_prefer_pon_then_the_smaller_chi() {
        let rule = GameRule::default_tenhou();
        // 東（場風・自風でない席1では南が自風。東は場風）をポンして切る方が、チーより先。
        let obs = call_turn(rule, "11z23m456p678s55s2p", "1z");
        let base = CandidateBase::new(&obs, &ctx(&rule));
        let options = call_options_in(&base);
        let pon = options
            .iter()
            .find(|o| o.call.action_type == ActionType::Pon)
            .unwrap();
        let mut chi = pon.clone();
        chi.call.action_type = ActionType::Chi;
        assert!(call_key(pon, &base) < call_key(&chi, &base));
        // チーは、手牌から出す牌の番号が小さい方が先。
        let mut low = chi.clone();
        let mut high = chi.clone();
        low.call.consume_tiles = vec![kind("2p") * 4, kind("3p") * 4];
        high.call.consume_tiles = vec![kind("3p") * 4, kind("4p") * 4];
        assert!(call_key(&low, &base) < call_key(&high, &base));
        // 赤5を晒さない方が先。
        let mut plain = chi.clone();
        let mut red = chi;
        plain.call.consume_tiles = vec![kind("3m") * 4, kind("5m") * 4 + 1];
        red.call.consume_tiles = vec![kind("3m") * 4, kind("5m") * 4];
        assert!(call_key(&plain, &base) < call_key(&red, &base));
    }

    #[test]
    fn ankan_when_the_hand_does_not_get_worse() {
        let rule = GameRule::default_tenhou();
        // 1111m をカンしても、456p・789s の2面子と22z・33z のシャンポン待ちでテンパイのまま。
        let (_, obs) = own_turn(rule, "1111m456p789s22z33z");
        assert!(types(&obs).contains(&ActionType::Ankan));
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Ankan);
    }

    #[test]
    fn no_ankan_when_the_hand_gets_worse() {
        let rule = GameRule::default_tenhou();
        // 111m と 123m として使っている 1m をカンすると、23m が余って1向聴に落ちる。
        let (_, obs) = own_turn(rule, "23m456p789s56z1111m");
        assert!(types(&obs).contains(&ActionType::Ankan));
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_ne!(a.action_type, ActionType::Ankan);
    }

    #[test]
    fn never_kyushu_kyuhai() {
        let rule = GameRule::default_tenhou();
        let mut state = fresh(rule);
        let (tiles, _) = parse_hand_internal("19m19p19s1234567z2m").unwrap();
        state.players[0].hand = tiles;
        state.drawn_tile = state.players[0].hand.last().copied();
        state.is_first_turn = true;
        let obs = state.get_observation(0);
        assert!(types(&obs).contains(&ActionType::KyushuKyuhai));
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_ne!(a.action_type, ActionType::KyushuKyuhai);
    }

    #[test]
    fn always_riichi_when_legal_then_keep_tenpai() {
        let rule = GameRule::default_tenhou();
        // 3面子と22z・33z のシャンポン待ちに、孤立の 9m を引いた門前の手。
        let (mut state, obs) = own_turn(rule, "123m456p789s2233z9m");
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Riichi);
        state.step(&HashMap::from([(0, a)]));
        assert_eq!(state.last_error, None);
        // リーチの後は、テンパイを保つ打牌（9m）だけが合法で、機械はそれを選ぶ。
        let obs = state.get_observation(0);
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Discard);
        assert_eq!(a.tile.map(|t| t / 4), Some(kind("9m")));
        assert!(obs.legal_actions_method().contains(&a));
    }

    #[test]
    fn riichi_even_when_the_wait_is_gone() {
        let rule = GameRule::default_tenhou();
        // 3z の単騎待ちだが、3z は他家の捨て牌に3枚見えていて、残りは0枚。
        let (mut state, _) = own_turn(rule, "123m456p789s111z3z9m");
        state.players[1].discards = vec![kind("3z") * 4, kind("3z") * 4 + 1, kind("3z") * 4 + 2];
        let obs = state.get_observation(0);
        assert!(types(&obs).contains(&ActionType::Riichi));
        assert_eq!(
            zentsuppa_action(&obs, &ctx(&rule)).action_type,
            ActionType::Riichi
        );
    }

    #[test]
    fn always_tsumo() {
        let rule = GameRule::default_tenhou();
        let (_, obs) = own_turn(rule, "123m456m789p234s5z5z");
        assert!(types(&obs).contains(&ActionType::Tsumo));
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Tsumo);
    }

    #[test]
    fn always_ron() {
        let rule = GameRule::default_tenhou();
        // 白の暗刻で役のある 3s 単騎待ち。席0が 3s を切る。
        let obs = call_turn(rule, "123m456m789p555z3s", "3s");
        assert!(types(&obs).contains(&ActionType::Ron));
        let a = zentsuppa_action(&obs, &ctx(&rule));
        assert_eq!(a.action_type, ActionType::Ron);
    }
}
