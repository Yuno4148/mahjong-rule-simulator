//! 候補の列挙の共通の部分。
//!
//! 切る候補・鳴きの候補・カンの候補を、「行動」「その行動の後の手牌と副露」「手の状態」の
//! 組として並べる。トークンを作る関数（[`crate::ai::tokens`]）と、全ツッパの機械
//! （[`crate::ai::zentsuppa`]）が同じ列挙を使うので、候補の数・並び・まとめ方を直す場所は
//! ここ1つである。

use std::collections::HashSet;

use crate::action::{Action, ActionType};
use crate::ai::hand_state::{HandState, HandStateContext, compute_hand_state, seen_counts};
use crate::ai::tokens::AiContext;
use crate::observation::Observation;
use crate::rule::GameRule;
use crate::types::{Meld, MeldType, TILE_MAX, Wind, is_red_five};

/// 1つの観測から候補を作るための、共通の下ごしらえ。観測から見えるものだけを使う。
pub struct CandidateBase<'a> {
    pub obs: &'a Observation,
    pub rule: &'a GameRule,
    /// 自分の席。
    pub me: usize,
    /// 自分の手牌（136種の牌の番号）。
    pub hand: Vec<u8>,
    /// 自分の副露。
    pub melds: Vec<Meld>,
    pub dora_indicators: Vec<u8>,
    /// 牌の種類ごとに、自分から見えている枚数。
    pub seen: [u8; TILE_MAX],
    /// 手の形以外のリーチの条件を満たしているか。
    pub riichi_conditions_met: bool,
}

impl<'a> CandidateBase<'a> {
    pub fn new(obs: &'a Observation, ctx: &AiContext<'a>) -> Self {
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
            riichi_conditions_met,
        }
    }

    /// 赤5か。
    pub fn red(&self, tile: u8) -> bool {
        is_red_five(tile, self.rule.aka_dora)
    }

    /// 3n+1枚の手牌と副露の手の状態。
    pub fn hand_state(&self, hand: &[u8], melds: &[Meld]) -> HandState {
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
}

/// 切る候補。
#[derive(Debug, Clone)]
pub struct DiscardOption {
    pub action: Action,
    /// ツモ切りの候補か。mjai の牌譜では同じ種類の牌が同じ番号になり、手出しとツモ切りが
    /// 行動の番号では区別できないため、候補として持たせる。
    pub tsumogiri: bool,
    /// 切った後の手牌（13枚相当）。
    pub hand: Vec<u8>,
    /// 副露（切っても変わらない）。
    pub melds: Vec<Meld>,
    /// 切った後の手の状態。
    pub state: HandState,
}

/// 鳴きの候補（見送りを含む）。
#[derive(Debug, Clone)]
pub struct CallOption {
    /// 鳴き方（見送りならパスの行動）。
    pub call: Action,
    /// 鳴いた後に切る牌。見送りと大明槓では None。
    pub discard: Option<u8>,
    /// 鳴いて切った後の手牌。見送りでは今の手牌、大明槓ではカンした後の手牌。
    pub hand: Vec<u8>,
    /// 鳴いた後の副露。見送りでは今の副露。
    pub melds: Vec<Meld>,
    /// 鳴いて切った後（見送りでは今、大明槓ではカンした後）の手の状態。
    pub state: HandState,
}

/// カンの候補（暗槓・加槓）。
#[derive(Debug, Clone)]
pub struct KanOption {
    pub action: Action,
    /// カンする牌の種類。
    pub kind: u8,
    /// カンした後の手牌。
    pub hand: Vec<u8>,
    /// カンした後の副露。
    pub melds: Vec<Meld>,
    /// カンした後の手の状態。
    pub state: HandState,
}

/// 自分の手番（14枚）の切る候補。切り方（牌の種類・赤5か・ツモ切りか）が同じものは1つにまとめる。
pub fn discard_options(obs: &Observation, ctx: &AiContext) -> Vec<DiscardOption> {
    discard_options_in(&CandidateBase::new(obs, ctx))
}

/// [`discard_options`] を、下ごしらえ済みの [`CandidateBase`] から作る。
pub fn discard_options_in(base: &CandidateBase) -> Vec<DiscardOption> {
    let obs = base.obs;
    let me = base.me;
    let key = |t: u8| (t / 4, base.red(t));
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
                    let copies = base.hand.iter().filter(|&&t| key(t) == group).count();
                    let same_number = base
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
            let hand = remove_tiles(&base.hand, &[tile]);
            let state = base.hand_state(&hand, &base.melds);
            out.push(DiscardOption {
                action,
                tsumogiri,
                hand,
                melds: base.melds.clone(),
                state,
            });
        }
    }
    out
}

/// 他家の捨て牌に対する鳴きの候補。「この形で鳴いて、この牌を切る」の組み合わせを、鳴き方
/// ごとに切れる牌すべてについて並べ（喰い替えで切れない牌は除く）、大明槓と見送りを加える。
/// 鳴けないときは空。
pub fn call_options(obs: &Observation, ctx: &AiContext) -> Vec<CallOption> {
    call_options_in(&CandidateBase::new(obs, ctx))
}

/// [`call_options`] を、下ごしらえ済みの [`CandidateBase`] から作る。
pub fn call_options_in(base: &CandidateBase) -> Vec<CallOption> {
    let obs = base.obs;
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
    let discarder = obs.current_player;
    let mut call_keys = HashSet::new();
    let mut out = Vec::new();

    for action in legal.iter().filter(|a| is_call(a)) {
        let Some(called) = action.tile else { continue };
        let consumed = &action.consume_tiles;
        let red = consumed.iter().any(|&t| base.red(t));
        let mut consumed_kinds: Vec<u8> = consumed.iter().map(|&t| t / 4).collect();
        consumed_kinds.sort();
        if !call_keys.insert((action.action_type, consumed_kinds, red)) {
            continue;
        }
        let hand_after = remove_tiles(&base.hand, consumed);
        let mut meld_tiles = consumed.clone();
        meld_tiles.push(called);
        meld_tiles.sort();
        let meld_type = match action.action_type {
            ActionType::Chi => MeldType::Chi,
            ActionType::Pon => MeldType::Pon,
            _ => MeldType::Daiminkan,
        };
        let mut melds = base.melds.clone();
        melds.push(Meld::new(
            meld_type,
            meld_tiles,
            true,
            discarder as i8,
            Some(called),
        ));

        if action.action_type == ActionType::Daiminkan {
            // 嶺上牌を引いてから切るため、切る牌は並べず、カンした後の手の状態を持つ。
            let state = base.hand_state(&hand_after, &melds);
            out.push(CallOption {
                call: action.clone(),
                discard: None,
                hand: hand_after,
                melds,
                state,
            });
            continue;
        }

        let forbidden = base
            .rule
            .kuikae_forbidden_discards(action.action_type, called, consumed);
        let mut discard_keys = HashSet::new();
        for &discard in &hand_after {
            if forbidden.iter().any(|&f| f / 4 == discard / 4) {
                continue;
            }
            if !discard_keys.insert((discard / 4, base.red(discard))) {
                continue;
            }
            let hand = remove_tiles(&hand_after, &[discard]);
            let state = base.hand_state(&hand, &melds);
            out.push(CallOption {
                call: action.clone(),
                discard: Some(discard),
                hand,
                melds: melds.clone(),
                state,
            });
        }
    }

    // 見送り：今の13枚の手の状態を持ち、切る牌はない。
    let pass = legal
        .iter()
        .find(|a| a.action_type == ActionType::Pass)
        .cloned()
        .unwrap_or_else(|| Action::new(ActionType::Pass, None, vec![], Some(obs.player_id)));
    let state = base.hand_state(&base.hand, &base.melds);
    out.push(CallOption {
        call: pass,
        discard: None,
        hand: base.hand.clone(),
        melds: base.melds.clone(),
        state,
    });
    out
}

/// 自分の手番の暗槓・加槓の候補。カンした後の手牌・副露・手の状態を持つ。
pub fn kan_options(obs: &Observation, ctx: &AiContext) -> Vec<KanOption> {
    kan_options_in(&CandidateBase::new(obs, ctx))
}

/// [`kan_options`] を、下ごしらえ済みの [`CandidateBase`] から作る。
pub fn kan_options_in(base: &CandidateBase) -> Vec<KanOption> {
    let mut keys = HashSet::new();
    let mut out = Vec::new();
    for action in base.obs.legal_actions_method() {
        let (hand, melds, kind) = match action.action_type {
            ActionType::Ankan => {
                let mut tiles = action.consume_tiles.clone();
                tiles.sort();
                let kind = tiles[0] / 4;
                let hand = remove_tiles(&base.hand, &tiles);
                let mut melds = base.melds.clone();
                melds.push(Meld::new(MeldType::Ankan, tiles, false, -1, None));
                (hand, melds, kind)
            }
            ActionType::Kakan => {
                let Some(added) = action.tile else { continue };
                let kind = added / 4;
                let hand = remove_tiles(&base.hand, &[added]);
                let mut melds = base.melds.clone();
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
        let state = base.hand_state(&hand, &melds);
        out.push(KanOption {
            action,
            kind,
            hand,
            melds,
            state,
        });
    }
    out
}

/// 手牌から、指定した牌（番号）を1枚ずつ取り除く。
pub fn remove_tiles(hand: &[u8], tiles: &[u8]) -> Vec<u8> {
    let mut rest = hand.to_vec();
    for t in tiles {
        if let Some(i) = rest.iter().position(|x| x == t) {
            rest.remove(i);
        }
    }
    rest
}
