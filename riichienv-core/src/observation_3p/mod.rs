#[cfg(feature = "python")]
mod encode;
#[cfg(feature = "python")]
pub(crate) mod helpers;
#[cfg(feature = "python")]
mod python;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};

use crate::action::{Action, Action3P, ActionType};
use crate::errors::{RiichiError, RiichiResult};
use crate::types::Meld;

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", get_all, from_py_object)
)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation3P {
    pub player_id: u8,
    pub hands: [Vec<u32>; 3],
    pub melds: [Vec<Meld>; 3],
    pub discards: [Vec<u32>; 3],
    pub dora_indicators: Vec<u32>,
    pub scores: [i32; 3],
    pub riichi_declared: [bool; 3],

    pub(crate) _legal_actions: Vec<Action3P>,

    pub(crate) events: Vec<String>,

    pub honba: u8,
    pub riichi_sticks: u32,
    pub round_wind: u8,
    pub oya: u8,
    pub kyoku_index: u8,
    pub waits: Vec<u8>,
    pub is_tenpai: bool,
    pub tsumogiri_flags: [Vec<bool>; 3],
    pub riichi_sutehais: [Option<u8>; 3],
    pub last_tedashis: [Option<u8>; 3],
    pub last_discard: Option<u32>,
    #[serde(default)]
    pub drawn_tile: Option<u8>,
    /// Every discard from this initial hand is recorded as tedashi, including
    /// the drawn tile. Keep drawn_tile available for winning and hand features.
    #[serde(default)]
    pub forced_tedashi: bool,
    /// ザンルールの進行の観測か（行動の番号の表は `ACTION_SPACE_3P_RULES` の大きさ）。
    #[serde(default)]
    pub zan: bool,
    /// ザンルール：半荘のチップの増減（席ごと）。
    #[serde(default)]
    pub chips: [i32; 3],
    /// ザンルール：抜いた華牌（席ごと）。
    #[serde(default)]
    pub flowers: [Vec<u32>; 3],
    /// ザンルール：オープンリーチで見せている手牌（見せていない席は空）。
    #[serde(default)]
    pub open_hands: [Vec<u32>; 3],
    /// ザンルール：流局時のテンパイの宣言（宣言した席だけ。1 テンパイ、0 ノーテン、-1 まだ）。
    #[serde(default = "undeclared")]
    pub declared: [i8; 3],
    /// ザンルール：局の中の場面（"play"・"pocchi"・"declare"・"all_last"）。
    #[serde(default)]
    pub zan_stage: String,
    /// ザンルール：起親の席。
    #[serde(default)]
    pub start_oya: u8,
    /// ザンルール：ツモれる山の残り枚数。
    #[serde(default)]
    pub wall_remaining: u8,
    /// ザンルール：この局のカンの回数。
    #[serde(default)]
    pub kan_count: u8,
    /// ザンルール：補充の牌の残り（8枚から、華牌とカンで引いた分を引く）。
    #[serde(default)]
    pub replacement_left: u8,
    /// ザンルール：各席の一発の権利。
    #[serde(default)]
    pub ippatsu: [bool; 3],
    /// ザンルール：各席がダブル立直か。
    #[serde(default)]
    pub double_riichi: [bool; 3],
    /// ザンルール：捨て牌の並び。1枚ごとに21個の値：席、牌の番号、局の中の何枚目か、ツモ切りか、リーチ宣言牌か、
    /// 鳴かれたか、切られた時点で各席（席の番号順）に当たりえたコンボ数（両面・嵌張・辺張・シャンポン・単騎 × 3席）。
    #[serde(default)]
    pub river_zan: Vec<Vec<i32>>,
    /// ザンルール：各席（席の番号順）に対する、いまの現物（34種類）。
    #[serde(default)]
    pub genbutsu: Vec<Vec<bool>>,
    /// ザンルール：半荘のチップの内訳（祝儀、飛び賞、精算）。
    #[serde(default)]
    pub chips_bonus: [i32; 3],
    #[serde(default)]
    pub chips_tobi: [i32; 3],
    #[serde(default)]
    pub chips_settle: [i32; 3],
    /// ザンルール：白ポッチのアガリ牌を選ぶ場面で、見せた裏ドラ表示牌（それ以外の場面は空）。
    #[serde(default)]
    pub ura_shown: Vec<u32>,
    /// ザンルール：この局が連荘の局か。
    #[serde(default)]
    pub renchan: bool,
}

fn undeclared() -> [i8; 3] {
    [-1; 3]
}

/// Pure Rust methods (no PyO3 dependency).
impl Observation3P {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        player_id: u8,
        hands: [Vec<u8>; 3],
        melds: [Vec<Meld>; 3],
        discards: [Vec<u8>; 3],
        dora_indicators: Vec<u8>,
        scores: [i32; 3],
        riichi_declared: [bool; 3],
        legal_actions: Vec<Action>,
        events: Vec<String>,
        honba: u8,
        riichi_sticks: u32,
        round_wind: u8,
        oya: u8,
        kyoku_index: u8,
        waits: Vec<u8>,
        is_tenpai: bool,
        riichi_sutehais: [Option<u8>; 3],
        last_tedashis: [Option<u8>; 3],
        last_discard: Option<u32>,
        drawn_tile: Option<u8>,
    ) -> Self {
        let hands_u32 = hands.map(|h| h.into_iter().map(|x| x as u32).collect());
        let discards_u32 = discards.map(|d| d.into_iter().map(|x| x as u32).collect());
        let dora_u32 = dora_indicators.iter().map(|&x| x as u32).collect();

        Self {
            player_id,
            hands: hands_u32,
            melds,
            discards: discards_u32,
            dora_indicators: dora_u32,
            scores,
            riichi_declared,
            _legal_actions: legal_actions
                .into_iter()
                .map(Action3P::from_action)
                .collect(),
            events,
            honba,
            riichi_sticks,
            round_wind,
            oya,
            kyoku_index,
            waits,
            is_tenpai,
            tsumogiri_flags: Default::default(),
            riichi_sutehais,
            last_tedashis,
            last_discard,
            drawn_tile,
            forced_tedashi: false,
            zan: false,
            chips: [0; 3],
            flowers: Default::default(),
            open_hands: Default::default(),
            declared: [-1; 3],
            zan_stage: String::new(),
            start_oya: 0,
            wall_remaining: 0,
            kan_count: 0,
            replacement_left: 0,
            ippatsu: [false; 3],
            double_riichi: [false; 3],
            river_zan: Vec::new(),
            genbutsu: Vec::new(),
            chips_bonus: [0; 3],
            chips_tobi: [0; 3],
            chips_settle: [0; 3],
            ura_shown: Vec::new(),
            renchan: false,
        }
    }

    /// 行動の番号の表の大きさ（ザンルールは、足した行動の分だけ広い）。
    pub fn action_space(&self) -> usize {
        if self.zan {
            crate::action::ACTION_SPACE_3P_RULES
        } else {
            crate::action::ACTION_SPACE_3P
        }
    }

    pub fn legal_actions_method(&self) -> Vec<Action3P> {
        self._legal_actions.clone()
    }

    pub fn find_action(&self, action_id: usize) -> Option<Action3P> {
        // Prefer non-red-five candidates so that 5m/5p/5s discards do not
        // accidentally drop the akadora when a normal 5 is also legal.
        let mut fallback: Option<&Action3P> = None;
        for action in &self._legal_actions {
            let Ok(idx) = action.encode() else {
                continue;
            };
            if (idx as usize) != action_id {
                continue;
            }
            if is_red_five_discard(&action.0) {
                fallback.get_or_insert(action);
            } else {
                return Some(action.clone());
            }
        }
        fallback.cloned()
    }

    /// Return absolute player indices in relative order: [self, next, prev].
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn rel_order(&self) -> [usize; 3] {
        let pid = self.player_id as usize;
        [pid, (pid + 1) % 3, (pid + 2) % 3]
    }

    pub fn new_events(&self) -> Vec<String> {
        self.events.clone()
    }

    /// Serialize this Observation3P to a base64-encoded JSON string.
    pub fn serialize_to_base64(&self) -> RiichiResult<String> {
        let json = serde_json::to_vec(self).map_err(|e| RiichiError::Serialization {
            message: format!("serialization failed: {e}"),
        })?;
        Ok(BASE64.encode(&json))
    }

    /// Deserialize an Observation3P from a base64-encoded JSON string.
    pub fn deserialize_from_base64(s: &str) -> RiichiResult<Self> {
        let bytes = BASE64.decode(s).map_err(|e| RiichiError::Serialization {
            message: format!("base64 decode failed: {e}"),
        })?;
        let obs: Observation3P =
            serde_json::from_slice(&bytes).map_err(|e| RiichiError::Serialization {
                message: format!("JSON deserialize failed: {e}"),
            })?;
        Ok(obs)
    }
}

fn is_red_five_discard(action: &Action) -> bool {
    matches!(action.action_type, ActionType::Discard)
        && matches!(action.tile, Some(16) | Some(52) | Some(88))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs_with_actions(actions: Vec<Action>) -> Observation3P {
        Observation3P::new(
            0,
            [vec![], vec![], vec![]],
            [vec![], vec![], vec![]],
            [vec![], vec![], vec![]],
            vec![],
            [35000, 35000, 35000],
            [false, false, false],
            actions,
            vec![],
            0,
            0,
            0,
            0,
            0,
            vec![],
            false,
            [None, None, None],
            [None, None, None],
            None,
            None,
        )
    }

    fn discard(tile: u8) -> Action {
        Action::new(ActionType::Discard, Some(tile), vec![], Some(0))
    }

    #[test]
    fn find_action_3p_prefers_non_red_5p() {
        let obs = obs_with_actions(vec![discard(52), discard(54)]);
        // 5p compact id matches the encoded discard id of either action.
        let id = obs._legal_actions[0].encode().unwrap() as usize;
        let chosen = obs.find_action(id).expect("discard 5p should resolve");
        assert_eq!(chosen.0.tile, Some(54), "non-red 5p must win over red 5p");
    }

    #[test]
    fn find_action_3p_prefers_non_red_5s() {
        let obs = obs_with_actions(vec![discard(88), discard(90)]);
        let id = obs._legal_actions[0].encode().unwrap() as usize;
        let chosen = obs.find_action(id).expect("discard 5s should resolve");
        assert_eq!(chosen.0.tile, Some(90));
    }

    #[test]
    fn find_action_3p_falls_back_to_red_when_only_red_legal() {
        let obs = obs_with_actions(vec![discard(52)]);
        let id = obs._legal_actions[0].encode().unwrap() as usize;
        let chosen = obs.find_action(id).expect("red-only 5p must still resolve");
        assert_eq!(chosen.0.tile, Some(52));
    }
}
