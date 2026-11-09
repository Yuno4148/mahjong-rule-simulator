use std::collections::HashMap;

use serde::Serialize;
use wasm_bindgen::prelude::*;

use riichienv_core::action::{Action, ActionType};
use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::hand_evaluator_3p::HandEvaluator3P;
use riichienv_core::parser::{mjai_to_tid, tid_to_mjai};
use riichienv_core::rule::{GameRule, PRESET_NAMES};
use riichienv_core::state::GameState;
use riichienv_core::types::{Conditions, Meld, MeldType, Wind};
use riichienv_core::{score, yaku};

/// Input format for melds passed from JavaScript.
#[derive(serde::Deserialize)]
struct MeldInput {
    meld_type: String,
    tiles: Vec<u8>,
}

impl MeldInput {
    fn to_meld(&self) -> Meld {
        let meld_type = match self.meld_type.as_str() {
            "chi" => MeldType::Chi,
            "pon" => MeldType::Pon,
            "daiminkan" => MeldType::Daiminkan,
            "ankan" => MeldType::Ankan,
            "kakan" => MeldType::Kakan,
            _ => MeldType::Chi,
        };
        Meld::new(
            meld_type,
            self.tiles.clone(),
            meld_type != MeldType::Ankan,
            -1,
            None,
        )
    }
}

/// Input format for scoring conditions passed from JavaScript.
#[derive(Default, serde::Deserialize)]
#[serde(default)]
struct ConditionsInput {
    tsumo: bool,
    riichi: bool,
    double_riichi: bool,
    ippatsu: bool,
    haitei: bool,
    houtei: bool,
    rinshan: bool,
    chankan: bool,
    tsumo_first_turn: bool,
    renhou: bool,
    player_wind: u8,
    round_wind: u8,
    honba: u32,
    kita_count: u8,
    is_sanma: bool,
    is_kokushi_musou_13machi_double: bool,
    is_suuankou_tanki_double: bool,
    is_junsei_chuurenpoutou_double: bool,
    is_daisuushii_double: bool,
}

impl ConditionsInput {
    fn to_conditions(&self) -> Conditions {
        Conditions {
            tsumo: self.tsumo,
            riichi: self.riichi,
            double_riichi: self.double_riichi,
            ippatsu: self.ippatsu,
            haitei: self.haitei,
            houtei: self.houtei,
            rinshan: self.rinshan,
            chankan: self.chankan,
            tsumo_first_turn: self.tsumo_first_turn,
            renhou: self.renhou,
            player_wind: Wind::from(self.player_wind),
            round_wind: Wind::from(self.round_wind),
            riichi_sticks: 0,
            honba: self.honba,
            kita_count: self.kita_count,
            is_sanma: self.is_sanma,
            num_players: if self.is_sanma { 3 } else { 4 },
        }
    }
}

/// Output format for scoring results returned to JavaScript.
#[derive(Serialize)]
struct ScoreResult {
    is_win: bool,
    yakuman: bool,
    han: u32,
    fu: u32,
    ron_agari: u32,
    tsumo_agari_oya: u32,
    tsumo_agari_ko: u32,
    yaku: Vec<u32>,
    /// Han of each yaku in `yaku` (13 for each time a yakuman counts).
    yaku_han: Vec<u32>,
}

fn apply_double_yakuman_rules(score: &mut ScoreResult, conditions: &ConditionsInput) {
    if !score.yakuman || score.han <= 13 {
        return;
    }

    let mut cap = 0u32;
    for (&y, han) in score.yaku.iter().zip(score.yaku_han.iter_mut()) {
        let single = match y {
            yaku::ID_JUNSEI_CHUUREN => !conditions.is_junsei_chuurenpoutou_double,
            yaku::ID_SUANKO_TANKI => !conditions.is_suuankou_tanki_double,
            yaku::ID_KOKUSHI_13 => !conditions.is_kokushi_musou_13machi_double,
            yaku::ID_DAISUUSHI => !conditions.is_daisuushii_double,
            _ => false,
        };
        if single {
            cap += 13;
            *han = 13;
        }
    }

    if cap == 0 {
        return;
    }

    score.han = score.han.saturating_sub(cap).max(13);
    let score_res = score::calculate_score(
        score.han as u8,
        0,
        conditions.player_wind % 4 == Wind::East as u8,
        conditions.tsumo,
        conditions.honba,
        if conditions.is_sanma { 3 } else { 4 },
    );
    score.ron_agari = score_res.pay_ron;
    score.tsumo_agari_oya = score_res.pay_tsumo_oya;
    score.tsumo_agari_ko = score_res.pay_tsumo_ko;
}

fn parse_json<'a, T: serde::Deserialize<'a>>(text: &'a str, what: &str) -> Result<T, String> {
    serde_json::from_str(text).map_err(|e| format!("Failed to parse {}: {}", what, e))
}

fn parse_rule(rule_json: &str) -> Result<GameRule, String> {
    GameRule::from_json(rule_json).map_err(|e| format!("invalid GameRule: {}", e))
}

/// Serialize to plain JavaScript values (objects, arrays, numbers, null).
fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
}

/// Calculate wait tiles (machi) for a given hand.
///
/// Input: JSON array of tile IDs (136-encoding) for hand tiles.
/// Melds: JSON array of meld objects (optional).
/// Returns: JSON array of wait tile types (34-encoding).
#[wasm_bindgen]
pub fn calc_waits(tiles_json: &str, melds_json: &str) -> Result<JsValue, JsValue> {
    let tiles: Vec<u8> = serde_json::from_str(tiles_json)
        .map_err(|e| JsValue::from_str(&format!("Failed to parse tiles: {}", e)))?;

    let meld_inputs: Vec<MeldInput> = serde_json::from_str(melds_json)
        .map_err(|e| JsValue::from_str(&format!("Failed to parse melds: {}", e)))?;

    let melds: Vec<Meld> = meld_inputs.iter().map(|m| m.to_meld()).collect();

    let evaluator = HandEvaluator::new(tiles, melds);
    let waits = evaluator.get_waits_u8();

    serde_wasm_bindgen::to_value(&waits)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
}

fn score_hand(
    tiles_json: &str,
    melds_json: &str,
    win_tile: u8,
    dora_json: &str,
    ura_json: &str,
    conditions_json: &str,
    rule_json: Option<&str>,
) -> Result<ScoreResult, String> {
    let tiles: Vec<u8> = parse_json(tiles_json, "tiles")?;
    let meld_inputs: Vec<MeldInput> = parse_json(melds_json, "melds")?;
    let dora_indicators: Vec<u8> = parse_json(dora_json, "dora")?;
    let ura_indicators: Vec<u8> = parse_json(ura_json, "ura")?;
    let cond_input: ConditionsInput = parse_json(conditions_json, "conditions")?;
    let rule = rule_json.map(parse_rule).transpose()?;

    let melds: Vec<Meld> = meld_inputs.iter().map(|m| m.to_meld()).collect();
    let conditions = cond_input.to_conditions();

    let result = match (&rule, cond_input.is_sanma) {
        (Some(_), true) => return Err("rules apply to four-player hands only".to_string()),
        (Some(rule), false) => HandEvaluator::new(tiles, melds).calc_with_rule(
            win_tile,
            dora_indicators,
            ura_indicators,
            Some(conditions),
            rule,
        ),
        (None, true) => HandEvaluator3P::new(tiles, melds).calc(
            win_tile,
            dora_indicators,
            ura_indicators,
            Some(conditions),
        ),
        (None, false) => HandEvaluator::new(tiles, melds).calc(
            win_tile,
            dora_indicators,
            ura_indicators,
            Some(conditions),
        ),
    };

    let mut score = ScoreResult {
        is_win: result.is_win,
        yakuman: result.yakuman,
        han: result.han,
        fu: result.fu,
        ron_agari: result.ron_agari,
        tsumo_agari_oya: result.tsumo_agari_oya,
        tsumo_agari_ko: result.tsumo_agari_ko,
        yaku: result.yaku,
        yaku_han: result.yaku_han,
    };
    // A rule already applies its own double yakuman settings.
    if rule.is_none() {
        apply_double_yakuman_rules(&mut score, &cond_input);
    }
    Ok(score)
}

/// Calculate score for a winning hand.
///
/// Input: hand tiles (136-encoding), win tile, dora indicators, and conditions.
/// `rule_json`: a GameRule as JSON for a four-player hand. Without it the score
/// follows RiichiEnv (Tenhou values with the double yakuman flags of `conditions`).
/// Returns: score result as JSON.
#[wasm_bindgen]
pub fn calc_score(
    tiles_json: &str,
    melds_json: &str,
    win_tile: u8,
    dora_json: &str,
    ura_json: &str,
    conditions_json: &str,
    rule_json: Option<String>,
) -> Result<JsValue, JsValue> {
    let score = score_hand(
        tiles_json,
        melds_json,
        win_tile,
        dora_json,
        ura_json,
        conditions_json,
        rule_json.as_deref(),
    )
    .map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&score)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
}

/// Convert MJAI tile string to 136-encoding tile ID.
#[wasm_bindgen]
pub fn mjai_to_tile_id(mjai: &str) -> Option<u8> {
    mjai_to_tid(mjai)
}

/// Convert 136-encoding tile ID to MJAI tile string.
/// `red_fives`: whether the game uses red fives (`aka_dora` of the rule).
#[wasm_bindgen]
pub fn tile_id_to_mjai(tid: u8, red_fives: bool) -> String {
    tid_to_mjai(tid, red_fives)
}

/// Names of the rule presets.
#[wasm_bindgen]
pub fn rule_preset_names() -> Vec<String> {
    PRESET_NAMES.iter().map(|name| name.to_string()).collect()
}

/// A rule preset as GameRule JSON.
#[wasm_bindgen]
pub fn rule_preset(name: &str) -> Result<String, JsValue> {
    GameRule::preset(name)
        .map(|rule| rule.to_json())
        .ok_or_else(|| {
            JsValue::from_str(&format!(
                "unknown rule preset '{}' (expected one of {:?})",
                name, PRESET_NAMES
            ))
        })
}

/// Check GameRule JSON and return the whole rule as JSON. Items the JSON
/// leaves out take the Tenhou values; unknown items and values the rule
/// cannot use are errors.
#[wasm_bindgen]
pub fn rule_normalize(rule_json: &str) -> Result<String, JsValue> {
    parse_rule(rule_json)
        .map(|rule| rule.to_json())
        .map_err(|e| JsValue::from_str(&e))
}

/// A legal action and its MJAI message.
#[derive(Serialize)]
struct LegalAction {
    action: Action,
    mjai: serde_json::Value,
}

/// What a seat sees: its legal actions and the MJAI events it has not seen
/// yet (other players' hands and draws are hidden as "?").
#[derive(Serialize)]
struct SeatObservation {
    legal_actions: Vec<LegalAction>,
    new_events: Vec<serde_json::Value>,
}

/// A four-player game played in the browser, as `RiichiEnv` in Python:
/// each seat chooses one of its legal actions and `step` moves the game on.
#[wasm_bindgen]
pub struct Game {
    state: GameState,
}

impl Game {
    fn create(game_mode: &str, seed: Option<u64>, rule_json: &str) -> Result<Self, String> {
        let mode = match game_mode {
            "4p-single" => 0,
            "4p-east" => 1,
            "4p-half" => 2,
            _ => return Err(format!("unknown game mode: {}", game_mode)),
        };
        let rule = parse_rule(rule_json)?;
        Ok(Self {
            state: GameState::new(mode, false, seed, 0, rule),
        })
    }

    fn observation(&mut self, pid: u8) -> Result<SeatObservation, String> {
        if pid >= 4 {
            return Err(format!("no seat {}", pid));
        }
        let red_fives = self.state.rule.aka_dora;
        let drawn_tile = self.state.drawn_tile;
        let obs = self.state.get_observation(pid);
        let legal_actions = obs
            .legal_actions_method()
            .into_iter()
            .map(|action| {
                let mut mjai: serde_json::Value =
                    serde_json::from_str(&action.to_mjai(red_fives)).expect("valid JSON");
                // A discard of the drawn tile is tsumogiri, as in the dahai event.
                if action.action_type == ActionType::Discard {
                    mjai["tsumogiri"] = (action.tile == drawn_tile).into();
                }
                LegalAction { action, mjai }
            })
            .collect();
        let new_events = obs
            .new_events()
            .iter()
            .map(|e| serde_json::from_str(e).expect("valid JSON"))
            .collect();
        Ok(SeatObservation {
            legal_actions,
            new_events,
        })
    }

    fn apply(&mut self, actions_json: &str) -> Result<(), String> {
        let actions: HashMap<u8, Action> = parse_json(actions_json, "actions")?;
        self.state.step(&actions);
        match &self.state.last_error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
}

#[wasm_bindgen]
impl Game {
    /// `game_mode`: "4p-single", "4p-east" or "4p-half".
    /// `seed`: seed of the walls (random when omitted). `rule_json`: GameRule JSON.
    #[wasm_bindgen(constructor)]
    pub fn new(game_mode: &str, seed: Option<u64>, rule_json: &str) -> Result<Game, JsValue> {
        Self::create(game_mode, seed, rule_json).map_err(|e| JsValue::from_str(&e))
    }

    /// Legal actions and new MJAI events of a seat:
    /// `{legal_actions: [{action, mjai}], new_events: [event]}`.
    pub fn observe(&mut self, pid: u8) -> Result<JsValue, JsValue> {
        let obs = self.observation(pid).map_err(|e| JsValue::from_str(&e))?;
        to_js(&obs)
    }

    /// Move the game on. `actions_json`: `{seat: action}` with actions taken
    /// from `observe`. With no legal actions for anyone (between rounds), pass `{}`.
    pub fn step(&mut self, actions_json: &str) -> Result<(), JsValue> {
        self.apply(actions_json).map_err(|e| JsValue::from_str(&e))
    }

    /// Seats that are to act.
    pub fn active_players(&self) -> Vec<u8> {
        self.state.active_players.clone()
    }

    pub fn done(&self) -> bool {
        self.state.is_done
    }

    /// The whole game log, one MJAI event (JSON) per element.
    pub fn mjai_log(&self) -> Vec<String> {
        self.state.mjai_log.clone()
    }

    pub fn scores(&self) -> Vec<i32> {
        self.state.players.iter().map(|p| p.score).collect()
    }

    /// Ranks (1 to 4) by the rule.
    pub fn ranks(&self) -> Vec<u32> {
        self.state.ranks().into_iter().map(|r| r as u32).collect()
    }

    /// Points: (score - return score) / 1,000 + rank points of the rule.
    pub fn points(&self) -> Vec<f64> {
        self.state.points()
    }

    /// Riichi deposits left on the table.
    pub fn riichi_sticks(&self) -> u32 {
        self.state.riichi_sticks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_yakuman_score(yaku_id: u32) -> ScoreResult {
        ScoreResult {
            is_win: true,
            yakuman: true,
            han: 26,
            fu: 0,
            ron_agari: 64000,
            tsumo_agari_oya: 32000,
            tsumo_agari_ko: 16000,
            yaku: vec![yaku_id],
            yaku_han: vec![26],
        }
    }

    #[test]
    fn tenhou_default_caps_suuankou_tanki_to_single_yakuman() {
        let conditions = ConditionsInput {
            player_wind: Wind::South as u8,
            ..Default::default()
        };
        let mut score = double_yakuman_score(yaku::ID_SUANKO_TANKI);

        apply_double_yakuman_rules(&mut score, &conditions);

        assert_eq!(score.han, 13);
        assert_eq!(score.yaku_han, vec![13]);
        assert_eq!(score.ron_agari, 32000);
    }

    #[test]
    fn enabled_suuankou_tanki_rule_keeps_double_yakuman() {
        let conditions = ConditionsInput {
            player_wind: Wind::South as u8,
            is_suuankou_tanki_double: true,
            ..Default::default()
        };
        let mut score = double_yakuman_score(yaku::ID_SUANKO_TANKI);

        apply_double_yakuman_rules(&mut score, &conditions);

        assert_eq!(score.han, 26);
        assert_eq!(score.yaku_han, vec![26]);
        assert_eq!(score.ron_agari, 64000);
    }

    fn preset_json(name: &str) -> String {
        GameRule::preset(name).unwrap().to_json()
    }

    /// Riichi, tanyao and pinfu with the 5m of id 16, won by ron on 4p by a non-dealer.
    fn riichi_pinfu_ron(rule_json: Option<&str>) -> ScoreResult {
        score_hand(
            "[4, 8, 12, 16, 20, 24, 40, 44, 92, 96, 100, 53, 54]",
            "[]",
            48,
            "[108]",
            "[112]",
            r#"{"riichi": true, "player_wind": 1}"#,
            rule_json,
        )
        .unwrap()
    }

    #[test]
    fn score_follows_red_fives_and_kiriage_of_the_rule() {
        // Tenhou: red five counted, 4 han 30 fu without kiriage.
        let tenhou = riichi_pinfu_ron(Some(&preset_json("tenhou")));
        assert_eq!((tenhou.han, tenhou.fu, tenhou.ron_agari), (4, 30, 7700));
        assert_eq!(tenhou.yaku_han.iter().sum::<u32>(), 4);
        assert_eq!(riichi_pinfu_ron(None).ron_agari, 7700);

        // Saikouisen: no red fives, so 3 han.
        let saikouisen = riichi_pinfu_ron(Some(&preset_json("saikouisen")));
        assert_eq!((saikouisen.han, saikouisen.ron_agari), (3, 3900));

        // Kyoukai with red fives: 4 han 30 fu rounds up to mangan.
        let mut rule = GameRule::default_kyoukai();
        rule.aka_dora = true;
        let kiriage = riichi_pinfu_ron(Some(&rule.to_json()));
        assert_eq!((kiriage.han, kiriage.ron_agari), (4, 8000));
    }

    #[test]
    fn score_rejects_rule_for_three_players() {
        let result = score_hand(
            "[]",
            "[]",
            0,
            "[]",
            "[]",
            r#"{"is_sanma": true}"#,
            Some(&preset_json("tenhou")),
        );
        assert!(result.is_err());
    }

    #[test]
    fn tile_notation_follows_red_fives() {
        assert_eq!(tile_id_to_mjai(16, true), "5mr");
        assert_eq!(tile_id_to_mjai(16, false), "5m");
        assert_eq!(tile_id_to_mjai(17, true), "5m");
    }

    #[test]
    fn rule_presets_and_validation() {
        assert_eq!(rule_preset_names(), PRESET_NAMES);
        let rule = parse_rule(r#"{"ura_dora": false}"#).unwrap();
        assert_eq!(
            rule,
            GameRule {
                ura_dora: false,
                ..GameRule::default_tenhou()
            }
        );
        assert!(parse_rule(r#"{"sanchaho_is_draw": false}"#).is_err());
        assert!(parse_rule(r#"{"noten_penalty": 1000}"#).is_err());
    }

    #[test]
    fn game_rejects_unknown_mode_and_invalid_rule() {
        let tenhou = preset_json("tenhou");
        assert!(Game::create("3p-half", Some(1), &tenhou).is_err());
        assert!(Game::create("4p-half", Some(1), r#"{"honba_points": 1000}"#).is_err());
        let mut game = Game::create("4p-half", Some(1), &tenhou).unwrap();
        assert!(game.observation(4).is_err());
        assert!(game.apply("not json").is_err());
    }

    #[test]
    fn seat_sees_only_its_own_hand() {
        let mut game = Game::create("4p-half", Some(1), &preset_json("tenhou")).unwrap();
        let events = game.observation(1).unwrap().new_events;
        let start = events.iter().find(|e| e["type"] == "start_kyoku").unwrap();
        let tehais = start["tehais"].as_array().unwrap();
        for (seat, hand) in tehais.iter().enumerate() {
            let hidden = hand.as_array().unwrap().iter().all(|t| t == "?");
            assert_eq!(hidden, seat != 1);
        }
        // Events already seen are not sent again.
        assert!(game.observation(1).unwrap().new_events.is_empty());
    }

    #[test]
    fn only_the_drawn_tile_is_discarded_as_tsumogiri() {
        let mut game = Game::create("4p-half", Some(1), &preset_json("tenhou")).unwrap();
        let drawn = game.state.drawn_tile;
        assert!(drawn.is_some());
        let dealer = game.state.current_player;
        let discards: Vec<_> = game
            .observation(dealer)
            .unwrap()
            .legal_actions
            .into_iter()
            .filter(|a| a.action.action_type == ActionType::Discard)
            .collect();
        assert_eq!(discards.len(), 14);
        for discard in discards {
            assert_eq!(discard.mjai["tsumogiri"], discard.action.tile == drawn);
        }
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// Play to the end, winning when possible and otherwise acting at random.
    /// Actions go through JSON as they do from JavaScript.
    fn play(game: &mut Game, seed: u64) -> Vec<String> {
        let mut rng = Rng(seed * 2654435761 + 1);
        let mut shown = Vec::new();
        for _ in 0..100_000 {
            if game.state.is_done {
                break;
            }
            let mut actions = HashMap::new();
            for pid in 0..4 {
                let obs = game.observation(pid).unwrap();
                shown.extend(obs.legal_actions.iter().map(|a| a.mjai.to_string()));
                let legal = obs.legal_actions;
                if legal.is_empty() {
                    continue;
                }
                let win = legal.iter().position(|a| {
                    matches!(a.action.action_type, ActionType::Tsumo | ActionType::Ron)
                });
                let choice = win.unwrap_or_else(|| rng.below(legal.len()));
                actions.insert(pid, serde_json::to_value(&legal[choice].action).unwrap());
            }
            game.apply(&serde_json::to_string(&actions).unwrap())
                .unwrap();
        }
        assert!(game.state.is_done);
        shown
    }

    /// As the practice screen does, every seat with legal actions picks one and
    /// the game moves on, with rons declined half of the time. A ron and the
    /// calls on a discard are never offered together, and every game ends.
    #[test]
    fn ron_and_calls_are_offered_in_turn_through_the_game() {
        for name in PRESET_NAMES {
            for seed in 1..=5 {
                let rule = GameRule::preset(name).unwrap();
                let mut game = Game::create("4p-half", Some(seed), &rule.to_json()).unwrap();
                let mut rng = Rng(seed * 2654435761 + 7);
                for _ in 0..100_000 {
                    if game.state.is_done {
                        break;
                    }
                    let mut actions = HashMap::new();
                    for pid in 0..4 {
                        let legal = game.observation(pid).unwrap().legal_actions;
                        if legal.is_empty() {
                            continue;
                        }
                        let kinds: Vec<_> = legal.iter().map(|a| a.action.action_type).collect();
                        // The ron and the calls on a discard are never offered together.
                        let calls = [ActionType::Chi, ActionType::Pon, ActionType::Daiminkan];
                        assert!(
                            !(kinds.contains(&ActionType::Ron)
                                && kinds.iter().any(|k| calls.contains(k)))
                        );
                        let ron = kinds.iter().position(|&k| k == ActionType::Ron);
                        let tsumo = kinds.iter().position(|&k| k == ActionType::Tsumo);
                        let choice = match (ron, tsumo) {
                            (_, Some(i)) => i,
                            (Some(i), _) if rng.below(2) == 0 => i,
                            (Some(_), _) => {
                                kinds.iter().position(|&k| k == ActionType::Pass).unwrap()
                            }
                            _ => rng.below(legal.len()),
                        };
                        actions.insert(pid, serde_json::to_value(&legal[choice].action).unwrap());
                    }
                    game.apply(&serde_json::to_string(&actions).unwrap())
                        .unwrap();
                }
                assert!(game.state.is_done, "{name} seed {seed}");
            }
        }
    }

    #[test]
    fn every_preset_plays_a_game_to_the_end() {
        for name in PRESET_NAMES {
            for seed in [1, 2] {
                let rule = GameRule::preset(name).unwrap();
                let mut game = Game::create("4p-half", Some(seed), &rule.to_json()).unwrap();
                let shown = play(&mut game, seed);

                let scores = game.scores();
                let total: i32 = scores.iter().sum();
                assert_eq!(
                    total + game.riichi_sticks() as i32 * 1000,
                    4 * rule.starting_score
                );
                assert_eq!(
                    game.points(),
                    riichienv_core::ranking::points(&scores, &rule)
                );
                let mut ranks = game.ranks();
                ranks.sort();
                assert_eq!(ranks[0], 1);

                let log = game.mjai_log();
                assert!(log[0].contains("start_game"));
                assert!(log.last().unwrap().contains("end_game"));
                let red = ["5mr", "5pr", "5sr"];
                let shows_red = log
                    .iter()
                    .chain(&shown)
                    .any(|t| red.iter().any(|r| t.contains(r)));
                assert!(
                    rule.aka_dora || !shows_red,
                    "{name}: red five without red fives"
                );
            }
        }
    }
}
