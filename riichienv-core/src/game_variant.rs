use crate::rule::GameRule;
use crate::state::GameState;
use crate::state_3p::GameState3P;

#[derive(Debug, Clone)]
pub enum GameStateVariant {
    FourPlayer(Box<GameState>),
    ThreePlayer(Box<GameState3P>),
}

impl GameStateVariant {
    /// 三人打ちの設定 `sanma` で、三人打ちの状態を作る（`game_mode` は3〜5）。
    pub fn new_sanma(
        game_mode: u8,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        sanma: crate::rule_3p::SanmaRule,
    ) -> Result<Self, String> {
        if game_mode < 3 {
            return Err("SanmaRule は三人打ち（game_mode 3〜5）だけ".into());
        }
        Ok(GameStateVariant::ThreePlayer(Box::new(
            GameState3P::new_sanma(game_mode, skip_mjai_logging, seed, round_wind, sanma)?,
        )))
    }

    pub fn new(
        game_mode: u8,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: u8,
        rule: GameRule,
    ) -> Self {
        if game_mode >= 3 {
            GameStateVariant::ThreePlayer(Box::new(GameState3P::new(
                game_mode,
                skip_mjai_logging,
                seed,
                round_wind,
                rule,
            )))
        } else {
            GameStateVariant::FourPlayer(Box::new(GameState::new(
                game_mode,
                skip_mjai_logging,
                seed,
                round_wind,
                rule,
            )))
        }
    }

    pub fn num_players(&self) -> u8 {
        match self {
            GameStateVariant::FourPlayer(s) => s.mode.num_players(),
            GameStateVariant::ThreePlayer(_) => 3,
        }
    }

    pub fn is_three_player(&self) -> bool {
        matches!(self, GameStateVariant::ThreePlayer(_))
    }
}
