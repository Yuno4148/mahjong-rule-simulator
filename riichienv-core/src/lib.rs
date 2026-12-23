pub mod agari;
pub mod ai;
pub mod errors;
pub mod hand_evaluator;
pub mod hand_evaluator_3p;
pub mod score;
mod tests;
pub mod types;
pub mod yaku;
mod yaku_3p;
pub mod zan_ai;
pub mod zan_eval;

pub mod action;
pub mod game_variant;
pub mod observation;
pub mod observation_3p;
pub mod parser;
pub mod ranking;
pub mod replay;
pub mod rule;
pub mod rule_3p;
pub mod shanten;
pub mod state;
pub mod state_3p;
#[cfg(feature = "python")]
mod yaku_checker;

pub use hand_evaluator::check_riichi_candidates;
