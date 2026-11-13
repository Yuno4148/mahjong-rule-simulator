//! 対局AI（第1段階）のための計算。
//!
//! 設計は「対局AI 設計メモ」による。ここで出す値は、人が数えられる事実だけで、
//! 期待値のような計算結果は入れない。

pub mod candidates;
pub mod conditions;
pub mod danger;
pub mod hand_state;
pub mod inputs;
pub mod progress;
pub mod river;
pub mod schedule;
pub mod shape;
pub mod tokens;
pub mod truth;
pub mod value;
pub mod zentsuppa;
