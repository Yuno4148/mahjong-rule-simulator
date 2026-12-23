//! ザンルールの対局AIの入力の計算（docs/sanma_zan_ai_design.md）。
//!
//! 四人打ちの対局AI（`crate::ai`）とは別に作る。四人打ちのコードには手を入れない。

pub mod bonus;
pub mod danger;
pub mod hand;
pub mod points;
pub mod profile;
pub mod standing;
#[cfg(test)]
mod tests;
pub mod tokens;
pub mod view;
