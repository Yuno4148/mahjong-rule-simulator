//! Python entry points of the truth counter and the round schedule.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use riichienv_core::ai::schedule::round_schedule;
use riichienv_core::ai::truth::{SeatTruth, truth_with};
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;

fn bytes<'py>(py: Python<'py>, values: Vec<u8>) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &values)
}

/// Tier numbers as little-endian int16 bytes, -1 for none.
fn tier_bytes<'py>(
    py: Python<'py>,
    seats: &[SeatTruth],
    tiers: impl Fn(&SeatTruth) -> &[Option<u16>],
) -> Bound<'py, PyBytes> {
    let values = seats
        .iter()
        .flat_map(|s| tiers(s).iter().map(|t| t.map_or(-1, |t| t as i16)))
        .flat_map(i16::to_le_bytes)
        .collect();
    bytes(py, values)
}

/// The truth of a four-player game state. See `RiichiEnv.ai_truth` in `_riichienv.pyi`.
/// With `full` false, the ron and tsumo entries are left uncounted (no ron, every tier -1).
pub fn truth_dict(py: Python<'_>, state: &GameState, full: bool) -> PyResult<Py<PyAny>> {
    let t = truth_with(state, full);
    let d = PyDict::new(py);
    d.set_item(
        "shanten",
        t.seats
            .iter()
            .map(|s| i32::from(s.shanten))
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "hand_counts",
        bytes(py, t.seats.iter().flat_map(|s| s.hand_counts).collect()),
    )?;
    d.set_item(
        "ron",
        bytes(
            py,
            t.seats.iter().flat_map(|s| s.ron.map(u8::from)).collect(),
        ),
    )?;
    d.set_item("ron_tier", tier_bytes(py, &t.seats, |s| &s.ron_tier))?;
    d.set_item(
        "ron_tier_no_ippatsu",
        tier_bytes(py, &t.seats, |s| &s.ron_tier_no_ippatsu),
    )?;
    d.set_item("tsumo_tier", tier_bytes(py, &t.seats, |s| &s.tsumo_tier))?;
    d.set_item(
        "safe_tiles",
        t.seats
            .iter()
            .map(|s| i32::from(s.safe_tiles))
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "unsafe_tiles",
        t.seats
            .iter()
            .map(|s| i32::from(s.unsafe_tiles))
            .collect::<Vec<_>>(),
    )?;
    d.set_item("wall_counts", bytes(py, t.wall_counts.to_vec()))?;
    Ok(d.unbind().into())
}

/// Rounds left after this one, remaining dealer turns and the extension, from plain values.
#[pyfunction]
#[pyo3(signature = (game_mode, round_wind, oya, rule))]
pub fn ai_round_schedule(
    py: Python<'_>,
    game_mode: u8,
    round_wind: u8,
    oya: u8,
    rule: GameRule,
) -> PyResult<Py<PyAny>> {
    let s = round_schedule(game_mode, round_wind, oya, &rule);
    let d = PyDict::new(py);
    d.set_item("remaining", s.remaining)?;
    d.set_item("dealer_turns", s.dealer_turns.map(i32::from).to_vec())?;
    d.set_item("in_extension", s.in_extension)?;
    d.set_item("extension_left", s.extension_left)?;
    Ok(d.unbind().into())
}
