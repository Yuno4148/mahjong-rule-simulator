//! Python entry point of the river information processor.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use riichienv_core::ai::candidates::{
    CandidateBase, call_options_in, discard_options_in, kan_options_in,
};
use riichienv_core::ai::danger::{ComboCounts, danger_combos};
use riichienv_core::ai::river::{
    HARAI_DIM, harai_table, hard_shape_marks, safe_counts, visible_combos,
};
use riichienv_core::ai::tokens::AiContext;
use riichienv_core::observation::Observation;

fn counts(combos: &[ComboCounts]) -> impl Iterator<Item = u8> + '_ {
    combos.iter().flat_map(|c| c.to_array())
}

/// The tables of `RiichiEnv.ai_river`. See `_riichienv.pyi`.
pub fn river_dict(py: Python<'_>, obs: &Observation, ctx: &AiContext) -> PyResult<Py<PyAny>> {
    let danger = danger_combos(obs, ctx.rule);
    let base = CandidateBase::new(obs, ctx);
    let safe = |hands: Vec<&[u8]>| -> Vec<u8> {
        hands
            .into_iter()
            .flat_map(|h| safe_counts(h, &danger))
            .collect()
    };
    let discards = discard_options_in(&base);
    let calls = call_options_in(&base);
    let kans = kan_options_in(&base);
    let discard_safe = safe(discards.iter().map(|o| o.hand.as_slice()).collect());
    let call_safe = safe(calls.iter().map(|o| o.hand.as_slice()).collect());
    let kan_safe = safe(kans.iter().map(|o| o.hand.as_slice()).collect());

    let me = obs.player_id as usize;
    let visible = visible_combos(obs, ctx.rule);
    let marks = hard_shape_marks(obs);
    let harai = harai_table(&obs.river, me);
    let river = &obs.river;

    let d = PyDict::new(py);
    let shapes = PyDict::new(py);
    let put = |name: &str, data: Vec<u8>, shape: &[usize]| -> PyResult<()> {
        d.set_item(name, PyBytes::new(py, &data))?;
        shapes.set_item(name, PyTuple::new(py, shape)?)
    };
    let n = river.len();
    put(
        "danger",
        counts(&danger.iter().flatten().copied().collect::<Vec<_>>()).collect(),
        &[34, 3, 5],
    )?;
    put("discard_safe", discard_safe, &[discards.len(), 4])?;
    put("call_safe", call_safe, &[calls.len(), 4])?;
    put("kan_safe", kan_safe, &[kans.len(), 4])?;
    put("visible", counts(&visible).collect(), &[34, 5])?;
    put("river_seats", river.iter().map(|r| r.seat).collect(), &[n])?;
    put("river_tiles", river.iter().map(|r| r.tile).collect(), &[n])?;
    put(
        "river_tsumogiri",
        river.iter().map(|r| u8::from(r.tsumogiri)).collect(),
        &[n],
    )?;
    put(
        "river_danger",
        river.iter().flat_map(|r| counts(&r.danger)).collect(),
        &[n, 3, 5],
    )?;
    put(
        "hard_shape",
        marks.iter().flatten().map(|&m| u8::from(m)).collect(),
        &[3, 34],
    )?;
    put(
        "harai",
        harai.iter().flatten().flatten().copied().collect(),
        &[3, 34, HARAI_DIM],
    )?;
    d.set_item("shapes", shapes)?;
    Ok(d.unbind().into())
}
