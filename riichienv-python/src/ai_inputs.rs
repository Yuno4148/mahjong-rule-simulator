//! Python entry point of the model inputs of the redesigned game AI.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use riichienv_core::ai::inputs::{self, Groups, build_inputs};
use riichienv_core::ai::tokens::AiContext;
use riichienv_core::observation::Observation;

fn f32_bytes<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    PyBytes::new(py, &bytes)
}

fn groups<'py>(py: Python<'py>, g: Groups) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, g.iter().map(|&(n, s, l)| (n, s, l)))
}

/// Dimensions and named groups of every token kind.
pub fn layout(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    for (name, dim, g) in [
        ("round", inputs::ROUND_DIM, inputs::ROUND_GROUPS),
        ("players", inputs::PLAYER_DIM, inputs::PLAYER_GROUPS),
        ("discards", inputs::DISCARD_DIM, inputs::DISCARD_GROUPS),
        ("melds", inputs::MELD_DIM, inputs::MELD_GROUPS),
        ("kinds", inputs::KIND_DIM, inputs::KIND_GROUPS),
        ("cand", inputs::CAND_DIM, inputs::CAND_GROUPS),
    ] {
        let e = PyDict::new(py);
        e.set_item("dim", dim)?;
        e.set_item("groups", groups(py, g)?)?;
        d.set_item(name, e)?;
    }
    d.set_item("blocks", inputs::BLOCK_DIM)?;
    Ok(d.into_any().unbind())
}

/// The inputs of one observation (see the stub).
pub fn inputs_dict(
    py: Python<'_>,
    obs: &Observation,
    ctx: &AiContext,
    draw_max_shanten: Option<i8>,
) -> PyResult<Py<PyAny>> {
    // 組み立ての間は Python の縛り（GIL）を外す。ほかの卓の入力の組み立てや、GPU の計算と同時に進められる。
    let x = py.detach(|| build_inputs(obs, ctx, draw_max_shanten));
    let d = PyDict::new(py);
    d.set_item("round", f32_bytes(py, &x.round))?;
    d.set_item("players", f32_bytes(py, &x.players))?;
    d.set_item("discards", f32_bytes(py, &x.discards))?;
    d.set_item("n_discards", x.n_discards)?;
    d.set_item("melds", f32_bytes(py, &x.melds))?;
    d.set_item("n_melds", x.n_melds)?;
    d.set_item("kinds", f32_bytes(py, &x.kinds))?;
    d.set_item("cand", f32_bytes(py, &x.cand))?;
    d.set_item("n_cands", x.candidates.len())?;
    d.set_item("blocks", PyBytes::new(py, &x.blocks))?;
    d.set_item(
        "cand_kinds",
        x.candidates
            .iter()
            .map(|c| c.kind as u8)
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "cand_first",
        x.candidates
            .iter()
            .map(|c| c.first.clone())
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "cand_second",
        x.candidates.iter().map(|c| c.second).collect::<Vec<_>>(),
    )?;
    Ok(d.into_any().unbind())
}
