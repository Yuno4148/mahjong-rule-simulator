//! Python entry points of the condition calculator and the round progress.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use riichienv_core::ai::conditions::{ConditionTable, DRAW_GROUP, Kind, SeatView, Situation};
use riichienv_core::ai::progress::round_progress;
use riichienv_core::observation::Observation;
use riichienv_core::rule::GameRule;
use riichienv_core::state::round_flow::NextStep;

const COLUMNS: &str = "kind winner loser tier han fu tenpai delta0 delta1 delta2 delta3 \
    score0 score1 score2 score3 rank0 rank1 rank2 rank3 renchan game_end next_round_wind next_oya \
    next_honba next_sticks end_score0 end_score1 end_score2 end_score3 end_rank0 end_rank1 \
    end_rank2 end_rank3 end_over_start";

const N_COLUMNS: usize = 34;

fn bytes<'py, const N: usize>(
    py: Python<'py>,
    values: impl IntoIterator<Item = [u8; N]>,
) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &values.into_iter().flatten().collect::<Vec<u8>>())
}

fn i32_bytes<'py>(py: Python<'py>, values: impl IntoIterator<Item = i32>) -> Bound<'py, PyBytes> {
    bytes(py, values.into_iter().map(i32::to_le_bytes))
}

pub fn situation(
    scores: [i32; 4],
    oya: u8,
    round_wind: u8,
    honba: u8,
    sticks: u32,
    game_mode: u8,
) -> Situation {
    Situation {
        scores,
        oya,
        round_wind,
        honba,
        sticks,
        game_mode,
    }
}

fn option_index(v: Option<usize>) -> i64 {
    v.map_or(-1, |i| i as i64)
}

fn view_dict<'py>(py: Python<'py>, view: &SeatView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ranks", i32_bytes(py, view.ranks.iter().map(|&r| r as i32)))?;
    d.set_item("gaps", i32_bytes(py, view.gaps.iter().flatten().copied()))?;
    d.set_item(
        "up",
        view.up.iter().map(|&v| option_index(v)).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "down",
        view.down
            .iter()
            .map(|&v| option_index(v))
            .collect::<Vec<_>>(),
    )?;
    Ok(d)
}

pub fn table_dict<'py>(py: Python<'py>, table: &ConditionTable) -> PyResult<Py<PyAny>> {
    let seat = |v: Option<u8>| v.map_or(-1, i32::from);
    let mut ints: Vec<i32> = Vec::with_capacity(table.rows.len() * N_COLUMNS);
    let mut points: Vec<f64> = Vec::new();
    for r in &table.rows {
        let kind = match r.kind {
            Kind::Ron => 0,
            Kind::Tsumo => 1,
            Kind::Draw => 2,
        };
        let mask = (0..4).fold(0, |m, i| m | (i32::from(r.tenpai[i]) << i));
        ints.extend([
            kind,
            seat(r.winner),
            seat(r.loser),
            r.tier as i32,
            r.han as i32,
            r.fu as i32,
            mask,
        ]);
        ints.extend(r.deltas);
        ints.extend(r.scores);
        ints.extend(r.ranks.map(i32::from));
        ints.push(i32::from(r.renchan));
        match r.next {
            NextStep::NextRound(p) => ints.extend([
                0,
                p.round_wind as i32,
                p.oya as i32,
                p.honba as i32,
                p.sticks as i32,
            ]),
            NextStep::GameEnd { sticks, .. } => ints.extend([1, 0, 0, 0, sticks as i32]),
        }
        match &r.end {
            Some(e) => {
                ints.extend(e.scores);
                ints.extend(e.ranks.map(i32::from));
                ints.push(e.over_start as i32);
                points.extend(e.points);
            }
            None => {
                ints.extend([0; 9]);
                points.extend([0.0; 4]);
            }
        }
    }
    debug_assert_eq!(ints.len(), table.rows.len() * N_COLUMNS);
    let d = PyDict::new(py);
    d.set_item("rows", table.rows.len())?;
    d.set_item("columns", COLUMNS.split_whitespace().collect::<Vec<_>>())?;
    d.set_item("table", i32_bytes(py, ints))?;
    d.set_item(
        "end_points",
        bytes(py, points.into_iter().map(f64::to_le_bytes)),
    )?;
    d.set_item(
        "end_points_columns",
        vec!["points0", "points1", "points2", "points3"],
    )?;
    d.set_item(
        "groups",
        i32_bytes(
            py,
            table.groups.iter().flat_map(|&(s, n)| [s as i32, n as i32]),
        ),
    )?;
    d.set_item("draw_group", DRAW_GROUP)?;
    d.set_item("current_ranks", table.current_ranks.map(i32::from).to_vec())?;
    let views = (0..4u8)
        .map(|s| view_dict(py, &table.seat_view(s)))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("views", views)?;
    Ok(d.unbind().into())
}

/// Conditions of a round from plain values. See `_riichienv.pyi`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (scores, oya, round_wind, honba, sticks, game_mode, rule))]
pub fn ai_conditions(
    py: Python<'_>,
    scores: [i32; 4],
    oya: u8,
    round_wind: u8,
    honba: u8,
    sticks: u32,
    game_mode: u8,
    rule: GameRule,
) -> PyResult<Py<PyAny>> {
    let sit = situation(scores, oya, round_wind, honba, sticks, game_mode);
    table_dict(py, &ConditionTable::new(sit, &rule))
}

/// The row of the conditions a win falls on, or None.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (scores, oya, round_wind, honba, sticks, game_mode, rule, winner, target, han, fu, yakuman=false))]
pub fn ai_condition_fit(
    scores: [i32; 4],
    oya: u8,
    round_wind: u8,
    honba: u8,
    sticks: u32,
    game_mode: u8,
    rule: GameRule,
    winner: u8,
    target: u8,
    han: u32,
    fu: u8,
    yakuman: bool,
) -> Option<usize> {
    let sit = situation(scores, oya, round_wind, honba, sticks, game_mode);
    ConditionTable::new(sit, &rule).fit(&rule, (winner, target), han, fu, yakuman)
}

/// Remaining draws of every seat, the wall, ippatsu and the last-tile seat.
#[pyfunction]
pub fn ai_round_progress(py: Python<'_>, obs: PyRef<'_, Observation>) -> PyResult<Py<PyAny>> {
    let p = round_progress(&obs);
    let d = PyDict::new(py);
    d.set_item("wall_remaining", p.wall_remaining)?;
    d.set_item("remaining_draws", p.remaining_draws.map(i32::from).to_vec())?;
    d.set_item("ippatsu", p.ippatsu.to_vec())?;
    d.set_item("haitei_seat", p.haitei_seat)?;
    Ok(d.unbind().into())
}
