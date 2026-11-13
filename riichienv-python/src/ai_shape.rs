//! Python entry point of the hand shape calculator.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use riichienv_core::ai::candidates::{
    CandidateBase, call_options_in, discard_options_in, kan_options_in,
};
use riichienv_core::ai::hand_state::{HandState, remaining_counts, tile_counts};
use riichienv_core::ai::river::own_furiten;
use riichienv_core::ai::shape::{ShapeCache, ShapeReport, shape_report};
use riichienv_core::ai::tokens::AiContext;
use riichienv_core::observation::Observation;
use riichienv_core::types::{Meld, TILE_MAX};

const COMBO_COLUMNS: &str = "mentsu ryanmen kanchan penchan toitsu isolated surplus jantou shanten \
    weak_kind weak_color weak_pos weak_remaining pick_m pick_p pick_s pick_z";
const IMPOSSIBLE: i16 = 99;

/// One candidate: the hand after it, its melds and hand state, and the kind it discards.
struct Candidate<'a> {
    hand: &'a [u8],
    melds: &'a [Meld],
    state: &'a HandState,
    discarded: Option<u8>,
}

/// `tile` is the tile (0-135) the candidate discards, if any.
fn cand<'a>(
    hand: &'a [u8],
    melds: &'a [Meld],
    state: &'a HandState,
    tile: Option<u8>,
) -> Candidate<'a> {
    Candidate {
        hand,
        melds,
        state,
        discarded: tile.map(|t| t / 4),
    }
}

fn i16_bytes(values: impl IntoIterator<Item = i16>) -> Vec<u8> {
    values.into_iter().flat_map(i16::to_le_bytes).collect()
}

fn candidate_dict<'py>(
    py: Python<'py>,
    base: &CandidateBase,
    c: &Candidate,
    furiten: &[bool; TILE_MAX],
    cache: &mut ShapeCache,
    max_shanten: Option<i8>,
) -> PyResult<Bound<'py, PyDict>> {
    let hand_counts = tile_counts(c.hand.iter().copied());
    let meld_counts = tile_counts(c.melds.iter().flat_map(|m| m.tiles.iter().copied()));
    let remaining = remaining_counts(&hand_counts, &meld_counts, &base.seen);
    // The kind a candidate discards is one of its own discards, so a wait on it is furiten.
    let mut furiten = *furiten;
    if let Some(kind) = c.discarded {
        furiten[kind as usize] = true;
    }
    let r: ShapeReport = shape_report(c.hand, c.melds, &remaining, &furiten, cache, max_shanten);

    let d = PyDict::new(py);
    let shapes = PyDict::new(py);
    let put = |name: &str, data: Vec<u8>, shape: &[usize]| -> PyResult<()> {
        d.set_item(name, PyBytes::new(py, &data))?;
        shapes.set_item(name, PyTuple::new(py, shape)?)
    };
    let forms = [&c.state.general, &c.state.chiitoitsu, &c.state.kokushi];
    put(
        "shanten",
        i16_bytes(
            forms
                .iter()
                .map(|f| f.shanten.map_or(IMPOSSIBLE, i16::from)),
        ),
        &[3],
    )?;
    put(
        "ukeire",
        forms.iter().flat_map(|f| f.ukeire).collect(),
        &[3, TILE_MAX],
    )?;
    put(
        "wait_kinds",
        r.wait_kinds.iter().map(|&w| u8::from(w)).collect(),
        &[TILE_MAX],
    )?;
    put(
        "waits",
        (0..TILE_MAX)
            .map(|t| if r.wait_kinds[t] { remaining[t] } else { 0 })
            .collect(),
        &[TILE_MAX],
    )?;
    d.set_item("min_shanten", r.shanten)?;
    d.set_item("tenpai", r.shanten == 0)?;
    d.set_item("furiten", r.furiten)?;
    d.set_item("good_shape", r.good_shape)?;
    d.set_item(
        "unseen_total",
        remaining.iter().map(|&x| x as u32).sum::<u32>(),
    )?;

    // Color splits, in the order of color (manzu, pinzu, souzu, honors) then the split number.
    let splits: Vec<_> = r.splits.iter().flatten().collect();
    let n = splits.len();
    put(
        "split_color",
        splits.iter().map(|s| s.color).collect(),
        &[n],
    )?;
    put(
        "split_counts",
        splits.iter().flat_map(|s| s.counts).collect(),
        &[n, 7],
    )?;
    put(
        "split_pos",
        splits
            .iter()
            .flat_map(|s| s.positions())
            .flatten()
            .collect(),
        &[n, 7, 9],
    )?;
    put(
        "split_uke",
        splits
            .iter()
            .flat_map(|s| {
                let (start, len) = (s.color as usize * 9, if s.color < 3 { 9 } else { 7 });
                s.uke(&remaining[start..start + len])
            })
            .flatten()
            .collect(),
        &[n, 6, 9],
    )?;
    // The first split of each color in `split_*` is at this row (for the picks of the combos).
    let offsets: Vec<usize> = r
        .splits
        .iter()
        .scan(0, |acc, v| {
            let at = *acc;
            *acc += v.len();
            Some(at)
        })
        .collect();
    d.set_item("split_offsets", offsets)?;
    put(
        "meld_pos",
        r.melds.iter().flatten().flatten().copied().collect(),
        &[4, 2, 9],
    )?;

    let nc = r.combos.len();
    put(
        "combos",
        i16_bytes(r.combos.iter().flat_map(|c| {
            let (wk, wc, wp, wr) = c.weakest.map_or((-1, -1, -1, -1), |w| {
                (
                    w.block.kind as i16,
                    i16::from(w.color),
                    w.block.position() as i16,
                    i16::from(w.remaining),
                )
            });
            c.counts
                .iter()
                .map(|&x| i16::from(x))
                .chain([
                    i16::from(c.surplus),
                    i16::from(c.jantou),
                    i16::from(c.shanten),
                ])
                .chain([wk, wc, wp, wr])
                .chain(c.picks.iter().map(|&p| p as i16))
                .collect::<Vec<_>>()
        })),
        &[nc, 17],
    )?;

    // The draws: one row per tile kind (zeros for a tile that cannot be drawn).
    let mut draw = vec![[0i16, 0, 0, 0, 0, 0, -1]; TILE_MAX];
    let mut summary = [[0f32; 3]; 4];
    d.set_item("draw_analyzed", r.draws.is_some())?;
    if let Some(report) = &r.draws {
        for e in &report.entries {
            draw[e.tile as usize] = [
                i16::from(e.remaining),
                i16::from(e.shanten),
                i16::from(e.ukeire_total),
                i16::from(e.tenpai),
                i16::from(e.good),
                i16::from(e.class),
                e.discard.map_or(-1, i16::from),
            ];
        }
        for (row, &(kinds, tiles)) in summary.iter_mut().zip(&report.summary) {
            let rate = f32::from(tiles) / f32::from(report.unseen_total.max(1));
            *row = [f32::from(kinds), f32::from(tiles), rate];
        }
    }
    put(
        "draw",
        i16_bytes(draw.into_iter().flatten()),
        &[TILE_MAX, 7],
    )?;
    put(
        "draw_summary",
        summary
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        &[4, 3],
    )?;
    d.set_item("shapes", shapes)?;
    Ok(d)
}

/// The tables of `RiichiEnv.ai_shape`. See `_riichienv.pyi`.
pub fn shape_dict(
    py: Python<'_>,
    obs: &Observation,
    ctx: &AiContext,
    max_shanten: Option<i8>,
) -> PyResult<Py<PyAny>> {
    let base = CandidateBase::new(obs, ctx);
    let furiten = own_furiten(obs, ctx.rule);
    let mut cache = ShapeCache::default();
    let mut run = |cands: Vec<Candidate>| -> PyResult<Vec<Bound<'_, PyDict>>> {
        cands
            .iter()
            .map(|c| candidate_dict(py, &base, c, &furiten, &mut cache, max_shanten))
            .collect()
    };
    let out = PyDict::new(py);
    let discards = discard_options_in(&base);
    let discards = discards
        .iter()
        .map(|o| cand(&o.hand, &o.melds, &o.state, o.action.tile));
    out.set_item("discard", run(discards.collect())?)?;
    let calls = call_options_in(&base);
    let calls = calls
        .iter()
        .map(|o| cand(&o.hand, &o.melds, &o.state, o.discard));
    out.set_item("call", run(calls.collect())?)?;
    let kans = kan_options_in(&base);
    let kans = kans.iter().map(|o| cand(&o.hand, &o.melds, &o.state, None));
    out.set_item("kan", run(kans.collect())?)?;
    out.set_item("combo_columns", COMBO_COLUMNS)?;
    Ok(out.unbind().into())
}
