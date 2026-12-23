use pyo3::IntoPyObject;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashMap;

use riichienv_core::action::{Action, Action3P, ActionEncoder, Phase};

/// Wrapper that accepts both `Action` and `Action3P` from Python.
pub struct AnyAction(Action);

impl<'a, 'py> FromPyObject<'a, 'py> for AnyAction {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<Action>() {
            Ok(AnyAction(a))
        } else if let Ok(a3p) = obj.extract::<Action3P>() {
            Ok(AnyAction(Action::from(a3p)))
        } else {
            Err(pyo3::exceptions::PyTypeError::new_err(
                "expected Action or Action3P",
            ))
        }
    }
}
use riichienv_core::game_variant::GameStateVariant;
use riichienv_core::replay::MjaiEvent;
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::state_3p::legal_actions::GameState3PLegalActions;
use riichienv_core::types::{Meld, WinResult};

/// Little-endian float32 bytes (`f32::to_le_bytes`, whatever the host byte order),
/// read in Python with `numpy.frombuffer(b, dtype="<f4")`.
fn f32_bytes<'py>(py: Python<'py>, values: impl IntoIterator<Item = f32>) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    PyBytes::new(py, &bytes)
}

/// 仕事を1件ずつ、手の空いたスレッドに配って片付ける（件数で等分して配ると、重い仕事が片寄った組を、ほかの
/// スレッドが待つことになる）。結果は、仕事の並びの順に返す。`threads` が 0 なら、使えるコアの全部を使う。
/// スレッドは、Python のオブジェクトには触らない。
fn run_parallel<T: Send, R: Send>(
    items: Vec<T>,
    threads: usize,
    f: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    let n = items.len();
    let cores = std::thread::available_parallelism().map_or(1, |x| x.get());
    let threads = if threads == 0 { cores } else { threads }.min(n);
    if threads <= 1 {
        return items.into_iter().map(f).collect();
    }
    let work = std::sync::Mutex::new(items.into_iter().enumerate());
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let next = work.lock().unwrap().next();
                        let Some((i, item)) = next else { break };
                        done.push((i, f(item)));
                    }
                    done
                })
            })
            .collect();
        for h in handles {
            for (i, r) in h.join().unwrap() {
                out[i] = Some(r);
            }
        }
    });
    out.into_iter().map(|r| r.unwrap()).collect()
}

/// `zan_inputs` の1件分を、Python に渡す形（little-endian の float32 の bytes）に詰めたもの。
struct ZanPacked {
    round: Vec<u8>,
    players: Vec<u8>,
    discards: Vec<u8>,
    n_discards: usize,
    melds: Vec<u8>,
    n_melds: usize,
    kinds: Vec<u8>,
    hand: Vec<u8>,
    cands: Vec<u8>,
    candidates: Vec<riichienv_core::zan_ai::tokens::Candidate>,
    cand_kind: Vec<u8>,
    cand_base: Vec<u8>,
    cand_tie: Vec<u8>,
    progress: f32,
    scene: usize,
    wall_remaining: u8,
    all_last: bool,
    attacked: bool,
    safest_discard: Option<usize>,
}

/// 入力を、Python に渡す形に詰める（Python のオブジェクトには触らないので、スレッドの中で呼べる）。
fn zan_pack(inp: riichienv_core::zan_ai::tokens::ZanInputs) -> ZanPacked {
    let bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    ZanPacked {
        round: bytes(&inp.round),
        players: bytes(&inp.players),
        discards: bytes(&inp.discards),
        n_discards: inp.n_discards,
        melds: bytes(&inp.melds),
        n_melds: inp.n_melds,
        kinds: bytes(&inp.kinds),
        hand: bytes(&inp.hand),
        cands: bytes(&inp.cands),
        cand_kind: inp.candidates.iter().map(|c| c.kind as u8).collect(),
        cand_base: inp.base.iter().flat_map(|x| x.to_le_bytes()).collect(),
        cand_tie: inp.tie.iter().flat_map(|x| x.to_le_bytes()).collect(),
        candidates: inp.candidates,
        progress: inp.progress,
        scene: inp.scene,
        wall_remaining: inp.wall_remaining,
        all_last: inp.all_last,
        attacked: inp.attacked,
        safest_discard: inp.safest_discard,
    }
}

/// 詰めた入力の1件分を、Python の dict にする。
fn zan_inputs_dict(py: Python<'_>, inp: &ZanPacked) -> PyResult<Py<PyAny>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item("round", PyBytes::new(py, &inp.round))?;
    d.set_item("players", PyBytes::new(py, &inp.players))?;
    d.set_item("discards", PyBytes::new(py, &inp.discards))?;
    d.set_item("n_discards", inp.n_discards)?;
    d.set_item("melds", PyBytes::new(py, &inp.melds))?;
    d.set_item("n_melds", inp.n_melds)?;
    d.set_item("kinds", PyBytes::new(py, &inp.kinds))?;
    d.set_item("hand", PyBytes::new(py, &inp.hand))?;
    d.set_item("cands", PyBytes::new(py, &inp.cands))?;
    d.set_item("n_cands", inp.candidates.len())?;
    let cands = pyo3::types::PyList::empty(py);
    for c in &inp.candidates {
        cands.append((c.kind as u8, c.first.clone(), c.second))?;
    }
    d.set_item("candidates", cands)?;
    // 候補ごとの、種類（uint8）、数のもとになる候補の番号（little-endian の int16。なければ -1）、同点のときの順位
    //（little-endian の uint16。0 が最も上）。
    d.set_item("cand_kind", PyBytes::new(py, &inp.cand_kind))?;
    d.set_item("cand_base", PyBytes::new(py, &inp.cand_base))?;
    d.set_item("cand_tie", PyBytes::new(py, &inp.cand_tie))?;
    d.set_item("progress", inp.progress)?;
    d.set_item("scene", inp.scene)?;
    d.set_item("wall_remaining", inp.wall_remaining)?;
    d.set_item("all_last", inp.all_last)?;
    d.set_item("attacked", inp.attacked)?;
    d.set_item("safest_discard", inp.safest_discard)?;
    d.set_item("dims", riichienv_core::zan_ai::tokens::dims().to_vec())?;
    Ok(d.unbind().into())
}

fn zan_only() -> PyErr {
    pyo3::exceptions::PyValueError::new_err("ZAN three-player games only")
}

/// ZAN games only: `RiichiEnv.zan_inputs` for many observations at once, computed on `threads` threads
/// (0: every core this process may use). `envs[i]` is the game that gave `obs[i]`. Returns the same dicts,
/// in the same order.
#[pyfunction]
#[pyo3(signature = (envs, obs, threads=0))]
pub fn zan_inputs_batch<'py>(
    py: Python<'py>,
    envs: Vec<PyRef<'py, RiichiEnv>>,
    obs: Vec<PyRef<'py, riichienv_core::observation_3p::Observation3P>>,
    threads: usize,
) -> PyResult<Py<PyAny>> {
    use riichienv_core::observation_3p::Observation3P;
    use riichienv_core::state_3p::GameState3P;
    use riichienv_core::zan_ai::tokens;
    if envs.len() != obs.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "zan_inputs_batch needs one game for each observation",
        ));
    }
    let mut work: Vec<(&GameState3P, &Observation3P)> = Vec::with_capacity(envs.len());
    for (e, o) in envs.iter().zip(&obs) {
        match &e.variant {
            GameStateVariant::ThreePlayer(s) if s.is_zan() => work.push((s, &**o)),
            _ => return Err(zan_only()),
        }
    }
    let packed = run_parallel(work, threads, |(s, o)| {
        zan_pack(tokens::build(s, o, &s.zan_legal_actions(o.player_id)))
    });
    let list = pyo3::types::PyList::empty(py);
    for inp in &packed {
        list.append(zan_inputs_dict(py, inp)?)?;
    }
    Ok(list.unbind().into())
}

/// ZAN games only: `RiichiEnv.step` for many games at once, advanced on `threads` threads (0: every core
/// this process may use). `actions[i]` are the actions for `envs[i]`. Returns the observations each `step`
/// would return, in the same order. An illegal action raises, as `step` does; the other games of the call
/// have then been advanced.
#[pyfunction]
#[pyo3(signature = (envs, actions, threads=0))]
pub fn zan_step_batch<'py>(
    py: Python<'py>,
    mut envs: Vec<PyRefMut<'py, RiichiEnv>>,
    actions: Vec<HashMap<u8, AnyAction>>,
    threads: usize,
) -> PyResult<Py<PyAny>> {
    use riichienv_core::observation_3p::Observation3P;
    use riichienv_core::state_3p::GameState3P;
    if envs.len() != actions.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "zan_step_batch needs the actions of each game",
        ));
    }
    let mut work: Vec<(&mut GameState3P, HashMap<u8, Action>)> = Vec::with_capacity(envs.len());
    for (e, a) in envs.iter_mut().zip(actions) {
        match &mut e.variant {
            GameStateVariant::ThreePlayer(s) if s.is_zan() => {
                work.push((s, a.into_iter().map(|(k, v)| (k, v.0)).collect()));
            }
            _ => return Err(zan_only()),
        }
    }
    let stepped = run_parallel(work, threads, |(s, a)| {
        s.step(&a);
        if let Some(e) = &s.last_error {
            return Err(e.clone());
        }
        let active = s.active_players.clone();
        let obs: Vec<(u8, Observation3P)> = active
            .into_iter()
            .map(|p| (p, s.get_observation(p)))
            .collect();
        Ok(obs)
    });
    let list = pyo3::types::PyList::empty(py);
    for r in stepped {
        let obs: HashMap<u8, Observation3P> = r
            .map_err(pyo3::exceptions::PyValueError::new_err)?
            .into_iter()
            .collect();
        list.append(obs.into_pyobject(py)?)?;
    }
    Ok(list.unbind().into())
}

/// Dispatch macro for immutable access to the inner variant.
/// Both GameState and GameState3P share identical field names.
macro_rules! with_variant {
    ($self:expr, |$s:ident| $body:expr) => {
        match &$self.variant {
            GameStateVariant::FourPlayer($s) => $body,
            GameStateVariant::ThreePlayer($s) => $body,
        }
    };
}

/// Dispatch macro for mutable access to the inner variant.
macro_rules! with_variant_mut {
    ($self:expr, |$s:ident| $body:expr) => {
        match &mut $self.variant {
            GameStateVariant::FourPlayer($s) => $body,
            GameStateVariant::ThreePlayer($s) => $body,
        }
    };
}

/// Shared logic for apply_event / observe_event: optionally reset logs on
/// start_game, apply the parsed event, and push it into mjai_log.
macro_rules! apply_and_log {
    ($state:expr, $ev:expr, $json_val:expr, $is_start_game:expr) => {
        if $is_start_game {
            // Reset logs and related counters/caches so the viewer and
            // observation helpers (e.g. new_events) stay in sync.
            $state.reset();
            // reset() pushes a generic start_game; clear it so we log
            // the caller's original event (which may carry extra fields).
            $state.mjai_log.clear();
            for pl in $state.mjai_log_per_player.iter_mut() {
                pl.clear();
            }
        }
        $state.apply_mjai_event($ev);
        $state._push_mjai_event($json_val);
    };
}

#[pyclass(module = "riichienv._riichienv", from_py_object)]
#[derive(Debug, Clone)]
pub struct RiichiEnv {
    pub variant: GameStateVariant,
}

#[pymethods]
impl RiichiEnv {
    #[new]
    /// `game_mode` gives the number of players and the game length
    /// ("4p-single", "4p-east", "4p-half", "3p-...", or RiichiEnv's
    /// "4p-red-..." names with the same meaning). Red fives are set by `rule`,
    /// which is a `GameRule` or a preset name such as "renmei".
    #[pyo3(signature = (game_mode=None, skip_mjai_logging=false, seed=None, round_wind=None, rule=None))]
    pub fn new(
        game_mode: Option<Bound<'_, PyAny>>,
        skip_mjai_logging: bool,
        seed: Option<u64>,
        round_wind: Option<u8>,
        rule: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let gt = if let Some(val) = game_mode {
            if let Ok(s) = val.extract::<String>() {
                match s.as_str() {
                    "4p-single" | "4p-red-single" => 0,
                    "4p-east" | "4p-red-east" => 1,
                    "4p-half" | "4p-red-half" => 2,
                    "3p-single" | "3p-red-single" => 3,
                    "3p-east" | "3p-red-east" => 4,
                    "3p-half" | "3p-red-half" => 5,
                    // As in RiichiEnv, other names (e.g. "default") mean a single round.
                    _ => 0,
                }
            } else {
                val.extract::<u8>().unwrap_or_default()
            }
        } else {
            0
        };

        // 三人打ちの設定（SanmaRule、またはそのプリセットの名前 "zan"）。
        if let Some(val) = &rule {
            let sanma = if let Ok(r) = val.extract::<riichienv_core::rule_3p::SanmaRule>() {
                Some(r)
            } else if let Ok(name) = val.extract::<String>() {
                riichienv_core::rule_3p::SanmaRule::preset(&name)
            } else {
                None
            };
            if let Some(sanma) = sanma {
                let variant = GameStateVariant::new_sanma(
                    gt,
                    skip_mjai_logging,
                    seed,
                    round_wind.unwrap_or(0),
                    sanma,
                )
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("invalid SanmaRule: {e}"))
                })?;
                return Ok(RiichiEnv { variant });
            }
        }

        let rule = match rule {
            None => GameRule::default(),
            Some(val) => {
                let rule = if let Ok(name) = val.extract::<String>() {
                    GameRule::py_preset(&name)?
                } else {
                    val.extract::<GameRule>()?
                };
                rule.validate().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("invalid GameRule: {e}"))
                })?;
                rule
            }
        };

        Ok(RiichiEnv {
            variant: GameStateVariant::new(
                gt,
                skip_mjai_logging,
                seed,
                round_wind.unwrap_or(0),
                rule,
            ),
        })
    }

    #[getter]
    pub fn get_rule(&self) -> GameRule {
        with_variant!(self, |s| s.rule)
    }

    // --- Backward-compatible state getter (4P only) ---

    #[getter]
    pub fn get_state(&self) -> PyResult<GameState> {
        match &self.variant {
            GameStateVariant::FourPlayer(s) => Ok(*s.clone()),
            GameStateVariant::ThreePlayer(_) => Err(pyo3::exceptions::PyAttributeError::new_err(
                "state property is not available for 3P games. Use individual getters instead.",
            )),
        }
    }

    // --- Delegation Getters/Setters ---

    #[getter]
    pub fn get_wall(&self) -> Vec<u32> {
        with_variant!(self, |s| s.wall.tiles.iter().map(|&x| x as u32).collect())
    }
    #[setter]
    pub fn set_wall(&mut self, v: Vec<u32>) {
        with_variant_mut!(self, |s| s.wall.tiles =
            v.iter().map(|&x| x as u8).collect());
    }

    #[getter]
    pub fn get_hands(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.hand.iter().map(|&x| x as u32).collect())
            .collect())
    }
    #[setter]
    pub fn set_hands(&mut self, v: Vec<Vec<u32>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, h) in v.into_iter().enumerate() {
                    s.players[i].hand = h.iter().map(|&x| x as u8).collect();
                }
            });
        }
    }

    #[getter]
    pub fn get_melds(&self) -> Vec<Vec<Meld>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.melds.clone())
            .collect())
    }
    #[setter]
    pub fn set_melds(&mut self, v: Vec<Vec<Meld>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, m) in v.into_iter().enumerate() {
                    s.players[i].melds = m;
                }
            });
        }
    }

    #[getter]
    pub fn get_discards(&self) -> Vec<Vec<u32>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.discards.iter().map(|&x| x as u32).collect())
            .collect())
    }
    #[setter]
    pub fn set_discards(&mut self, v: Vec<Vec<u32>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, d) in v.into_iter().enumerate() {
                    s.players[i].discards = d.iter().map(|&x| x as u8).collect();
                }
            });
        }
    }

    #[getter]
    pub fn get_discard_from_hand(&self) -> Vec<Vec<bool>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.discard_from_hand.clone())
            .collect())
    }
    #[setter]
    pub fn set_discard_from_hand(&mut self, v: Vec<Vec<bool>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, d) in v.into_iter().enumerate() {
                    s.players[i].discard_from_hand = d;
                }
            });
        }
    }

    #[getter]
    pub fn get_discard_is_riichi(&self) -> Vec<Vec<bool>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.discard_is_riichi.clone())
            .collect())
    }
    #[setter]
    pub fn set_discard_is_riichi(&mut self, v: Vec<Vec<bool>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, d) in v.into_iter().enumerate() {
                    s.players[i].discard_is_riichi = d;
                }
            });
        }
    }

    #[getter]
    pub fn get_dora_indicators(&self) -> Vec<u32> {
        with_variant!(self, |s| s
            .wall
            .dora_indicators
            .iter()
            .map(|&x| x as u32)
            .collect())
    }
    #[setter]
    pub fn set_dora_indicators(&mut self, v: Vec<u32>) {
        with_variant_mut!(self, |s| s.wall.dora_indicators =
            v.iter().map(|&x| x as u8).collect());
    }

    #[getter]
    pub fn get_rinshan_draw_count(&self) -> u8 {
        with_variant!(self, |s| s.wall.rinshan_draw_count)
    }
    #[setter]
    pub fn set_rinshan_draw_count(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.wall.rinshan_draw_count = v);
    }

    #[getter]
    pub fn get_pending_kan_dora_count(&self) -> u8 {
        with_variant!(self, |s| s.wall.pending_kan_dora_count)
    }
    #[setter]
    pub fn set_pending_kan_dora_count(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.wall.pending_kan_dora_count = v);
    }

    #[getter]
    pub fn get_is_rinshan_flag(&self) -> bool {
        with_variant!(self, |s| s.is_rinshan_flag)
    }
    #[setter]
    pub fn set_is_rinshan_flag(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_rinshan_flag = v);
    }

    #[getter]
    pub fn get_riichi_declaration_index(&self) -> Vec<Option<usize>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.riichi_declaration_index)
            .collect())
    }
    #[setter]
    pub fn set_riichi_declaration_index(&mut self, v: Vec<Option<usize>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, d) in v.into_iter().enumerate() {
                    s.players[i].riichi_declaration_index = d;
                }
            });
        }
    }

    #[getter]
    pub fn get_current_player(&self) -> u8 {
        with_variant!(self, |s| s.current_player)
    }
    #[setter]
    pub fn set_current_player(&mut self, v: u8) {
        with_variant_mut!(self, |s| s.current_player = v);
    }

    #[getter]
    pub fn get_game_mode(&self) -> u8 {
        with_variant!(self, |s| s.game_mode)
    }

    #[getter]
    pub fn get_num_players(&self) -> u8 {
        self.variant.num_players()
    }

    #[getter]
    pub fn get_action_space_size(&self) -> usize {
        match &self.variant {
            GameStateVariant::ThreePlayer(s) if s.is_zan() => {
                riichienv_core::action::ACTION_SPACE_3P_RULES
            }
            _ => ActionEncoder::from_num_players(self.variant.num_players()).action_space_size(),
        }
    }

    #[getter]
    pub fn get_kita_tiles(&self) -> Vec<Vec<u8>> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.kita_tiles.clone())
            .collect())
    }

    #[getter]
    pub fn get_turn_count(&self) -> u32 {
        with_variant!(self, |s| s.turn_count)
    }
    #[setter]
    pub fn set_turn_count(&mut self, v: u32) {
        with_variant_mut!(self, |s| s.turn_count = v);
    }

    #[getter]
    pub fn get_kyoku_idx(&self) -> u8 {
        with_variant!(self, |s| s.kyoku_idx)
    }

    #[pyo3(name = "done")]
    pub fn done_method(&self) -> bool {
        with_variant!(self, |s| s.is_done)
    }

    /// Return a deep copy of this environment (full game state clone).
    #[pyo3(name = "clone")]
    pub fn py_clone(&self) -> Self {
        Self {
            variant: self.variant.clone(),
        }
    }

    pub fn __copy__(&self) -> Self {
        self.py_clone()
    }

    pub fn __deepcopy__(&self, _memo: &pyo3::Bound<'_, pyo3::types::PyAny>) -> Self {
        self.py_clone()
    }

    #[getter]
    pub fn get_is_done(&self) -> bool {
        with_variant!(self, |s| s.is_done)
    }
    #[setter]
    pub fn set_is_done(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_done = v);
    }

    #[getter]
    pub fn get_needs_tsumo(&self) -> bool {
        with_variant!(self, |s| s.needs_tsumo)
    }
    #[setter]
    pub fn set_needs_tsumo(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.needs_tsumo = v);
    }

    #[getter]
    pub fn get_needs_initialize_next_round(&self) -> bool {
        with_variant!(self, |s| s.needs_initialize_next_round)
    }
    #[setter]
    pub fn set_needs_initialize_next_round(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.needs_initialize_next_round = v);
    }

    #[pyo3(name = "scores")]
    pub fn scores_method(&self) -> Vec<i32> {
        with_variant!(self, |s| s.players.iter().map(|p| p.score).collect())
    }
    #[pyo3(name = "set_scores")]
    pub fn set_scores_method(&mut self, v: Vec<i32>) -> PyResult<()> {
        self.refuse_zan("set_scores")?;
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, &sc) in v.iter().enumerate() {
                    s.players[i].score = sc;
                }
            });
        }
        Ok(())
    }
    #[getter]
    pub fn get_scores(&self) -> Vec<i32> {
        with_variant!(self, |s| s.players.iter().map(|p| p.score).collect())
    }
    #[setter]
    pub fn set_scores(&mut self, v: Vec<i32>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, &sc) in v.iter().enumerate() {
                    s.players[i].score = sc;
                }
            });
        }
    }

    #[getter]
    pub fn get_riichi_sticks(&self) -> u32 {
        with_variant!(self, |s| s.riichi_sticks)
    }
    #[setter]
    pub fn set_riichi_sticks(&mut self, v: u32) -> PyResult<()> {
        self.refuse_zan("riichi_sticks の書き換え")?;
        with_variant_mut!(self, |s| s.riichi_sticks = v);
        Ok(())
    }

    #[getter]
    pub fn get_riichi_declared(&self) -> Vec<bool> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.riichi_declared)
            .collect())
    }
    #[setter]
    pub fn set_riichi_declared(&mut self, v: Vec<bool>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, &val) in v.iter().enumerate() {
                    s.players[i].riichi_declared = val;
                }
            });
        }
    }

    #[getter]
    pub fn get_riichi_stage(&self) -> Vec<bool> {
        with_variant!(self, |s| s.players.iter().map(|p| p.riichi_stage).collect())
    }
    #[setter]
    pub fn set_riichi_stage(&mut self, v: Vec<bool>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, &val) in v.iter().enumerate() {
                    s.players[i].riichi_stage = val;
                }
            });
        }
    }

    #[getter]
    pub fn get_phase(&self) -> Phase {
        with_variant!(self, |s| s.phase)
    }
    #[setter]
    pub fn set_phase(&mut self, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let phase = if let Ok(p) = v.extract::<Phase>() {
            p
        } else if let Ok(i) = v.extract::<i32>() {
            match i {
                0 => Phase::WaitAct,
                1 => Phase::WaitResponse,
                _ => Phase::WaitAct,
            }
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected Phase or int",
            ));
        };
        with_variant_mut!(self, |s| s.phase = phase);
        Ok(())
    }

    #[getter]
    pub fn get_active_players(&self) -> Vec<u32> {
        with_variant!(self, |s| s
            .active_players
            .iter()
            .map(|&x| x as u32)
            .collect())
    }
    #[setter]
    pub fn set_active_players(&mut self, v: Vec<u32>) {
        with_variant_mut!(self, |s| s.active_players =
            v.iter().map(|&x| x as u8).collect());
    }

    #[getter]
    pub fn get_oya(&self) -> u8 {
        with_variant!(self, |s| s.oya)
    }
    #[setter]
    pub fn set_oya(&mut self, v: u8) -> PyResult<()> {
        self.refuse_zan("oya の書き換え")?;
        with_variant_mut!(self, |s| s.oya = v);
        Ok(())
    }

    #[getter]
    pub fn get_honba(&self) -> u8 {
        with_variant!(self, |s| s.honba)
    }
    #[setter]
    pub fn set_honba(&mut self, v: u8) -> PyResult<()> {
        self.refuse_zan("honba の書き換え")?;
        with_variant_mut!(self, |s| s.honba = v);
        Ok(())
    }

    #[getter]
    pub fn is_first_turn(&self) -> bool {
        with_variant!(self, |s| s.is_first_turn)
    }
    #[setter]
    pub fn set_is_first_turn(&mut self, v: bool) {
        with_variant_mut!(self, |s| s.is_first_turn = v);
    }

    #[getter]
    pub fn get_drawn_tile(&self) -> Option<u8> {
        with_variant!(self, |s| s.drawn_tile)
    }
    #[setter]
    pub fn set_drawn_tile(&mut self, v: Option<u8>) {
        with_variant_mut!(self, |s| s.drawn_tile = v);
    }

    #[getter]
    pub fn current_claims(&self) -> HashMap<u8, Vec<Action>> {
        with_variant!(self, |s| s.current_claims.clone())
    }
    #[setter]
    pub fn set_current_claims(&mut self, v: HashMap<u8, Vec<Action>>) {
        with_variant_mut!(self, |s| s.current_claims = v);
    }

    #[getter]
    pub fn get_last_discard(&self) -> Option<(u32, u32)> {
        with_variant!(self, |s| s.last_discard.map(|(a, b)| (a as u32, b as u32)))
    }
    #[setter]
    pub fn set_last_discard(&mut self, v: Option<(u32, u32)>) {
        let ld = v.map(|(pid, tile)| (pid as u8, tile as u8));
        with_variant_mut!(self, |s| s.last_discard = ld);
    }

    #[getter]
    pub fn get_pao(&self) -> Vec<HashMap<u8, u8>> {
        with_variant!(self, |s| s.players.iter().map(|p| p.pao.clone()).collect())
    }
    #[setter]
    pub fn set_pao(&mut self, v: Vec<HashMap<u8, u8>>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, p) in v.into_iter().enumerate() {
                    s.players[i].pao = p;
                }
            });
        }
    }

    #[getter]
    pub fn get_missed_agari_doujun(&self) -> Vec<bool> {
        with_variant!(self, |s| s
            .players
            .iter()
            .map(|p| p.missed_agari_doujun)
            .collect())
    }
    #[setter]
    pub fn set_missed_agari_doujun(&mut self, v: Vec<bool>) {
        let np = self.variant.num_players() as usize;
        if v.len() == np {
            with_variant_mut!(self, |s| {
                for (i, &val) in v.iter().enumerate() {
                    s.players[i].missed_agari_doujun = val;
                }
            });
        }
    }

    /// Every win of the game so far: (seat, yaku ids, point changes of this win by seat).
    /// Not cleared at the start of the next round.
    #[getter]
    pub fn get_win_log(&self) -> Vec<(u8, Vec<u32>, Vec<i32>)> {
        with_variant!(self, |s| s.win_log.clone())
    }

    /// Every exhaustive draw of the game so far: who was tenpai by the rule's own judgment.
    /// Not cleared at the start of the next round.
    #[getter]
    pub fn get_draw_log(&self) -> Vec<Vec<bool>> {
        with_variant!(self, |s| s.draw_log.clone())
    }

    #[getter]
    pub fn get_win_results(&self) -> HashMap<u8, WinResult> {
        with_variant!(self, |s| s.win_results.clone())
    }

    #[getter]
    pub fn get_score_deltas(&self) -> Vec<i32> {
        with_variant!(self, |s| s.players.iter().map(|p| p.score_delta).collect())
    }

    #[getter]
    pub fn get_round_wind(&self) -> u8 {
        with_variant!(self, |s| s.round_wind)
    }
    #[setter]
    pub fn set_round_wind(&mut self, v: u8) -> PyResult<()> {
        self.refuse_zan("round_wind の書き換え")?;
        with_variant_mut!(self, |s| s.round_wind = v);
        Ok(())
    }

    pub fn _reveal_kan_dora(&mut self) {
        with_variant_mut!(self, |s| s._reveal_kan_dora());
    }

    pub fn _get_ura_markers(&self) -> Vec<String> {
        with_variant!(self, |s| s._get_ura_markers())
    }

    #[getter(_custom_round_wind)]
    pub fn get_custom_round_wind(&self) -> u8 {
        with_variant!(self, |s| s.round_wind)
    }

    // --- Methods ---

    #[pyo3(signature = (oya=None, honba=None, riichi_sticks=None, scores=None, round_wind=None))]
    pub fn set_state(
        &mut self,
        oya: Option<u8>,
        honba: Option<u8>,
        riichi_sticks: Option<u32>,
        scores: Option<Vec<i32>>,
        round_wind: Option<u8>,
    ) -> PyResult<()> {
        self.refuse_zan("set_state")?;
        let np = self.variant.num_players() as usize;
        with_variant_mut!(self, |s| {
            if let Some(o) = oya {
                s.oya = o;
                s.kyoku_idx = o;
            }
            if let Some(h) = honba {
                s.honba = h;
            }
            if let Some(r) = riichi_sticks {
                s.riichi_sticks = r;
            }
            if let Some(ref sc) = scores
                && sc.len() == np
            {
                for (i, &val) in sc.iter().enumerate() {
                    s.players[i].score = val;
                }
            }
            if let Some(rw) = round_wind {
                s.round_wind = rw;
            }
        });
        Ok(())
    }

    /// 1-based places. Ties follow the rule (shared place or seat order).
    pub fn ranks(&self) -> Vec<usize> {
        match &self.variant {
            GameStateVariant::FourPlayer(s) => s.ranks(),
            GameStateVariant::ThreePlayer(s) if s.is_zan() => {
                // 起親に近い人が上（ルール表9章）
                let order = s.zan_ranks();
                let mut ranks = vec![0usize; 3];
                for (place, &seat) in order.iter().enumerate() {
                    ranks[seat as usize] = place + 1;
                }
                ranks
            }
            GameStateVariant::ThreePlayer(s) => {
                let scores: Vec<i32> = s.players.iter().map(|p| p.score).collect();
                riichienv_core::ranking::places(&scores, false)
            }
        }
    }

    /// ザンルールの半荘のチップの増減（席ごと）。ザンルールでない対局はエラー。
    pub fn chips(&self) -> PyResult<Vec<i32>> {
        match &self.variant {
            GameStateVariant::ThreePlayer(s) if s.is_zan() => Ok(s.zan.chips.to_vec()),
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "chips は、ザンルール（SanmaRule の結果がチップ）の対局だけ",
            )),
        }
    }

    /// ザンルールの半荘のチップの内訳：{"total", "bonus", "tobi", "settle"}（席の番号順）。
    pub fn zan_chips<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err("ZAN games only"));
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("total", s.zan.chips.to_vec())?;
        d.set_item("bonus", s.zan.chips_bonus.to_vec())?;
        d.set_item("tobi", s.zan.chips_tobi.to_vec())?;
        d.set_item("settle", s.zan.chips_settle.to_vec())?;
        Ok(d.unbind().into())
    }

    /// ザンルールの半荘で、結果（アガリ・流局・飛び）が決まった局の数。オーラスの「続ける・終える」を選ぶ手前で増える。
    pub fn zan_rounds_ended(&self) -> PyResult<u32> {
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(zan_only());
        };
        if !s.is_zan() {
            return Err(zan_only());
        }
        Ok(s.zan.rounds_ended)
    }

    /// ザンルールの卓で、いまの持ち点のまま半荘が終わったとしたときの各席の精算のチップ。表にない持ち点なら None。
    pub fn zan_settlement_now(&self) -> PyResult<Option<Vec<i32>>> {
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(zan_only());
        };
        if !s.is_zan() {
            return Err(zan_only());
        }
        let scores = [s.players[0].score, s.players[1].score, s.players[2].score];
        let start_oya = s.zan.start.map_or(0, |(o, _)| o);
        Ok(
            riichienv_core::zan_ai::standing::settlement_from_scores(&scores, start_oya, &s.sanma)
                .map(|v| v.to_vec()),
        )
    }

    /// ザンルール：ツモを席ごとの並びから引くかを設定する（docs/sanma_zan_ai_design.md 5.5。reset の前に呼ぶ）。
    pub fn set_zan_seat_draw_order(&mut self, enabled: bool) -> PyResult<()> {
        let GameStateVariant::ThreePlayer(s) = &mut self.variant else {
            return Err(zan_only());
        };
        if !s.is_zan() {
            return Err(zan_only());
        }
        s.zan.seat_draw_order = enabled;
        Ok(())
    }

    /// ザンルール：ツモを席ごとの並びから引く設定になっているか。
    pub fn zan_seat_draw_order(&self) -> PyResult<bool> {
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(zan_only());
        };
        if !s.is_zan() {
            return Err(zan_only());
        }
        Ok(s.zan.seat_draw_order)
    }

    /// ザンルールの半荘のアガリ（流しを含む）の記録。1つごとに dict：winner、loser（ツモ・流しは None）、yaku
    /// （役の番号の並び）、han、yakuman、tezumari、ippatsu、ura、pocchi、flowers、points、chips。
    pub fn zan_wins<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err("ZAN games only"));
        };
        let out = pyo3::types::PyList::empty(py);
        for w in &s.zan.wins {
            let d = pyo3::types::PyDict::new(py);
            d.set_item("round", w.round)?;
            d.set_item("winner", w.winner)?;
            d.set_item("loser", w.loser)?;
            d.set_item(
                "yaku",
                w.yaku.iter().map(|&(id, _)| id).collect::<Vec<u32>>(),
            )?;
            d.set_item("han", w.han)?;
            d.set_item("yakuman", w.yakuman)?;
            d.set_item("tezumari", w.tezumari)?;
            d.set_item("ippatsu", w.ippatsu)?;
            d.set_item("ura", w.ura)?;
            d.set_item("pocchi", w.pocchi)?;
            d.set_item("flowers", w.flowers)?;
            d.set_item("points", w.points.to_vec())?;
            d.set_item("chips", w.chips.to_vec())?;
            out.append(d)?;
        }
        Ok(out.unbind().into())
    }

    /// 三人打ちの設定（三人打ちの対局だけ）。
    #[getter]
    pub fn get_sanma_rule(&self) -> Option<riichienv_core::rule_3p::SanmaRule> {
        match &self.variant {
            GameStateVariant::ThreePlayer(s) => Some(s.sanma.clone()),
            _ => None,
        }
    }

    /// 最後のエラー（ザンルールの対局で、選べない行動・渡し忘れ・決まっていないルールのとき）。
    #[getter]
    pub fn get_last_error(&self) -> Option<String> {
        with_variant!(self, |s| s.last_error.clone())
    }

    /// Points: (score - return score) / 1,000 + rank points of the rule.
    /// 3-player games use RiichiEnv's "basic" values; a ZAN game (SanmaRule) returns its chips.
    pub fn points(&self) -> Vec<f64> {
        match &self.variant {
            GameStateVariant::FourPlayer(s) => s.points(),
            // ザンルールの成績は、チップの増減（ルール表10章）。
            GameStateVariant::ThreePlayer(s) if s.is_zan() => {
                s.zan.chips.iter().map(|&c| c as f64).collect()
            }
            GameStateVariant::ThreePlayer(s) => {
                let scores: Vec<i32> = s.players.iter().map(|p| p.score).collect();
                riichienv_core::ranking::points_3p(&scores)
            }
        }
    }

    #[getter]
    pub fn mjai_log(&self, py: Python) -> PyResult<Py<PyAny>> {
        let json = py.import("json")?;
        let loads = json.getattr("loads")?;
        let list = pyo3::types::PyList::empty(py);
        let log: &Vec<String> = with_variant!(self, |s| &s.mjai_log);
        for s in log {
            list.append(loads.call1((s,))?)?;
        }
        Ok(list.unbind().into())
    }

    /// The entries of `mjai_log` from index `start` on (empty if `start` is at or past the end).
    /// Decodes only those entries, unlike `mjai_log`, which decodes the whole log on every access.
    pub fn mjai_log_from(&self, py: Python, start: usize) -> PyResult<Py<PyAny>> {
        let json = py.import("json")?;
        let loads = json.getattr("loads")?;
        let list = pyo3::types::PyList::empty(py);
        let log: &Vec<String> = with_variant!(self, |s| &s.mjai_log);
        for s in log.iter().skip(start) {
            list.append(loads.call1((s,))?)?;
        }
        Ok(list.unbind().into())
    }

    #[pyo3(signature = (players=None))]
    pub fn get_observations<'py>(
        &mut self,
        py: Python<'py>,
        players: Option<Vec<u8>>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.variant.num_players();
        let targets = players.unwrap_or_else(|| (0..np).collect());
        match &mut self.variant {
            GameStateVariant::FourPlayer(s) => {
                let mut map = HashMap::new();
                for p in targets {
                    map.insert(p, s.get_observation(p));
                }
                map.into_pyobject(py).map(|o| o.unbind().into())
            }
            GameStateVariant::ThreePlayer(s) => {
                let mut map = HashMap::new();
                for p in targets {
                    map.insert(p, s.get_observation(p));
                }
                map.into_pyobject(py).map(|o| o.unbind().into())
            }
        }
    }

    pub fn get_observation<'py>(&mut self, py: Python<'py>, player_id: u8) -> PyResult<Py<PyAny>> {
        match &mut self.variant {
            GameStateVariant::FourPlayer(s) => s
                .get_observation(player_id)
                .into_pyobject(py)
                .map(|o| o.unbind().into()),
            GameStateVariant::ThreePlayer(s) => s
                .get_observation(player_id)
                .into_pyobject(py)
                .map(|o| o.unbind().into()),
        }
    }

    /// ザンルールの対局AIの入力（docs/sanma_zan_ai_design.md 3章）。`obs` はこの対局が `player_id` の席に出した、
    /// いまの観測。トークンは little-endian の float32 の bytes：`round`（1つ）、`players`（3つ）、`discards`
    /// （`n_discards` 個）、`melds`（`n_melds` 個）、`kinds`（35個）、`hand`（1つ）、`cands`（`n_cands` 個）。
    /// `candidates` は（種類、本体に渡す行動、そのあとに切る牌か None）の並び。`progress` は半荘の進み具合（0〜1）、
    /// `scene` は場面、`dims` は各トークンの幅。
    pub fn zan_inputs<'py>(
        &self,
        py: Python<'py>,
        obs: riichienv_core::observation_3p::Observation3P,
    ) -> PyResult<Py<PyAny>> {
        use riichienv_core::zan_ai::tokens;
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "zan_inputs supports ZAN three-player games only",
            ));
        };
        if !s.is_zan() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "zan_inputs supports ZAN three-player games only",
            ));
        }
        let legal = s.zan_legal_actions(obs.player_id);
        zan_inputs_dict(py, &zan_pack(tokens::build(s, &obs, &legal)))
    }

    /// ZAN games only: the time `zan_inputs` spends in each part for this observation
    /// (seconds by part name, plus `total`). With `check`, the fast good-shape tenpai rate is also
    /// compared with the reference calculation for every hand it is computed for
    /// (`good_rate_checked`, `good_rate_mismatch`; the times are then longer). For `colab/measure_zan.py`.
    #[pyo3(signature = (obs, check=false))]
    pub fn zan_inputs_profile<'py>(
        &self,
        py: Python<'py>,
        obs: PyRef<'py, riichienv_core::observation_3p::Observation3P>,
        check: bool,
    ) -> PyResult<Py<PyAny>> {
        use riichienv_core::zan_ai::{profile, tokens};
        let GameStateVariant::ThreePlayer(s) = &self.variant else {
            return Err(zan_only());
        };
        if !s.is_zan() {
            return Err(zan_only());
        }
        let start = std::time::Instant::now();
        let (_, times, (checked, mismatch)) = profile::run(check, || {
            let legal = s.zan_legal_actions(obs.player_id);
            tokens::build(s, &obs, &legal)
        });
        let d = pyo3::types::PyDict::new(py);
        d.set_item("total", start.elapsed().as_secs_f64())?;
        if check {
            d.set_item("good_rate_checked", checked)?;
            d.set_item("good_rate_mismatch", mismatch)?;
        }
        for (name, seconds) in profile::PARTS.iter().zip(times) {
            d.set_item(*name, seconds)?;
        }
        Ok(d.unbind().into())
    }

    /// Phase-1 AI tokens for an observation this game gave to a player.
    ///
    /// The rule and the game length are this game's own. Tokens are
    /// little-endian float32 bytes (`numpy.frombuffer(b, dtype="<f4")`),
    /// candidates are listed with their actions:
    /// `round` (49), `players` (4 x 17: self, shimocha, toimen, kamicha),
    /// `discard_actions` / `discard_tsumogiri` / `discard_tokens` (n x 239),
    /// `call_actions` / `call_discards` / `call_tokens` (n x 282, pass included),
    /// `kan_actions` / `kan_tokens` (n x 224), and `dims` with the widths.
    /// The push degree and the declaration kind are added by the caller.
    /// Four-player games only.
    pub fn ai_tokens<'py>(
        &self,
        py: Python<'py>,
        obs: PyRef<'py, riichienv_core::observation::Observation>,
    ) -> PyResult<Py<PyAny>> {
        use riichienv_core::ai::tokens;
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_tokens supports four-player games only",
            ));
        };
        let ctx = tokens::AiContext {
            rule: &s.rule,
            game_mode: s.game_mode,
        };
        let obs = &*obs;
        let dict = PyDict::new(py);
        dict.set_item("round", f32_bytes(py, tokens::round_token(obs, &ctx)))?;
        dict.set_item(
            "players",
            f32_bytes(py, tokens::player_tokens(obs, &ctx).into_iter().flatten()),
        )?;

        let discards = tokens::discard_candidates(obs, &ctx);
        dict.set_item(
            "discard_actions",
            discards
                .iter()
                .map(|c| c.action.clone())
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "discard_tsumogiri",
            discards.iter().map(|c| c.tsumogiri).collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "discard_tokens",
            f32_bytes(py, discards.into_iter().flat_map(|c| c.token)),
        )?;

        let calls = tokens::call_candidates(obs, &ctx);
        dict.set_item(
            "call_actions",
            calls.iter().map(|c| c.call.clone()).collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "call_discards",
            calls.iter().map(|c| c.discard).collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "call_tokens",
            f32_bytes(py, calls.into_iter().flat_map(|c| c.token)),
        )?;

        let kans = tokens::kan_candidates(obs, &ctx);
        dict.set_item(
            "kan_actions",
            kans.iter().map(|c| c.action.clone()).collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "kan_tokens",
            f32_bytes(py, kans.into_iter().flat_map(|c| c.token)),
        )?;

        let dims = PyDict::new(py);
        dims.set_item("round", tokens::ROUND_DIM)?;
        dims.set_item("player", tokens::PLAYER_DIM)?;
        dims.set_item("discard", tokens::DISCARD_DIM)?;
        dims.set_item("call", tokens::CALL_DIM)?;
        dims.set_item("kan", tokens::KAN_DIM)?;
        dict.set_item("dims", dims)?;
        Ok(dict.unbind().into())
    }

    /// River information of an observation this game gave to a player (see the stub).
    /// Four-player games only.
    pub fn ai_river<'py>(
        &self,
        py: Python<'py>,
        obs: PyRef<'py, riichienv_core::observation::Observation>,
    ) -> PyResult<Py<PyAny>> {
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_river supports four-player games only",
            ));
        };
        let ctx = riichienv_core::ai::tokens::AiContext {
            rule: &s.rule,
            game_mode: s.game_mode,
        };
        crate::ai_river::river_dict(py, &obs, &ctx)
    }

    /// Inputs of the redesigned models for an observation this game gave to a player (see the stub).
    /// Four-player games only.
    #[pyo3(signature = (obs, draw_max_shanten=None))]
    pub fn ai_inputs<'py>(
        &self,
        py: Python<'py>,
        obs: PyRef<'py, riichienv_core::observation::Observation>,
        draw_max_shanten: Option<i8>,
    ) -> PyResult<Py<PyAny>> {
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_inputs supports four-player games only",
            ));
        };
        let ctx = riichienv_core::ai::tokens::AiContext {
            rule: &s.rule,
            game_mode: s.game_mode,
        };
        crate::ai_inputs::inputs_dict(py, &obs, &ctx, draw_max_shanten)
    }

    /// Hand shape of every candidate of an observation this game gave to a player (see the stub).
    /// Four-player games only.
    #[pyo3(signature = (obs, draw_max_shanten=None))]
    pub fn ai_shape<'py>(
        &self,
        py: Python<'py>,
        obs: PyRef<'py, riichienv_core::observation::Observation>,
        draw_max_shanten: Option<i8>,
    ) -> PyResult<Py<PyAny>> {
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_shape supports four-player games only",
            ));
        };
        let ctx = riichienv_core::ai::tokens::AiContext {
            rule: &s.rule,
            game_mode: s.game_mode,
        };
        crate::ai_shape::shape_dict(py, &obs, &ctx, draw_max_shanten)
    }

    /// `ai_conditions` of this game's current round, with its own rule and game length.
    /// Four-player games only. Riichi sticks already paid are in the scores and the pot.
    pub fn ai_conditions_now(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_conditions_now supports four-player games only",
            ));
        };
        let sit = crate::ai_conditions::situation(
            std::array::from_fn(|i| s.players[i].score),
            s.oya,
            s.round_wind,
            s.honba,
            s.riichi_sticks,
            s.game_mode,
        );
        crate::ai_conditions::table_dict(
            py,
            &riichienv_core::ai::conditions::ConditionTable::new(sit, &s.rule),
        )
    }

    /// The truth of the current state, for building the targets of a reading model. It reads
    /// hidden information (every hand, the wall, the ura dora): never use it as an input for
    /// playing. Four-player games only. With `full` false, the ron and tsumo entries are not
    /// counted (faster; ron all 0, every tier -1).
    #[pyo3(signature = (full=true))]
    pub fn ai_truth(&self, py: Python<'_>, full: bool) -> PyResult<Py<PyAny>> {
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ai_truth supports four-player games only",
            ));
        };
        crate::ai_truth::truth_dict(py, s, full)
    }

    /// The action the "zentsuppa" machine (a fixed-rule opponent for AI training) takes for
    /// an observation this game gave to a player. One of the observation's legal actions.
    ///
    /// The rule and the game length are this game's own. It looks at the observation
    /// only, never at the hidden state. Four-player games only.
    pub fn zentsuppa_action(
        &self,
        obs: PyRef<'_, riichienv_core::observation::Observation>,
    ) -> PyResult<Action> {
        use riichienv_core::ai::{tokens, zentsuppa};
        let GameStateVariant::FourPlayer(s) = &self.variant else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "zentsuppa_action supports four-player games only",
            ));
        };
        let ctx = tokens::AiContext {
            rule: &s.rule,
            game_mode: s.game_mode,
        };
        Ok(zentsuppa::zentsuppa_action(&obs, &ctx))
    }

    fn get_obs_py<'py>(
        &mut self,
        py: Python<'py>,
        players: Option<Vec<u8>>,
    ) -> PyResult<Py<PyAny>> {
        self.get_observations(py, players)
    }

    /// Start a new game (hanchan, tonpuusen, or single-round).
    ///
    /// This resets the entire game to its initial state: scores return to their
    /// starting values, oya/round_wind/honba/kyotaku default to 0 when omitted,
    /// and logs from the previous game are cleared. A new game is then started,
    /// emitting a fresh `start_game` event into the log. All parameters are
    /// optional — when omitted they default to the initial game state
    /// (NOT the previous round's values).
    ///
    /// To re-initialize a single round within an ongoing game (e.g. for
    /// replay validation), pass explicit values for every parameter.
    ///
    /// ZAN games (SanmaRule): `oya` and `round_wind` start the half-game, and the
    /// length and the tie-break count from them. To restart a round in the middle of
    /// a half-game, also pass the half-game's starting dealer and wind
    /// (`start_oya`, `start_round_wind`) and the chips so far (`chips`). Winds are
    /// East and South only.
    #[pyo3(signature = (oya=None, wall=None, round_wind=None, scores=None, honba=None, kyotaku=None, seed=None, start_oya=None, start_round_wind=None, chips=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn reset<'py>(
        &mut self,
        py: Python<'py>,
        oya: Option<u8>,
        wall: Option<Vec<u8>>,
        round_wind: Option<u8>,
        scores: Option<Vec<i32>>,
        honba: Option<u8>,
        kyotaku: Option<u32>,
        seed: Option<u64>,
        start_oya: Option<u8>,
        start_round_wind: Option<u8>,
        chips: Option<Vec<i32>>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.variant.num_players() as usize;
        let zan = matches!(&self.variant, GameStateVariant::ThreePlayer(s) if s.is_zan());
        if !zan && (start_oya.is_some() || start_round_wind.is_some() || chips.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "start_oya, start_round_wind and chips are for ZAN games only",
            ));
        }
        let (oya_v, wind_v) = (oya.unwrap_or(0), round_wind.unwrap_or(0));
        let start = (
            start_oya.unwrap_or(oya_v),
            start_round_wind.unwrap_or(wind_v),
        );
        if let GameStateVariant::ThreePlayer(s) = &self.variant
            && s.is_zan()
        {
            s.zan_check_start(start.0, start.1, oya_v, wind_v)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            if let Some(c) = &chips
                && (c.len() != 3 || c.iter().sum::<i32>() != 0)
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "chips must be 3 values that sum to 0",
                ));
            }
        }

        // Validate scores length when explicitly provided.
        if let Some(ref sc) = scores
            && sc.len() != np
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "scores length {} does not match number of players {}",
                sc.len(),
                np,
            )));
        }

        // For a new game, default starting scores based on the variant
        // (25000 for 4-player, 35000 for 3-player).
        let default_scores = match &self.variant {
            GameStateVariant::FourPlayer(s) => vec![s.rule.starting_score; 4],
            GameStateVariant::ThreePlayer(s) if s.is_zan() => vec![s.sanma.starting_score; 3],
            GameStateVariant::ThreePlayer(_) => {
                vec![riichienv_core::state_3p::game_mode::starting_score(); 3]
            }
        };

        with_variant_mut!(self, |s| {
            if let Some(sd) = seed {
                s.seed = Some(sd);
            }
            s.reset();
        });
        if let GameStateVariant::ThreePlayer(s) = &mut self.variant
            && s.is_zan()
        {
            s.zan.start = Some(start);
            if let Some(c) = &chips {
                s.zan.chips = [c[0], c[1], c[2]];
            }
        }
        with_variant_mut!(self, |s| {
            s._initialize_round(
                oya.unwrap_or(0),
                round_wind.unwrap_or(0),
                honba.unwrap_or(0),
                kyotaku.unwrap_or(0),
                wall,
                Some(scores.unwrap_or(default_scores)),
            );
        });

        let active = with_variant!(self, |s| s.active_players.clone());
        self.get_obs_py(py, Some(active))
    }

    pub fn _get_legal_actions(&mut self, pid: u8) -> Vec<Action> {
        with_variant_mut!(self, |s| s._get_legal_actions_internal(pid))
    }

    #[pyo3(signature = (actions))]
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: HashMap<u8, AnyAction>,
    ) -> PyResult<Py<PyAny>> {
        let actions: HashMap<u8, Action> = actions.into_iter().map(|(k, v)| (k, v.0)).collect();
        with_variant_mut!(self, |s| s.step(&actions));
        // ザンルールの対局：選べない行動・渡し忘れ・決まっていないルールは、例外（状態は変わっていない。
        // 決まっていないルールのときは、対局が止まっている）。
        if let GameStateVariant::ThreePlayer(s) = &self.variant
            && s.is_zan()
            && let Some(e) = &s.last_error
        {
            return Err(pyo3::exceptions::PyValueError::new_err(e.clone()));
        }
        let has_error = with_variant!(self, |s| s.last_error.is_some());
        if has_error {
            let dict = pyo3::types::PyDict::new(py);
            return Ok(dict.unbind().into());
        }
        let active = with_variant!(self, |s| s.active_players.clone());
        self.get_obs_py(py, Some(active))
    }

    /// Apply an MJAI event to advance the game state.
    ///
    /// Use this for replay parsing and training data generation where
    /// observations are obtained separately via `get_observation()`.
    /// For online inference, prefer `observe_event()` which combines
    /// event application with observation retrieval.
    pub fn apply_event(&mut self, py: Python, event: Py<PyAny>) -> PyResult<()> {
        self.refuse_zan("apply_event")?;
        let (ev, json_val) = Self::parse_mjai_event(py, event)?;
        let is_start_game = matches!(ev, MjaiEvent::StartGame { .. });
        with_variant_mut!(self, |s| {
            apply_and_log!(s, ev, json_val, is_start_game);
        });
        Ok(())
    }

    /// Apply an MJAI event and return the observation for `player_id`
    /// if that player has legal actions available. Returns `None` otherwise.
    ///
    /// This is the recommended API for online inference: feed events
    /// one at a time and act whenever a non-None observation is returned.
    #[pyo3(signature = (event, player_id))]
    pub fn observe_event<'py>(
        &mut self,
        py: Python<'py>,
        event: Py<PyAny>,
        player_id: u8,
    ) -> PyResult<Option<Py<PyAny>>> {
        self.refuse_zan("observe_event")?;
        let (ev, json_val) = Self::parse_mjai_event(py, event)?;

        // Events that never require a player decision.
        // Skipping the observation check for these avoids returning
        // stale legal_actions from uncleared state (e.g. after reset).
        let skip_check = matches!(
            ev,
            MjaiEvent::StartGame { .. }
                | MjaiEvent::StartKyoku { .. }
                | MjaiEvent::ReachAccepted { .. }
                | MjaiEvent::Dora { .. }
                | MjaiEvent::Hora { .. }
                | MjaiEvent::Ryukyoku { .. }
                | MjaiEvent::EndKyoku
                | MjaiEvent::EndGame
                | MjaiEvent::Other
        );

        let is_start_game = matches!(ev, MjaiEvent::StartGame { .. });
        with_variant_mut!(self, |s| {
            apply_and_log!(s, ev, json_val, is_start_game);
        });

        if skip_check {
            return Ok(None);
        }

        // Check if this player has legal actions
        let has_actions = match &mut self.variant {
            GameStateVariant::FourPlayer(s) => {
                let obs = s.get_observation(player_id);
                if obs.legal_actions_method().is_empty() {
                    None
                } else {
                    Some(obs.into_pyobject(py).map(|o| o.unbind().into())?)
                }
            }
            GameStateVariant::ThreePlayer(s) => {
                let obs = s.get_observation(player_id);
                if obs.legal_actions_method().is_empty() {
                    None
                } else {
                    Some(obs.into_pyobject(py).map(|o| o.unbind().into())?)
                }
            }
        };
        Ok(has_actions)
    }
}

impl RiichiEnv {
    /// ザンルールの対局で、局と席の状態を確かめずに書き換える道（set_state、親・場風・積み棒・リーチ棒・持ち点の
    /// 書き換え、牌譜の出来事の当てはめ）を止める。半荘の始め方は reset で渡す（場風は東と南だけ）。
    fn refuse_zan(&self, what: &str) -> PyResult<()> {
        match &self.variant {
            GameStateVariant::ThreePlayer(s) if s.is_zan() => {
                Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{what} は、ザンルールの対局では使えない（reset で始め方を渡す）"
                )))
            }
            _ => Ok(()),
        }
    }

    /// Parse a Python event dict into (MjaiEvent, serde_json::Value).
    /// Parses the JSON string once into a Value, then converts to MjaiEvent
    /// via `from_value` to avoid double-parsing.
    fn parse_mjai_event(py: Python, event: Py<PyAny>) -> PyResult<(MjaiEvent, serde_json::Value)> {
        let json = py.import("json")?;
        let json_str: String = json.call_method1("dumps", (event,))?.extract()?;
        let json_val: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("JSON Parse Error: {}", e))
        })?;
        let ev: MjaiEvent = serde_json::from_value(json_val.clone()).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("JSON Parse Error: {}", e))
        })?;
        Ok((ev, json_val))
    }
}
