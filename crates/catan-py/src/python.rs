//! PyO3 bindings. Arguments are converted here, the work happens elsewhere with
//! the GIL released.

use std::path::PathBuf;
use std::sync::Arc;

use catan_bots::BotSpec;
use catan_bots::bot::Kind;
use catan_bots::search::MctsConfig;
use catan_core::action::ACTION_SPACE;
use catan_core::sim::MAX_ACTIONS;
use catan_core::topology::{N_EDGES, N_HEXES, N_INTERSECTIONS};
use catan_nn::{Arch, Observation, Output, Scratch};
use catan_obs::{F_E, F_G, F_H, F_V, OBS_SCHEMA};
use numpy::{
    Element, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PyTuple};
use rayon::prelude::*;

use crate::sim;
use crate::table::{
    BoardMode, EDGE_LEN, FLAT_DIM, HEX_LEN, Lineup, Seat, Settings, VERTEX_LEN, check_network,
    encoder_header,
};
use crate::venv::{Config, Judge, VecEnv, build_pool};

fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A search fails with the evaluator's exception, or with the engine's reason.
struct SearchError(PyErr);

impl From<String> for SearchError {
    fn from(reason: String) -> SearchError {
        SearchError(value_err(reason))
    }
}

/// A loaded `.ctnn` checkpoint, shared by every seat that plays it.
#[pyclass(frozen, name = "Network", module = "catan_py")]
struct PyNetwork {
    net: Arc<catan_nn::Network>,
}

#[pymethods]
impl PyNetwork {
    #[new]
    fn new(path: PathBuf) -> PyResult<PyNetwork> {
        let net = catan_nn::Network::load(path).map_err(value_err)?;
        Ok(PyNetwork { net: Arc::new(net) })
    }

    /// An untrained checkpoint with small random weights, for smoke tests and
    /// throughput measurements. `arch` is `"gnn"` or `"mlp"`.
    #[staticmethod]
    #[pyo3(signature = (arch = "gnn", *, width = 64, layers = 6, aux_dim = 16, seed = 0))]
    fn random(arch: &str, width: u32, layers: u32, aux_dim: u32, seed: u64) -> PyResult<PyNetwork> {
        let arch = match arch {
            "gnn" => Arch::Gnn,
            "mlp" => Arch::Mlp,
            other => return Err(value_err(format!("unknown architecture {other:?}"))),
        };
        let header = encoder_header(arch, width, layers, aux_dim);
        let net = catan_nn::Network::random(header, seed).map_err(value_err)?;
        Ok(PyNetwork { net: Arc::new(net) })
    }

    /// Write the checkpoint as a `.ctnn` file.
    fn save(&self, path: PathBuf) -> PyResult<()> {
        std::fs::write(path, self.net.to_bytes()).map_err(value_err)
    }

    /// `(obs_schema, f_hex, f_vertex, f_edge, f_global)` from the header.
    fn dims(&self) -> (u32, u32, u32, u32, u32) {
        let h = self.net.header();
        (h.obs_schema, h.f_hex, h.f_vertex, h.f_edge, h.f_global)
    }

    /// Run the Rust forward pass on flat observations `[B, FLAT_DIM]`, returning
    /// `(policy [B, 296], value [B, 4], aux [B, A])` logits. For checking an
    /// export against PyTorch.
    fn forward<'py>(
        &self,
        py: Python<'py>,
        flat: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let h = *self.net.header();
        let width = h.flat_input();
        if flat.shape()[1] != width {
            return Err(value_err(format!(
                "expected {width} columns, got {}",
                flat.shape()[1]
            )));
        }
        let rows = flat.shape()[0];
        // In logical row order whatever the array's memory layout.
        let data: Vec<f32> = flat.as_array().iter().copied().collect();
        let aux_dim = h.aux_dim as usize;
        let net = &self.net;
        let outputs: Vec<Output> = py.detach(|| {
            data.par_chunks(width)
                .map_init(Scratch::default, |scratch, row| {
                    let mut out = Output::default();
                    net.forward(Observation::from_flat(&h, row), scratch, &mut out);
                    out
                })
                .collect()
        });
        let matrix = |width: usize, row: fn(&Output) -> &[f32]| {
            let flat: Vec<f32> = outputs.iter().flat_map(row).copied().collect();
            PyArray1::from_vec(py, flat).reshape([rows, width])
        };
        PyTuple::new(
            py,
            [
                matrix(ACTION_SPACE, |o| &o.policy)?,
                matrix(4, |o| &o.value)?,
                matrix(aux_dim, |o| &o.aux)?,
            ],
        )
    }
}

fn network_seat(net: Arc<catan_nn::Network>, temperature: f32) -> PyResult<Seat> {
    check_network(&net).map_err(value_err)?;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(value_err("temperature must be finite and >= 0"));
    }
    Ok(Seat::Net { net, temperature })
}

/// Checkpoints already read for this lineup: a path named for several seats is
/// read and held once.
type Loaded = Vec<(PathBuf, Arc<catan_nn::Network>)>;

/// A `catan-bots` bot, whose games must not depend on the machine's speed.
fn parse_bot(text: &str, mcts: MctsConfig) -> PyResult<BotSpec> {
    let spec = BotSpec::parse(text, mcts).map_err(|e| {
        let name = text.split(':').next().unwrap_or(text);
        value_err(match Kind::parse(name) {
            Some(_) => e,
            None => format!("unknown player {text:?}: {e}; or agent, or a .ctnn path"),
        })
    })?;
    if spec.wall_clock() {
        return Err(value_err(format!(
            "{text:?}: time_ms is a wall-clock budget, so games would not repeat; \
             use iterations (mcts) or depth (alphabeta)"
        )));
    }
    Ok(spec)
}

/// The hand-written evaluator, which has a name instead of a checkpoint.
fn names_heuristic(spec: &Bound<'_, PyAny>) -> bool {
    spec.extract::<String>().is_ok_and(|s| s == "heuristic")
}

/// `(bot, path or Network)`: the bot searches with the checkpoint as its
/// evaluator.
fn search_seat(bot: &str, evaluator: &Bound<'_, PyAny>, loaded: &mut Loaded) -> PyResult<Seat> {
    if names_heuristic(evaluator) {
        return Err(value_err(format!(
            "{bot:?} already uses the heuristic evaluator: name it on its own"
        )));
    }
    // A tuple would be a seat with a temperature, which a search has no use for.
    let seat = match evaluator.cast::<PyTuple>() {
        Ok(_) => None,
        Err(_) => Some(parse_seat(evaluator, loaded)?),
    };
    let Some(Seat::Net { net, .. }) = seat else {
        return Err(value_err("a bot's evaluator is a Network or a .ctnn path"));
    };
    let mcts = MctsConfig {
        c_puct: NETWORK_C_PUCT,
        ..MctsConfig::default()
    };
    match parse_bot(bot, mcts)? {
        BotSpec::Mcts(config) => Ok(Seat::NetSearch { net, config }),
        _ => Err(value_err(format!(
            "{bot:?} takes no checkpoint: only mcts does"
        ))),
    }
}

/// `"agent"`, a `catan-bots` bot, a `.ctnn` path, a `Network`,
/// `(path or Network, temperature)`, or `(bot, path or Network)`.
fn parse_seat(spec: &Bound<'_, PyAny>, loaded: &mut Loaded) -> PyResult<Seat> {
    if let Ok((inner, temperature)) = spec.extract::<(Bound<'_, PyAny>, f32)>() {
        return match parse_seat(&inner, loaded)? {
            Seat::Net { net, .. } => network_seat(net, temperature),
            _ => Err(value_err("only a checkpoint takes a temperature")),
        };
    }
    if let Ok((bot, evaluator)) = spec.extract::<(String, Bound<'_, PyAny>)>() {
        return search_seat(&bot, &evaluator, loaded);
    }
    if let Ok(network) = spec.cast::<PyNetwork>() {
        return network_seat(network.get().net.clone(), 1.0);
    }
    // Accepts `str` and `os.PathLike`.
    let name: PathBuf = spec
        .extract()
        .map_err(|_| value_err(format!("not a player: {spec}")))?;
    match name.to_str() {
        Some("agent") => Ok(Seat::Agent),
        Some("random") => Ok(Seat::Random),
        _ if name.extension().is_some_and(|e| e == "ctnn") => {
            let net = match loaded.iter().find(|(path, _)| *path == name) {
                Some((_, net)) => net.clone(),
                None => {
                    let net = Arc::new(catan_nn::Network::load(&name).map_err(value_err)?);
                    loaded.push((name, net.clone()));
                    net
                }
            };
            network_seat(net, 1.0)
        }
        Some("heuristic") => Err(value_err(
            "\"heuristic\" is no longer a player: use \"value\", catan-bots' one-ply bot",
        )),
        Some(text) => Ok(Seat::Bot(parse_bot(text, MctsConfig::default())?)),
        None => Err(value_err(format!("not a player: {name:?}"))),
    }
}

fn parse_seats(specs: &[Bound<'_, PyAny>]) -> PyResult<Vec<Seat>> {
    let mut loaded = Loaded::new();
    specs.iter().map(|s| parse_seat(s, &mut loaded)).collect()
}

fn lineup(seats: Vec<Seat>) -> PyResult<Lineup> {
    seats
        .try_into()
        .map_err(|v: Vec<Seat>| value_err(format!("expected 4 players, got {}", v.len())))
}

/// `seats` as given, or one agent followed by the three `opponents`.
fn lineup_from(
    opponents: Option<Vec<Bound<'_, PyAny>>>,
    seats: Option<Vec<Bound<'_, PyAny>>>,
) -> PyResult<Lineup> {
    match (seats, opponents) {
        (Some(_), Some(_)) => Err(value_err("pass opponents or seats, not both")),
        (Some(seats), None) => lineup(parse_seats(&seats)?),
        (None, opponents) => {
            let others = match opponents {
                Some(o) if o.len() == 3 => parse_seats(&o)?,
                Some(o) => {
                    return Err(value_err(format!("expected 3 opponents, got {}", o.len())));
                }
                None => vec![Seat::Random; 3],
            };
            lineup([vec![Seat::Agent], others].concat())
        }
    }
}

fn parse_settings(
    board: &str,
    ports: &str,
    best_rate_only: bool,
    max_actions: u32,
) -> PyResult<Settings> {
    let board = match board {
        "shuffled" => BoardMode::Shuffled,
        "random_spiral" => BoardMode::RandomSpiral,
        "random_tokens" => BoardMode::RandomTokens,
        "standard" => BoardMode::Standard,
        other => {
            return Err(value_err(format!(
                "board must be shuffled, random_spiral, random_tokens or standard, \
                 not {other:?}"
            )));
        }
    };
    Ok(Settings {
        board,
        ports: ports.parse().map_err(value_err)?,
        best_rate_only,
        max_actions,
    })
}

fn zeros2<T: Element>(py: Python<'_>, rows: usize, cols: usize) -> Py<PyArray2<T>> {
    PyArray2::zeros(py, [rows, cols], false).unbind()
}

fn zeros1<T: Element>(py: Python<'_>, n: usize) -> Py<PyArray1<T>> {
    PyArray1::zeros(py, n, false).unbind()
}

/// What `VecEnv.search` was given to judge positions with.
enum Evaluator {
    /// Runs in Rust, on the search's own threads.
    Here(Judge),
    /// A Python callable, asked in batches.
    Call(Py<PyAny>),
}

/// `"heuristic"`, a callable, a `Network` or a `.ctnn` path.
fn parse_evaluator(spec: Option<&Bound<'_, PyAny>>) -> PyResult<Evaluator> {
    let Some(spec) = spec else {
        return Ok(Evaluator::Here(Judge::Heuristic));
    };
    if spec.is_callable() {
        return Ok(Evaluator::Call(spec.clone().unbind()));
    }
    // A seat takes `(checkpoint, temperature)`; the search has no use for one.
    if spec.extract::<(Bound<'_, PyAny>, f32)>().is_ok() {
        return Err(value_err("an evaluator takes no temperature"));
    }
    if names_heuristic(spec) {
        return Ok(Evaluator::Here(Judge::Heuristic));
    }
    match parse_seat(spec, &mut Loaded::new())? {
        Seat::Net { net, .. } => Ok(Evaluator::Here(Judge::Net(net))),
        _ => Err(value_err(
            "evaluator must be \"heuristic\", a callable, a Network or a .ctnn path",
        )),
    }
}

/// PUCT's constant for a network's priors, unless the caller says otherwise;
/// the heuristic's is `MctsConfig`'s.
const NETWORK_C_PUCT: f32 = 1.5;

/// `evaluator(flat) -> (policy, value, ...)`, as rows of plain floats.
fn call_evaluator(evaluator: &Py<PyAny>, flat: Vec<f32>) -> PyResult<(Vec<f32>, Vec<f32>)> {
    Python::attach(|py| {
        let rows = flat.len() / FLAT_DIM;
        let flat = PyArray1::from_vec(py, flat).reshape([rows, FLAT_DIM])?;
        let outputs = evaluator.bind(py).call1((flat,))?;
        let head = |i: usize, name: &str, width: usize| -> PyResult<Vec<f32>> {
            let wrong = || {
                value_err(format!(
                    "the evaluator's {name} must be a [{rows}, {width}] float32 array"
                ))
            };
            let array: PyReadonlyArray2<f32> =
                outputs.get_item(i)?.extract().map_err(|_| wrong())?;
            if array.shape() != [rows, width] {
                return Err(wrong());
            }
            Ok(array.as_array().iter().copied().collect())
        };
        Ok((head(0, "policy", ACTION_SPACE)?, head(1, "value", 4)?))
    })
}

/// The arrays every `reset` and `step` fills in place.
struct Buffers {
    flat: Py<PyArray2<f32>>,
    mask: Py<PyArray2<bool>>,
    rewards: Py<PyArray2<f32>>,
    reward: Py<PyArray1<f32>>,
    done: Py<PyArray1<bool>>,
    truncated: Py<PyArray1<bool>>,
    winner: Py<PyArray1<i8>>,
    seat: Py<PyArray1<i8>>,
    player: Py<PyArray1<i8>>,
    acted_seat: Py<PyArray1<i8>>,
    vps: Py<PyArray2<u8>>,
    vp_delta: Py<PyArray2<i8>>,
    players: Py<PyArray2<u8>>,
}

#[pyclass(name = "VecEnv", module = "catan_py")]
struct PyVecEnv {
    env: VecEnv,
    buffers: Buffers,
    /// `flat` and `action_mask`, plus `hex`/`vertex`/`edge`/`global` as views
    /// into `flat`.
    obs: Py<PyDict>,
    info: Py<PyDict>,
    started: bool,
}

/// `flat[:, start..start + len]` reshaped to `shape`, sharing memory.
fn view<'py>(
    flat: &Bound<'py, PyArray2<f32>>,
    start: usize,
    len: usize,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let py = flat.py();
    let columns = PySlice::new(py, start as isize, (start + len) as isize, 1);
    flat.get_item((PySlice::full(py), columns))?
        .call_method1("reshape", (PyTuple::new(py, shape)?,))
}

impl PyVecEnv {
    /// Run `f` on the observation and mask buffers with the GIL released, then
    /// refresh `info`.
    fn advance(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut VecEnv, &mut [f32], &mut [bool]) -> Result<(), String> + Send,
    ) -> PyResult<()> {
        let mut flat = self.buffers.flat.bind(py).readwrite();
        let mut mask = self.buffers.mask.bind(py).readwrite();
        let flat = flat.as_slice_mut()?;
        let mask = mask.as_slice_mut()?;
        let env = &mut self.env;
        // A panic unwinds through here and leaves games half advanced, so
        // `step` asks for a `reset` after one.
        let started = std::mem::replace(&mut self.started, false);
        let result = py.detach(|| f(env, flat, mask));
        self.started = started;
        result.map_err(value_err)?;
        self.write_info(py)
    }

    fn write_info(&self, py: Python<'_>) -> PyResult<()> {
        let b = &self.buffers;
        let mut rewards = b.rewards.bind(py).readwrite();
        let mut reward = b.reward.bind(py).readwrite();
        let mut done = b.done.bind(py).readwrite();
        let mut truncated = b.truncated.bind(py).readwrite();
        let mut winner = b.winner.bind(py).readwrite();
        let mut seat = b.seat.bind(py).readwrite();
        let mut player = b.player.bind(py).readwrite();
        let mut acted_seat = b.acted_seat.bind(py).readwrite();
        let mut vps = b.vps.bind(py).readwrite();
        let mut vp_delta = b.vp_delta.bind(py).readwrite();
        let mut players = b.players.bind(py).readwrite();
        let rewards = rewards.as_slice_mut()?;
        let reward = reward.as_slice_mut()?;
        let done = done.as_slice_mut()?;
        let truncated = truncated.as_slice_mut()?;
        let winner = winner.as_slice_mut()?;
        let seat = seat.as_slice_mut()?;
        let player = player.as_slice_mut()?;
        let acted_seat = acted_seat.as_slice_mut()?;
        let vps = vps.as_slice_mut()?;
        let vp_delta = vp_delta.as_slice_mut()?;
        let players = players.as_slice_mut()?;
        for i in 0..self.env.num_envs() {
            let o = self.env.outcome(i);
            let four = 4 * i..4 * i + 4;
            rewards[four.clone()].copy_from_slice(&o.rewards);
            vps[four.clone()].copy_from_slice(&o.vps);
            vp_delta[four.clone()].copy_from_slice(&o.vp_delta);
            players[four].copy_from_slice(&o.players);
            reward[i] = o.reward;
            done[i] = o.done;
            truncated[i] = o.truncated;
            winner[i] = o.winner;
            seat[i] = o.seat;
            player[i] = o.player;
            acted_seat[i] = o.acted_seat;
        }
        Ok(())
    }
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed = 0,
        opponents = None,
        *,
        seats = None,
        shuffle_seats = true,
        auto_reset = true,
        board = "shuffled",
        ports = "classic",
        best_rate_only = false,
        max_actions = MAX_ACTIONS,
        n_threads = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        num_envs: usize,
        seed: u64,
        opponents: Option<Vec<Bound<'_, PyAny>>>,
        seats: Option<Vec<Bound<'_, PyAny>>>,
        shuffle_seats: bool,
        auto_reset: bool,
        board: &str,
        ports: &str,
        best_rate_only: bool,
        max_actions: u32,
        n_threads: Option<usize>,
    ) -> PyResult<PyVecEnv> {
        let env = VecEnv::new(Config {
            num_envs,
            seed,
            lineup: lineup_from(opponents, seats)?,
            shuffle_seats,
            auto_reset,
            settings: parse_settings(board, ports, best_rate_only, max_actions)?,
            n_threads,
        })
        .map_err(value_err)?;

        let n = num_envs;
        let buffers = Buffers {
            flat: zeros2(py, n, FLAT_DIM),
            mask: zeros2(py, n, ACTION_SPACE),
            rewards: zeros2(py, n, 4),
            reward: zeros1(py, n),
            done: zeros1(py, n),
            truncated: zeros1(py, n),
            winner: zeros1(py, n),
            seat: zeros1(py, n),
            player: zeros1(py, n),
            acted_seat: zeros1(py, n),
            vps: zeros2(py, n, 4),
            vp_delta: zeros2(py, n, 4),
            players: zeros2(py, n, 4),
        };

        let flat = buffers.flat.bind(py);
        let obs = PyDict::new(py);
        obs.set_item("flat", flat)?;
        obs.set_item("hex", view(flat, 0, HEX_LEN, &[n, N_HEXES, F_H])?)?;
        obs.set_item(
            "vertex",
            view(flat, HEX_LEN, VERTEX_LEN, &[n, N_INTERSECTIONS, F_V])?,
        )?;
        let at = HEX_LEN + VERTEX_LEN;
        obs.set_item("edge", view(flat, at, EDGE_LEN, &[n, N_EDGES, F_E])?)?;
        obs.set_item("global", view(flat, at + EDGE_LEN, F_G, &[n, F_G])?)?;
        obs.set_item("action_mask", buffers.mask.bind(py))?;

        let info = PyDict::new(py);
        info.set_item("seat", buffers.seat.bind(py))?;
        info.set_item("player", buffers.player.bind(py))?;
        info.set_item("acted_seat", buffers.acted_seat.bind(py))?;
        info.set_item("rewards", buffers.rewards.bind(py))?;
        info.set_item("truncated", buffers.truncated.bind(py))?;
        info.set_item("winner", buffers.winner.bind(py))?;
        info.set_item("vps", buffers.vps.bind(py))?;
        info.set_item("vp_delta", buffers.vp_delta.bind(py))?;
        info.set_item("players", buffers.players.bind(py))?;

        Ok(PyVecEnv {
            env,
            buffers,
            obs: obs.unbind(),
            info: info.unbind(),
            started: false,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.env.num_envs()
    }

    /// The observation arrays, refilled in place by every `reset` and `step`.
    #[getter]
    fn obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.obs.bind(py).copy()
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.info.bind(py).copy()
    }

    /// Start new games and return `(obs, info)`. `seeds`, one per env, replays
    /// particular games.
    #[pyo3(signature = (seeds = None))]
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Option<Vec<u64>>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        self.advance(py, |env, flat, mask| {
            env.reset(seeds.as_deref(), flat, mask)
        })?;
        self.started = true;
        Ok((self.obs(py)?, self.info(py)?))
    }

    /// One action index per env, for the seat in `info["seat"]`. Returns
    /// `(obs, reward, done, info)`; all four are the same arrays every time.
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyDict>,
    )> {
        if !self.started {
            return Err(PyRuntimeError::new_err("call reset() before step()"));
        }
        // Copied, so the caller may hand in a view of one of our own buffers.
        let actions = actions.as_array().to_vec();
        self.advance(py, |env, flat, mask| env.step(&actions, flat, mask))?;
        Ok((
            self.obs(py)?,
            self.buffers.reward.bind(py).clone(),
            self.buffers.done.bind(py).clone(),
            self.info(py)?,
        ))
    }

    /// IS-MCTS on the pending decision of each env in `rows` (all by default):
    /// `[len(rows), 296]` visit counts. The games do not move.
    ///
    /// The search sees what the acting seat sees, with its card counting, and
    /// guesses the rest afresh in every simulation.
    #[pyo3(signature = (rows = None, *, simulations = 600, c_puct = None, evaluator = None, seed = 0))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        rows: Option<Vec<usize>>,
        simulations: u32,
        c_puct: Option<f32>,
        evaluator: Option<Bound<'py, PyAny>>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if simulations == 0 {
            return Err(value_err("simulations must be at least 1"));
        }
        if c_puct.is_some_and(|c| !c.is_finite() || c < 0.0) {
            return Err(value_err("c_puct must be finite and >= 0"));
        }
        let rows = rows.unwrap_or_else(|| (0..self.env.num_envs()).collect());
        let evaluator = parse_evaluator(evaluator.as_ref())?;
        let mut config = MctsConfig {
            iterations: simulations,
            ..MctsConfig::default()
        };
        config.c_puct = c_puct.unwrap_or(match evaluator {
            Evaluator::Here(Judge::Heuristic) => config.c_puct,
            _ => NETWORK_C_PUCT,
        });
        let env = &self.env;
        let visits = match evaluator {
            Evaluator::Here(judge) => py
                .detach(|| env.search(&rows, config, seed, judge))
                .map_err(value_err)?,
            Evaluator::Call(call) => py.detach(|| {
                env.search_batched(&rows, config, seed, |flat| {
                    call_evaluator(&call, flat).map_err(SearchError)
                })
                .map_err(|e| e.0)
            })?,
        };
        PyArray1::from_vec(py, visits).reshape([rows.len(), ACTION_SPACE])
    }

    /// Swap opponents, for a league. Each env picks the new lineup up when it
    /// starts its next game.
    #[pyo3(signature = (opponents = None, *, seats = None))]
    fn set_opponents(
        &mut self,
        opponents: Option<Vec<Bound<'_, PyAny>>>,
        seats: Option<Vec<Bound<'_, PyAny>>>,
    ) -> PyResult<()> {
        self.env
            .set_lineup(lineup_from(opponents, seats)?)
            .map_err(value_err)
    }
}

/// Play `n_games` between four players entirely in Rust.
///
/// Returns a dict: the engine's counters by absolute seat, plus `player_wins`
/// by position in `players`. With `rotate_seats`, player `p` sits at seat
/// `(p + i) % 4` in game `i`.
#[pyfunction]
#[pyo3(signature = (
    players,
    n_games,
    seed = 0,
    n_threads = None,
    *,
    rotate_seats = true,
    board = "shuffled",
    ports = "classic",
    max_actions = MAX_ACTIONS,
))]
#[allow(clippy::too_many_arguments)]
fn simulate_batch<'py>(
    py: Python<'py>,
    players: Vec<Bound<'py, PyAny>>,
    n_games: u64,
    seed: u64,
    n_threads: Option<usize>,
    rotate_seats: bool,
    board: &str,
    ports: &str,
    max_actions: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let lineup = lineup(parse_seats(&players)?)?;
    if lineup.iter().any(|s| matches!(s, Seat::Agent)) {
        return Err(value_err("simulate_batch cannot seat an agent; use VecEnv"));
    }
    let settings = parse_settings(board, ports, false, max_actions)?;
    let pool = build_pool(n_threads).map_err(value_err)?;
    let batch = py.detach(|| {
        let run = || sim::simulate_batch(&lineup, n_games, seed, rotate_seats, &settings);
        match &pool {
            Some(pool) => pool.install(run),
            None => run(),
        }
    });

    let s = &batch.stats;
    let out = PyDict::new(py);
    out.set_item("games", s.games)?;
    out.set_item("decisions", s.decisions)?;
    out.set_item("actions", s.actions)?;
    out.set_item("turns", s.turns)?;
    out.set_item("stalemates", s.stalemates)?;
    out.set_item("winners", s.winners.to_vec())?;
    out.set_item("player_wins", batch.player_wins.to_vec())?;
    out.set_item(
        "vp_hist",
        s.vp_hist.iter().map(|h| h.to_vec()).collect::<Vec<_>>(),
    )?;
    out.set_item("phase_decisions", s.phase_decisions.to_vec())?;
    out.set_item("phase_actions", s.phase_actions.to_vec())?;
    Ok(out)
}

#[pymodule]
fn catan_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecEnv>()?;
    m.add_class::<PyNetwork>()?;
    m.add_function(wrap_pyfunction!(simulate_batch, m)?)?;
    m.add("ACTION_SPACE", ACTION_SPACE)?;
    m.add("OBS_SCHEMA", OBS_SCHEMA)?;
    m.add("F_HEX", F_H)?;
    m.add("F_VERTEX", F_V)?;
    m.add("F_EDGE", F_E)?;
    m.add("F_GLOBAL", F_G)?;
    m.add("FLAT_DIM", FLAT_DIM)?;
    Ok(())
}
