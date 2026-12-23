//! PyO3 bindings. Arguments are converted here, the work happens elsewhere with
//! the GIL released.

use std::sync::Arc;

use catan_core::action::ACTION_SPACE;
use catan_core::sim::MAX_ACTIONS;
use catan_nn::{Arch, Header, Observation, Output, Scratch};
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
};
use crate::venv::{Config, VecEnv};

fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A loaded `.ctnn` checkpoint, shared by every seat that plays it.
#[pyclass(frozen, name = "Network", module = "catan_py")]
struct PyNetwork {
    net: Arc<catan_nn::Network>,
}

#[pymethods]
impl PyNetwork {
    #[new]
    fn new(path: std::path::PathBuf) -> PyResult<PyNetwork> {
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
        let header = Header {
            arch,
            obs_schema: OBS_SCHEMA,
            f_hex: F_H as u32,
            f_vertex: F_V as u32,
            f_edge: F_E as u32,
            f_global: F_G as u32,
            width,
            layers,
            aux_dim,
        };
        let net = catan_nn::Network::random(header, seed).map_err(value_err)?;
        Ok(PyNetwork { net: Arc::new(net) })
    }

    /// Write the checkpoint as a `.ctnn` file.
    fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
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
        let data = flat.as_slice().map_err(value_err)?;
        let aux_dim = h.aux_dim as usize;
        let [hex, vertex, edge] = [
            19 * h.f_hex as usize,
            54 * h.f_vertex as usize,
            72 * h.f_edge as usize,
        ];
        let net = &self.net;
        let outputs: Vec<Output> = py.detach(|| {
            data.par_chunks(width)
                .map_init(Scratch::default, |scratch, row| {
                    let (hex, rest) = row.split_at(hex);
                    let (vertex, rest) = rest.split_at(vertex);
                    let (edge, global) = rest.split_at(edge);
                    let mut out = Output::default();
                    let obs = Observation {
                        hex,
                        vertex,
                        edge,
                        global,
                    };
                    net.forward(obs, scratch, &mut out);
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

/// `"agent"`, `"random"`, `"heuristic"`, a `.ctnn` path, a `Network`, or
/// `(path or Network, temperature)`.
fn parse_seat(spec: &Bound<'_, PyAny>) -> PyResult<Seat> {
    if let Ok((inner, temperature)) = spec.extract::<(Bound<'_, PyAny>, f32)>() {
        return match parse_seat(&inner)? {
            Seat::Net { net, .. } => network_seat(net, temperature),
            _ => Err(value_err("only a checkpoint takes a temperature")),
        };
    }
    if let Ok(network) = spec.cast::<PyNetwork>() {
        return network_seat(network.get().net.clone(), 1.0);
    }
    let name: String = spec
        .extract()
        .map_err(|_| value_err(format!("not a player: {spec}")))?;
    match name.as_str() {
        "agent" => Ok(Seat::Agent),
        "random" => Ok(Seat::Random),
        "heuristic" => Ok(Seat::Heuristic),
        path if path.ends_with(".ctnn") => {
            let net = catan_nn::Network::load(path).map_err(value_err)?;
            network_seat(Arc::new(net), 1.0)
        }
        other => Err(value_err(format!(
            "unknown player {other:?}: expected agent, random, heuristic or a .ctnn path"
        ))),
    }
}

fn parse_lineup(players: &[Bound<'_, PyAny>]) -> PyResult<Lineup> {
    let seats: Vec<Seat> = players.iter().map(parse_seat).collect::<PyResult<_>>()?;
    seats
        .try_into()
        .map_err(|v: Vec<Seat>| value_err(format!("expected 4 players, got {}", v.len())))
}

/// `seats` as given, or one agent followed by the three `opponents`.
fn lineup_from(
    py: Python<'_>,
    opponents: Option<Vec<Bound<'_, PyAny>>>,
    seats: Option<Vec<Bound<'_, PyAny>>>,
) -> PyResult<Lineup> {
    let name = |s: &str| -> PyResult<Bound<'_, PyAny>> { Ok(s.into_pyobject(py)?.into_any()) };
    match (seats, opponents) {
        (Some(_), Some(_)) => Err(value_err("pass opponents or seats, not both")),
        (Some(seats), None) => parse_lineup(&seats),
        (None, opponents) => {
            let opponents = match opponents {
                Some(o) if o.len() == 3 => o,
                Some(o) => {
                    return Err(value_err(format!("expected 3 opponents, got {}", o.len())));
                }
                None => vec![name("random")?, name("random")?, name("random")?],
            };
            let mut all = vec![name("agent")?];
            all.extend(opponents);
            parse_lineup(&all)
        }
    }
}

fn parse_settings(board: &str, best_rate_only: bool, max_actions: u32) -> PyResult<Settings> {
    let board = match board {
        "shuffled" => BoardMode::Shuffled,
        "standard" => BoardMode::Standard,
        other => {
            return Err(value_err(format!(
                "board must be \"shuffled\" or \"standard\", not {other:?}"
            )));
        }
    };
    Ok(Settings {
        board,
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
    fn write_info(&self, py: Python<'_>) -> PyResult<()> {
        let b = &self.buffers;
        let mut rewards = b.rewards.bind(py).readwrite();
        let mut reward = b.reward.bind(py).readwrite();
        let mut done = b.done.bind(py).readwrite();
        let mut truncated = b.truncated.bind(py).readwrite();
        let mut winner = b.winner.bind(py).readwrite();
        let mut seat = b.seat.bind(py).readwrite();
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
        best_rate_only: bool,
        max_actions: u32,
        n_threads: Option<usize>,
    ) -> PyResult<PyVecEnv> {
        let env = VecEnv::new(Config {
            num_envs,
            seed,
            lineup: lineup_from(py, opponents, seats)?,
            shuffle_seats,
            auto_reset,
            settings: parse_settings(board, best_rate_only, max_actions)?,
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
            acted_seat: zeros1(py, n),
            vps: zeros2(py, n, 4),
            vp_delta: zeros2(py, n, 4),
            players: zeros2(py, n, 4),
        };

        let flat = buffers.flat.bind(py);
        let obs = PyDict::new(py);
        obs.set_item("flat", flat)?;
        obs.set_item("hex", view(flat, 0, HEX_LEN, &[n, 19, F_H])?)?;
        obs.set_item("vertex", view(flat, HEX_LEN, VERTEX_LEN, &[n, 54, F_V])?)?;
        let at = HEX_LEN + VERTEX_LEN;
        obs.set_item("edge", view(flat, at, EDGE_LEN, &[n, 72, F_E])?)?;
        obs.set_item("global", view(flat, at + EDGE_LEN, F_G, &[n, F_G])?)?;
        obs.set_item("action_mask", buffers.mask.bind(py))?;

        let info = PyDict::new(py);
        info.set_item("seat", buffers.seat.bind(py))?;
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
        let mut flat = self.buffers.flat.bind(py).readwrite();
        let mut mask = self.buffers.mask.bind(py).readwrite();
        let flat = flat.as_slice_mut()?;
        let mask = mask.as_slice_mut()?;
        let env = &mut self.env;
        py.detach(|| env.reset(seeds.as_deref(), flat, mask))
            .map_err(value_err)?;
        self.started = true;
        self.write_info(py)?;
        for array in [&self.buffers.done, &self.buffers.truncated] {
            array.bind(py).readwrite().as_slice_mut()?.fill(false);
        }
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
        {
            let mut flat = self.buffers.flat.bind(py).readwrite();
            let mut mask = self.buffers.mask.bind(py).readwrite();
            let flat = flat.as_slice_mut()?;
            let mask = mask.as_slice_mut()?;
            let env = &mut self.env;
            py.detach(|| env.step(&actions, flat, mask))
                .map_err(value_err)?;
        }
        self.write_info(py)?;
        Ok((
            self.obs(py)?,
            self.buffers.reward.bind(py).clone(),
            self.buffers.done.bind(py).clone(),
            self.info(py)?,
        ))
    }

    /// Swap opponents, for a league. Each env picks the new lineup up when it
    /// starts its next game.
    #[pyo3(signature = (opponents = None, *, seats = None))]
    fn set_opponents(
        &mut self,
        py: Python<'_>,
        opponents: Option<Vec<Bound<'_, PyAny>>>,
        seats: Option<Vec<Bound<'_, PyAny>>>,
    ) -> PyResult<()> {
        self.env
            .set_lineup(lineup_from(py, opponents, seats)?)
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
    max_actions: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let lineup = parse_lineup(&players)?;
    if lineup.iter().any(|s| matches!(s, Seat::Agent)) {
        return Err(value_err("simulate_batch cannot seat an agent; use VecEnv"));
    }
    let settings = parse_settings(board, false, max_actions)?;
    let pool = n_threads
        .map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build())
        .transpose()
        .map_err(value_err)?;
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
