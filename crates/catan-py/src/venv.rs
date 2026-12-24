//! Many [`Table`]s stepped together on a rayon pool.
//!
//! Nothing here depends on Python: the bindings hand in the observation and
//! mask buffers as slices.

use std::sync::Arc;

use catan_bots::HeuristicEvaluator;
use catan_bots::search::MctsConfig;
use catan_core::action::{ACTION_SPACE, Action, K_SKIP};
use catan_core::{N_PLAYERS, Phase, rng};
use catan_nn::Network;
use catan_obs::{action_from_index, action_index};
use rayon::prelude::*;

use crate::search::{self, Forward, Local, NetEvaluator};
use crate::table::{FLAT_DIM, Lineup, MIN_MAX_ACTIONS, Seat, Settings, Table, mix};

#[derive(Clone)]
pub struct Config {
    pub num_envs: usize,
    pub seed: u64,
    pub lineup: Lineup,
    /// Deal the lineup to absolute seats afresh every game. Otherwise lineup
    /// index is the seat.
    pub shuffle_seats: bool,
    /// Start the next game as soon as one ends.
    pub auto_reset: bool,
    pub settings: Settings,
    /// `None` uses rayon's global pool.
    pub n_threads: Option<usize>,
}

/// What one step did to one env.
///
/// `seat` and `player` belong to the decision now waiting. Everything else
/// describes the game the submitted action was played in, which under
/// `auto_reset` has already been replaced if `done`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    /// Absolute seat to act, or -1 once a game is over and not reset.
    pub seat: i8,
    /// Lineup index of whoever is at `seat`, or -1 with it. After a `done` this
    /// is the only way to know it: `players` still describes the old game.
    pub player: i8,
    /// Absolute seat that took the submitted action.
    pub acted_seat: i8,
    /// 1 for the winner, 0 otherwise, by absolute seat; only when `done`.
    pub rewards: [f32; N_PLAYERS],
    /// `rewards[acted_seat]`: what a single agent is after.
    pub reward: f32,
    pub done: bool,
    /// `done` because of the action cap, with no winner.
    pub truncated: bool,
    pub winner: i8,
    /// Victory points by absolute seat, hidden victory-point cards included: a
    /// training signal, never an input to a policy.
    pub vps: [u8; N_PLAYERS],
    /// Change in `vps` since the previous step of the same game, counting from
    /// zero: over a game these add up to its final `vps`.
    pub vp_delta: [i8; N_PLAYERS],
    /// Lineup index at each absolute seat.
    pub players: [u8; N_PLAYERS],
}

impl Outcome {
    const EMPTY: Outcome = Outcome {
        seat: -1,
        player: -1,
        acted_seat: -1,
        rewards: [0.0; N_PLAYERS],
        reward: 0.0,
        done: false,
        truncated: false,
        winner: -1,
        vps: [0; N_PLAYERS],
        vp_delta: [0; N_PLAYERS],
        players: [0, 1, 2, 3],
    };
}

struct Env {
    index: u64,
    episode: u64,
    table: Table,
    out: Outcome,
    /// VPs already handed out through `vp_delta` in the current game.
    reported: [u8; N_PLAYERS],
    /// What `apply` will be given; set by the validation pass.
    next: Action,
}

pub struct VecEnv {
    config: Config,
    envs: Vec<Env>,
    pool: Option<rayon::ThreadPool>,
}

fn seats_for(seed: u64, shuffle: bool) -> [u8; N_PLAYERS] {
    let mut players = [0, 1, 2, 3];
    if shuffle {
        let mut state = rng::seed_state(mix(seed, 3));
        for i in (1..N_PLAYERS).rev() {
            players.swap(i, rng::below_unbiased(&mut state, i as u32 + 1) as usize);
        }
    }
    players
}

fn check(config: &Config) -> Result<(), String> {
    if config.num_envs == 0 {
        return Err("num_envs must be at least 1".into());
    }
    if config.settings.max_actions < MIN_MAX_ACTIONS {
        return Err(format!("max_actions must be at least {MIN_MAX_ACTIONS}"));
    }
    if !config.lineup.iter().any(|s| matches!(s, Seat::Agent)) {
        return Err("a VecEnv needs an agent seat; use simulate_batch otherwise".into());
    }
    Ok(())
}

impl Env {
    fn start(&mut self, config: &Config, seed: u64) {
        let players = seats_for(seed, config.shuffle_seats);
        self.table = Table::new(seed, &config.lineup, players, &config.settings);
        self.reported = [0; N_PLAYERS];
        // An agent decides within the first MIN_MAX_ACTIONS actions.
        let pending = self.table.advance(&config.settings, None);
        debug_assert!(pending);
    }

    /// Over, and waiting for `reset` because `auto_reset` is off.
    fn halted(&self) -> bool {
        self.out.seat < 0
    }

    /// Point `out` at the decision now waiting.
    fn waiting(&self, out: &mut Outcome) {
        let seat = self.table.state.current;
        out.seat = seat as i8;
        out.player = self.table.players[seat as usize] as i8;
    }

    fn next_seed(&mut self, config: &Config) -> u64 {
        self.episode += 1;
        mix(mix(config.seed, self.index), self.episode)
    }

    fn observe(&self, config: &Config, obs: &mut [f32], mask: &mut [bool]) {
        if self.halted() {
            obs.fill(0.0);
            mask.fill(false);
            mask[skip_index()] = true;
            return;
        }
        let mut legal = [0.0; ACTION_SPACE];
        self.table.encode(&config.settings, obs, &mut legal);
        for (m, l) in mask.iter_mut().zip(legal) {
            *m = l > 0.0;
        }
    }

    fn begin(&mut self, config: &Config, seed: u64, obs: &mut [f32], mask: &mut [bool]) {
        self.start(config, seed);
        let mut out = Outcome {
            vps: self.table.vps(),
            players: self.table.players,
            ..Outcome::EMPTY
        };
        self.waiting(&mut out);
        self.out = out;
        self.observe(config, obs, mask);
    }

    fn step(&mut self, config: &Config, obs: &mut [f32], mask: &mut [bool]) {
        if self.halted() {
            self.out = Outcome {
                vps: self.out.vps,
                players: self.out.players,
                ..Outcome::EMPTY
            };
            return self.observe(config, obs, mask);
        }
        let acted = self.table.state.current;
        self.table.apply(self.next);
        let pending = self.table.advance(&config.settings, None);

        let vps = self.table.vps();
        let mut out = Outcome {
            acted_seat: acted as i8,
            vps,
            vp_delta: std::array::from_fn(|p| vps[p] as i8 - self.reported[p] as i8),
            players: self.table.players,
            ..Outcome::EMPTY
        };
        self.reported = vps;
        if pending {
            self.waiting(&mut out);
        } else {
            out.done = true;
            out.truncated = self.table.state.phase != Phase::GameOver;
            if let Some(w) = self.table.winner() {
                out.winner = w as i8;
                out.rewards[w as usize] = 1.0;
                out.reward = out.rewards[acted as usize];
            }
            if config.auto_reset {
                let seed = self.next_seed(config);
                self.start(config, seed);
                self.waiting(&mut out);
            }
        }
        self.out = out;
        self.observe(config, obs, mask);
    }
}

/// Who judges the positions of a search run here.
#[derive(Clone)]
pub enum Judge {
    Heuristic,
    Net(Arc<Network>),
}

fn judged<F: Forward>(
    table: &Table,
    config: MctsConfig,
    seed: u64,
    forward: F,
) -> Result<[f32; ACTION_SPACE], String> {
    let mut broken = false;
    let visits = table.search(config, seed, NetEvaluator::new(forward, &mut broken));
    if broken {
        return Err("the evaluator returned a NaN or an infinity".into());
    }
    Ok(visits)
}

/// A pool of `n_threads`, or `None` to use rayon's global one.
pub(crate) fn build_pool(n_threads: Option<usize>) -> Result<Option<rayon::ThreadPool>, String> {
    n_threads
        .map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build())
        .transpose()
        .map_err(|e| e.to_string())
}

fn skip_index() -> usize {
    action_index(Action::new(K_SKIP, 0), 0)
}

impl VecEnv {
    /// Call [`reset`](VecEnv::reset) before the first [`step`](VecEnv::step).
    pub fn new(config: Config) -> Result<VecEnv, String> {
        check(&config)?;
        let pool = build_pool(config.n_threads)?;
        let envs = (0..config.num_envs)
            .map(|i| Env {
                index: i as u64,
                episode: 0,
                table: Table::new(0, &config.lineup, [0, 1, 2, 3], &config.settings),
                out: Outcome::EMPTY,
                reported: [0; N_PLAYERS],
                next: Action(0),
            })
            .collect();
        Ok(VecEnv { config, envs, pool })
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Change who plays. Takes effect as each env starts its next game.
    pub fn set_lineup(&mut self, lineup: Lineup) -> Result<(), String> {
        let config = Config {
            lineup,
            ..self.config.clone()
        };
        check(&config)?;
        self.config = config;
        Ok(())
    }

    pub fn outcome(&self, env: usize) -> &Outcome {
        &self.envs[env].out
    }

    /// The games a search of `rows` is about.
    fn searched(&self, rows: &[usize]) -> Result<Vec<&Env>, String> {
        rows.iter()
            .map(|&i| {
                self.envs
                    .get(i)
                    .filter(|env| !env.halted())
                    .ok_or_else(|| format!("env {i}: no decision is waiting"))
            })
            .collect()
    }

    /// IS-MCTS on the pending decision of each env in `rows`: visit counts,
    /// `[rows.len() * 296]`, by action index. Nothing moves.
    pub fn search(
        &self,
        rows: &[usize],
        config: MctsConfig,
        seed: u64,
        judge: Judge,
    ) -> Result<Vec<f32>, String> {
        let envs = self.searched(rows)?;
        let run = || {
            envs.par_iter()
                .zip(rows)
                .map(|(env, &row)| {
                    let seed = mix(seed, row as u64);
                    match &judge {
                        Judge::Heuristic => {
                            let heuristic = HeuristicEvaluator::default();
                            Ok(env.table.search(config, seed, heuristic))
                        }
                        Judge::Net(net) => {
                            judged(&env.table, config, seed, Local::new(net.clone()))
                        }
                    }
                })
                .collect::<Result<Vec<_>, String>>()
        };
        let visits = match &self.pool {
            Some(pool) => pool.install(run),
            None => run(),
        }?;
        Ok(visits.concat())
    }

    /// [`search`](VecEnv::search) judged by `evaluate`, called on this thread
    /// with a batch from all the searched games at once. See
    /// [`search::batched`].
    pub fn search_batched<E: From<String>>(
        &self,
        rows: &[usize],
        config: MctsConfig,
        seed: u64,
        evaluate: impl FnMut(Vec<f32>) -> Result<(Vec<f32>, Vec<f32>), E>,
    ) -> Result<Vec<f32>, E> {
        let envs = self.searched(rows)?;
        let visits = search::batched(
            envs.len(),
            |job, remote| {
                let seed = mix(seed, rows[job] as u64);
                judged(&envs[job].table, config, seed, remote)
            },
            evaluate,
        )?;
        let visits = visits.into_iter().collect::<Result<Vec<_>, String>>()?;
        Ok(visits.concat())
    }

    fn for_each_env(
        &mut self,
        obs: &mut [f32],
        mask: &mut [bool],
        f: impl Fn(&Config, usize, &mut Env, &mut [f32], &mut [bool]) + Send + Sync,
    ) {
        assert_eq!(obs.len(), self.envs.len() * FLAT_DIM);
        assert_eq!(mask.len(), self.envs.len() * ACTION_SPACE);
        let Self { config, envs, pool } = self;
        let mut run = || {
            envs.par_iter_mut()
                .zip(obs.par_chunks_mut(FLAT_DIM))
                .zip(mask.par_chunks_mut(ACTION_SPACE))
                .enumerate()
                .for_each(|(i, ((env, obs), mask))| f(config, i, env, obs, mask));
        };
        match pool {
            Some(pool) => pool.install(&mut run),
            None => run(),
        }
    }

    /// Start a new game everywhere.
    ///
    /// `seeds` gives each env its game seed, for replay and paired evaluation;
    /// without it every env draws the next one from the master seed.
    pub fn reset(
        &mut self,
        seeds: Option<&[u64]>,
        obs: &mut [f32],
        mask: &mut [bool],
    ) -> Result<(), String> {
        if let Some(seeds) = seeds
            && seeds.len() != self.envs.len()
        {
            return Err(format!(
                "{} seeds for {} envs",
                seeds.len(),
                self.envs.len()
            ));
        }
        self.for_each_env(obs, mask, |config, i, env, obs, mask| {
            let seed = match seeds {
                Some(s) => s[i],
                None => env.next_seed(config),
            };
            env.begin(config, seed, obs, mask);
        });
        Ok(())
    }

    /// Apply one action per env and advance each to its next agent decision.
    ///
    /// All actions are checked first: on error nothing has moved. The index of
    /// a halted env is ignored.
    pub fn step(
        &mut self,
        actions: &[i64],
        obs: &mut [f32],
        mask: &mut [bool],
    ) -> Result<(), String> {
        if actions.len() != self.envs.len() {
            return Err(format!(
                "{} actions for {} envs",
                actions.len(),
                self.envs.len()
            ));
        }
        for (i, (env, &raw)) in self.envs.iter_mut().zip(actions).enumerate() {
            if env.halted() {
                continue;
            }
            let seat = env.table.state.current;
            env.next = usize::try_from(raw)
                .ok()
                .filter(|&k| k < ACTION_SPACE)
                .map(|k| action_from_index(k, seat))
                .filter(|&a| env.table.legal.contains(a))
                .ok_or_else(|| format!("env {i}: action {raw} is not legal for seat {seat}"))?;
        }
        self.for_each_env(obs, mask, |config, _, env, obs, mask| {
            env.step(config, obs, mask);
        });
        Ok(())
    }
}
