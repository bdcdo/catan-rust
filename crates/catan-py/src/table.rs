//! One game with four heterogeneous seats, advanced until somebody outside Rust
//! has to decide.

use std::cell::RefCell;
use std::sync::Arc;

use catan_core::action::{ACTION_SPACE, Action};
use catan_core::event::apply_observed;
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::sim::{MAX_ACTIONS, Stats};
use catan_core::{Board, GameState, LegalActions, N_PLAYERS, Phase, rng, rules};
use catan_nn::{Network, Observation, Output, Scratch};
use catan_obs::{
    BeliefTracker, EncodeOptions, F_E, F_G, F_H, F_V, GraphObsMut, OBS_SCHEMA, ObserverView,
    action_from_index, encode,
};

use crate::bots;

pub const HEX_LEN: usize = 19 * F_H;
pub const VERTEX_LEN: usize = 54 * F_V;
pub const EDGE_LEN: usize = 72 * F_E;
/// Width of one flat observation: hex, vertex, edge, global, in that order.
pub const FLAT_DIM: usize = HEX_LEN + VERTEX_LEN + EDGE_LEN + F_G;

/// Fewest actions a game may be capped at: every seat has had a decision by
/// then, so a capped game still reaches any agent.
pub const MIN_MAX_ACTIONS: u32 = 16;

/// Who sits somewhere.
#[derive(Clone)]
pub enum Seat {
    /// Decided outside Rust.
    Agent,
    /// Uniform over the legal actions.
    Random,
    /// [`bots::choose`].
    Heuristic,
    /// A `.ctnn` checkpoint. `temperature == 0` plays the argmax; above it, a
    /// sample from the softmax of the masked logits at that temperature.
    Net { net: Arc<Network>, temperature: f32 },
}

/// The four players of a lineup, in the order they were configured. Which
/// absolute seat each one takes is decided per game.
pub type Lineup = [Seat; N_PLAYERS];

/// Whether `net` was trained on the encoder this build has.
pub fn check_network(net: &Network) -> Result<(), String> {
    let h = net.header();
    let got = (h.obs_schema, h.f_hex, h.f_vertex, h.f_edge, h.f_global);
    let want = (OBS_SCHEMA, F_H as u32, F_V as u32, F_E as u32, F_G as u32);
    if got != want {
        return Err(format!(
            "checkpoint expects (obs_schema, f_hex, f_vertex, f_edge, f_global) = {got:?}, \
             this build encodes {want:?}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardMode {
    /// A different board every game, [`Board::shuffled`]: resources and ports
    /// permuted, number tokens in their printed order.
    Shuffled,
    /// [`Board::random_spiral`]: the spiral's corner and direction vary too.
    RandomSpiral,
    /// [`Board::random_tokens`]: the number tokens are shuffled as well.
    RandomTokens,
    /// [`Board::standard`], for comparisons with the engine's own playouts.
    Standard,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub board: BoardMode,
    /// Mask maritime trades that a better rate for the same cards makes
    /// wasteful. They stay legal if submitted.
    pub best_rate_only: bool,
    pub max_actions: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            board: BoardMode::Shuffled,
            best_rate_only: false,
            max_actions: MAX_ACTIONS,
        }
    }
}

/// SplitMix64 over the combination, for independent streams from one seed.
pub(crate) fn mix(a: u64, b: u64) -> u64 {
    let mut z = a
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(b.wrapping_mul(0xd1b5_4a32_d192_ed03));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub struct Table {
    pub board: Board,
    pub state: GameState,
    /// The legal set of the pending agent decision.
    pub legal: LegalActions,
    pub actions: u32,
    /// Index into the lineup, by absolute seat.
    pub players: [u8; N_PLAYERS],
    seats: [Seat; N_PLAYERS],
    /// Card counting, only for the seats that look at an observation.
    trackers: [Option<BeliefTracker>; N_PLAYERS],
    random: [RandomPolicy; N_PLAYERS],
    rng: u64,
}

struct NetScratch {
    obs: Vec<f32>,
    mask: [f32; ACTION_SPACE],
    scratch: Scratch,
    out: Output,
}

thread_local! {
    static NET: RefCell<NetScratch> = RefCell::new(NetScratch {
        obs: vec![0.0; FLAT_DIM],
        mask: [0.0; ACTION_SPACE],
        scratch: Scratch::default(),
        out: Output::default(),
    });
}

/// Encode `seat`'s view into one flat observation and its mask.
fn encode_seat(
    state: &GameState,
    board: &Board,
    seat: u8,
    tracker: &BeliefTracker,
    best_rate_only: bool,
    obs: &mut [f32],
    mask: &mut [f32; ACTION_SPACE],
) {
    let (hex, rest) = obs.split_at_mut(HEX_LEN);
    let (vertex, rest) = rest.split_at_mut(VERTEX_LEN);
    let (edge, global) = rest.split_at_mut(EDGE_LEN);
    encode(
        &ObserverView::of(state, seat),
        board,
        tracker,
        EncodeOptions { best_rate_only },
        GraphObsMut {
            hex,
            vertex,
            edge,
            global,
            action_mask: mask,
        },
    );
}

fn unit(state: &mut u64) -> f32 {
    (rng::next_u32(state) >> 8) as f32 / (1u32 << 24) as f32
}

/// An index of `logits` among those with `mask > 0`.
fn pick(logits: &[f32], mask: &[f32], temperature: f32, state: &mut u64) -> usize {
    let legal = || (0..logits.len()).filter(|&i| mask[i] > 0.0);
    let best = legal()
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .expect("a decision has a legal action");
    if temperature <= 0.0 {
        return best;
    }
    // Relative to the largest logit, so the exponentials cannot overflow.
    let weight = |i: usize| ((logits[i] - logits[best]) / temperature).exp();
    let total: f32 = legal().map(weight).sum();
    let mut left = unit(state) * total;
    for i in legal() {
        left -= weight(i);
        if left < 0.0 {
            return i;
        }
    }
    best
}

impl Table {
    /// `players[s]` is the lineup index sitting at absolute seat `s`.
    pub fn new(seed: u64, lineup: &Lineup, players: [u8; N_PLAYERS], settings: &Settings) -> Table {
        // Not `seed` itself: the dice stream starts there.
        let board_seed = mix(seed, 1);
        let board = match settings.board {
            BoardMode::Shuffled => Board::shuffled(board_seed),
            BoardMode::RandomSpiral => Board::random_spiral(board_seed),
            BoardMode::RandomTokens => Board::random_tokens(board_seed),
            BoardMode::Standard => Board::standard(),
        };
        let state = GameState::new(seed, &board);
        let seats: [Seat; N_PLAYERS] = std::array::from_fn(|s| lineup[players[s] as usize].clone());
        let trackers = std::array::from_fn(|s| {
            matches!(seats[s], Seat::Agent | Seat::Net { .. }).then(|| BeliefTracker::new(s as u8))
        });
        Table {
            board,
            state,
            legal: LegalActions::EMPTY,
            actions: 0,
            players,
            seats,
            trackers,
            random: RandomPolicy::seats(seed),
            rng: rng::seed_state(mix(seed, 2)),
        }
    }

    /// Apply a legal action and let every card counter see it.
    pub fn apply(&mut self, a: Action) {
        if self.trackers.iter().all(Option::is_none) {
            rules::apply(&mut self.state, &self.board, a);
        } else {
            let trackers = &mut self.trackers;
            apply_observed(&mut self.state, &self.board, a, &mut |event| {
                for t in trackers.iter_mut().flatten() {
                    t.observe(&event);
                }
            });
        }
        self.actions += 1;
    }

    pub fn finished(&self, settings: &Settings) -> bool {
        self.state.phase == Phase::GameOver || self.actions >= settings.max_actions
    }

    /// Play forced moves and every non-agent seat. Returns `true` when an agent
    /// has a decision to make, `false` when the game is over.
    ///
    /// `stats` counts the actions applied here, the way `sim::play_game` does.
    pub fn advance(&mut self, settings: &Settings, mut stats: Option<&mut Stats>) -> bool {
        while !self.finished(settings) {
            let la = rules::generate(&self.state);
            let n = la.count();
            debug_assert!(n > 0, "no legal action in {:?}", self.state.phase);
            let phase = self.state.phase.index();
            let seat = self.state.current as usize;
            if let Some(stats) = stats.as_deref_mut() {
                stats.phase_actions[phase] += 1;
                if n > 1 {
                    stats.phase_decisions[phase] += 1;
                    stats.decisions += 1;
                }
            }
            let a = if n == 1 {
                la.select(0)
            } else if matches!(self.seats[seat], Seat::Agent) {
                self.legal = la;
                return true;
            } else {
                self.choose(seat, &la, n)
            };
            self.apply(a);
        }
        false
    }

    /// Record a finished game, matching `sim::play_game`'s bookkeeping.
    pub fn record_end(&self, stats: &mut Stats) {
        stats.games += 1;
        stats.actions += u64::from(self.actions);
        stats.turns += u64::from(self.state.turn);
        match self.winner() {
            Some(w) => stats.winners[w as usize] += 1,
            None => stats.stalemates += u64::from(self.state.phase != Phase::GameOver),
        }
        for (hist, p) in stats.vp_hist.iter_mut().zip(&self.state.players) {
            hist[(p.vps as usize).min(12)] += 1;
        }
    }

    pub fn winner(&self) -> Option<u8> {
        rules::victory::winner(&self.state)
    }

    pub fn vps(&self) -> [u8; N_PLAYERS] {
        std::array::from_fn(|p| self.state.players[p].vps)
    }

    /// The observation and mask of the seat to act, which must be an agent.
    pub fn encode(&self, settings: &Settings, obs: &mut [f32], mask: &mut [f32; ACTION_SPACE]) {
        let seat = self.state.current;
        let tracker = self.trackers[seat as usize]
            .as_ref()
            .expect("an agent seat has a tracker");
        encode_seat(
            &self.state,
            &self.board,
            seat,
            tracker,
            settings.best_rate_only,
            obs,
            mask,
        );
    }

    fn choose(&mut self, seat: usize, la: &LegalActions, n: u32) -> Action {
        match &self.seats[seat] {
            Seat::Agent => unreachable!("agent decisions come from outside"),
            Seat::Random => {
                let k = self.random[seat].choose(&self.state, &self.board, la, n);
                la.select(k)
            }
            Seat::Heuristic => {
                let mut legal = [Action(0); ACTION_SPACE];
                let counts = la.counts();
                for k in 0..n {
                    legal[k as usize] = la.select_with(&counts, k);
                }
                bots::choose(
                    &self.state,
                    &self.board,
                    la,
                    &legal[..n as usize],
                    &mut self.rng,
                )
            }
            Seat::Net { net, temperature } => NET.with_borrow_mut(|s| {
                let tracker = self.trackers[seat]
                    .as_ref()
                    .expect("a network seat has a tracker");
                // Checkpoints play with whatever the engine allows.
                encode_seat(
                    &self.state,
                    &self.board,
                    seat as u8,
                    tracker,
                    false,
                    &mut s.obs,
                    &mut s.mask,
                );
                let (hex, rest) = s.obs.split_at(HEX_LEN);
                let (vertex, rest) = rest.split_at(VERTEX_LEN);
                let (edge, global) = rest.split_at(EDGE_LEN);
                net.forward(
                    Observation {
                        hex,
                        vertex,
                        edge,
                        global,
                    },
                    &mut s.scratch,
                    &mut s.out,
                );
                let i = pick(&s.out.policy, &s.mask, *temperature, &mut self.rng);
                action_from_index(i, seat as u8)
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_only_returns_legal_indices() {
        let logits = [5.0, 1.0, 9.0, 1.0];
        let mask = [0.0, 1.0, 0.0, 1.0];
        let mut state = rng::seed_state(1);
        let mut seen = [false; 4];
        for _ in 0..200 {
            seen[pick(&logits, &mask, 1.0, &mut state)] = true;
        }
        assert_eq!(seen, [false, true, false, true]);
    }

    #[test]
    fn pick_greedy_and_extreme_logits() {
        let mask = [1.0; 3];
        let mut state = rng::seed_state(1);
        assert_eq!(pick(&[0.0, 3.0, 2.0], &mask, 0.0, &mut state), 1);
        assert_eq!(pick(&[0.0, 1e30, -1e30], &mask, 1.0, &mut state), 1);
    }

    /// The loop is the engine's playout loop: same seeds, same games.
    #[test]
    fn four_random_seats_reproduce_play_many() {
        let settings = Settings {
            board: BoardMode::Standard,
            ..Settings::default()
        };
        let lineup = [Seat::Random, Seat::Random, Seat::Random, Seat::Random];
        let mut stats = Stats::default();
        for seed in 40..60 {
            let mut t = Table::new(seed, &lineup, [0, 1, 2, 3], &settings);
            assert!(!t.advance(&settings, Some(&mut stats)));
            t.record_end(&mut stats);
        }
        let want = catan_core::sim::play_many(40, 20, &Board::standard(), RandomPolicy::seats);
        assert_eq!(stats, want);
    }
}
