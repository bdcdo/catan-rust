//! Random games with a full event log and one tracker per seat.

#![allow(dead_code)]
// Indices name a resource, card kind or seat across parallel arrays.
#![allow(clippy::needless_range_loop)]

use catan_core::action::Action;
use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::event::{Event, apply_observed};
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, Phase};
use catan_core::view::PlayerView;
use catan_obs::BeliefTracker;

/// The engine's own invariant checker.
#[path = "../../../catan-core/tests/common/mod.rs"]
mod engine;

pub struct Game {
    pub board: Board,
    pub state: GameState,
    pub trackers: [BeliefTracker; N_PLAYERS],
    /// The events of the last action.
    pub events: Vec<Event>,
    policy: RandomPolicy,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        let board = Board::shuffled(seed);
        Game {
            state: GameState::new(seed, &board),
            board,
            trackers: std::array::from_fn(|p| BeliefTracker::new(p as u8)),
            events: Vec::with_capacity(8),
            policy: RandomPolicy::new(seed ^ 0x5eed),
        }
    }

    pub fn over(&self) -> bool {
        self.state.phase == Phase::GameOver
    }

    /// Play one random action, or return `None` if the game has ended.
    pub fn step(&mut self) -> Option<Action> {
        if self.over() {
            return None;
        }
        let legal = rules::generate(&self.state);
        let view = PlayerView::new(&self.state, self.state.current);
        let k = self.policy.choose(view, &self.board, &legal, legal.count());
        let a = legal.select(k);
        self.events.clear();
        apply_observed(&mut self.state, &self.board, a, &mut |e| {
            self.events.push(e)
        });
        for event in &self.events {
            for tracker in &mut self.trackers {
                tracker.observe(event);
            }
        }
        Some(a)
    }

    /// The position after at most `plies` actions.
    pub fn at(seed: u64, plies: u32) -> Game {
        let mut g = Game::new(seed);
        for _ in 0..plies {
            if g.step().is_none() {
                break;
            }
        }
        g
    }
}

/// Everything the engine holds true of a reachable state, and that nobody is
/// sitting on a win they should already have claimed.
pub fn assert_valid(s: &GameState, board: &Board) {
    engine::check_invariants(s, board);
    if s.phase == Phase::GameOver {
        return;
    }
    for p in 0..N_PLAYERS as u8 {
        // Longest road can arrive on somebody else's turn.
        let off_turn = p != s.owner() && s.longest_road_holder == p;
        let most = WINNING_VPS - 1 + if off_turn { 2 } else { 0 };
        assert!(s.players[p as usize].vps <= most, "seat {p} already won");
    }
}
