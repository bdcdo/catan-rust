//! Random games with a full event log and one tracker per seat.

#![allow(dead_code)]
// Indices name a resource, card kind or seat across parallel arrays.
#![allow(clippy::needless_range_loop)]

use catan_core::action::Action;
use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::event::{EventBuf, apply_observed};
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, Phase};
use catan_obs::BeliefTracker;

pub struct Game {
    pub board: Board,
    pub state: GameState,
    pub trackers: [BeliefTracker; N_PLAYERS],
    /// The events of the last action.
    pub events: EventBuf,
    policy: RandomPolicy,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        let board = Board::shuffled(seed);
        Game {
            state: GameState::new(seed, &board),
            board,
            trackers: std::array::from_fn(|p| BeliefTracker::new(p as u8)),
            events: EventBuf::new(),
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
        let k = self
            .policy
            .choose(&self.state, &self.board, &legal, legal.count());
        let a = legal.select(k);
        self.events.clear();
        apply_observed(&mut self.state, &self.board, a, &mut self.events);
        for event in self.events.as_slice() {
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

/// The conservation laws and cached fields any reachable state satisfies.
pub fn assert_valid(s: &GameState) {
    for r in 0..N_RESOURCES {
        let held: u32 = s.players.iter().map(|p| p.hand[r] as u32).sum();
        assert_eq!(held + s.bank[r] as u32, 19, "resource {r} not conserved");
    }
    for k in 0..N_DEV_KINDS {
        let out: u32 = s
            .players
            .iter()
            .map(|p| p.devs[k] as u32 + p.devs_played[k] as u32)
            .sum();
        assert_eq!(
            out + s.dev_deck[k] as u32,
            DEV_DECK_START[k] as u32,
            "dev kind {k} not conserved"
        );
        assert!(
            s.bought_this_turn[k] <= s.players[s.owner() as usize].devs[k],
            "the owner bought a card they do not hold"
        );
    }
    for p in 0..N_PLAYERS {
        assert_eq!(s.players[p].vps, s.recompute_vps(p), "stale vps for {p}");
    }
    assert_eq!(s.recompute_occupancy(), (s.occupied, s.blocked));
    if s.phase != Phase::GameOver {
        assert!(s.players[s.owner() as usize].vps < WINNING_VPS);
    }
}
