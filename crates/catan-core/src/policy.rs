//! How a seat picks a move.
//!
//! Dispatch is static. `Box<dyn Policy>` on the hot path would put a vtable
//! call in the middle of a loop that runs a few million times a second, and the
//! indirection also blocks inlining `choose` into the playout loop.
//!
//! A policy returns the *index* `k` of its choice, not an `Action`. That lets
//! the caller assert `k < n` and makes it impossible for a policy to fabricate
//! an illegal move.

use crate::board::Board;
use crate::legal::LegalActions;
use crate::state::{GameState, N_PLAYERS};

pub trait Policy {
    fn choose(&mut self, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32;
}

/// One policy per seat. Implemented for homogeneous arrays and for a
/// four-tuple, so a mixed A/B match monomorphises just as well as a uniform
/// one.
pub trait Policies {
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32;
}

impl<P: Policy> Policies for [P; N_PLAYERS] {
    #[inline]
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        self[seat as usize].choose(s, board, la, n)
    }
}

impl<A: Policy, B: Policy, C: Policy, D: Policy> Policies for (A, B, C, D) {
    #[inline]
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        match seat {
            0 => self.0.choose(s, board, la, n),
            1 => self.1.choose(s, board, la, n),
            2 => self.2.choose(s, board, la, n),
            _ => self.3.choose(s, board, la, n),
        }
    }
}

/// Uniform random choice.
///
/// It carries its own generator rather than borrowing the state's. Sharing one
/// would make `choose` need `&mut GameState`, and would entangle the state's
/// stream with who happened to be choosing — destroying the property that state
/// evolution is a pure function of (initial state, action sequence).
#[derive(Clone)]
pub struct RandomPolicy {
    rng: u64,
}

impl RandomPolicy {
    pub fn new(seed: u64) -> RandomPolicy {
        RandomPolicy {
            rng: crate::rng::seed_state(seed),
        }
    }

    /// Four independent policies derived from one master seed.
    pub fn seats(seed: u64) -> [RandomPolicy; N_PLAYERS] {
        std::array::from_fn(|i| {
            RandomPolicy::new(seed ^ 0xa076_1d64_78bd_642fu64.wrapping_mul(i as u64 + 1))
        })
    }
}

impl Policy for RandomPolicy {
    #[inline]
    fn choose(&mut self, _s: &GameState, _board: &Board, _la: &LegalActions, n: u32) -> u32 {
        crate::rng::below(&mut self.rng, n)
    }
}

/// Always takes the first legal action in canonical order. Useful as a fixed
/// reference opponent and for deterministic regression positions.
#[derive(Clone, Default)]
pub struct FirstPolicy;

impl Policy for FirstPolicy {
    #[inline]
    fn choose(&mut self, _s: &GameState, _board: &Board, _la: &LegalActions, _n: u32) -> u32 {
        0
    }
}
