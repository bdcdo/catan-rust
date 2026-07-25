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

/// One policy per seat. Implemented for a homogeneous array; a mixed A/B match
/// wants an impl over a tuple of four distinct policies, which is a few lines
/// and belongs with the first caller that needs it.
pub trait Policies {
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32;
}

impl<P: Policy> Policies for [P; N_PLAYERS] {
    #[inline]
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        self[seat as usize].choose(s, board, la, n)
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
