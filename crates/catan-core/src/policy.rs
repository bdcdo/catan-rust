//! How a seat picks a move.
//!
//! Dispatch is static. `Box<dyn Policy>` on the hot path would put a vtable
//! call in the middle of a loop that runs a few million times a second, and the
//! indirection also blocks inlining `choose` into the playout loop.
//!
//! A policy returns the *index* `k` of its choice, not an `Action`. That lets
//! the caller assert `k < n` and makes it impossible for a policy to fabricate
//! an illegal move.
//!
//! A policy is handed a [`PlayerView`], never the state: what its seat may not
//! see has no path into the choice.

use crate::board::Board;
use crate::legal::LegalActions;
use crate::state::N_PLAYERS;
use crate::view::PlayerView;

pub trait Policy {
    /// The index into `la`, out of `n`, chosen by the seat whose view this is.
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, n: u32) -> u32;
}

/// One policy per seat: an array when the four are the same type, a tuple when
/// an A/B match seats different bots at one table. The view says whose turn to
/// answer it is.
pub trait Policies {
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, n: u32) -> u32;
}

impl<P: Policy> Policies for [P; N_PLAYERS] {
    #[inline]
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, n: u32) -> u32 {
        self[view.seat() as usize].choose(view, board, la, n)
    }
}

impl<A: Policy, B: Policy, C: Policy, D: Policy> Policies for (A, B, C, D) {
    #[inline]
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, n: u32) -> u32 {
        match view.seat() {
            0 => self.0.choose(view, board, la, n),
            1 => self.1.choose(view, board, la, n),
            2 => self.2.choose(view, board, la, n),
            _ => self.3.choose(view, board, la, n),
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
    fn choose(&mut self, _: PlayerView<'_>, _: &Board, _: &LegalActions, n: u32) -> u32 {
        crate::rng::below(&mut self.rng, n)
    }
}
