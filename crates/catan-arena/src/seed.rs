//! Independent random streams derived from one run seed.
//!
//! Everything random in a run is a function of `(run seed, stream, index)`, so a
//! board can be replayed on its own and no result depends on how many threads
//! played the run.

use catan_core::rng::seed_state;

#[derive(Clone, Copy)]
pub enum Stream {
    Board = 1,
    Game = 2,
    Dice = 3,
    Policy = 4,
    Bootstrap = 5,
}

pub fn derive(seed: u64, stream: Stream, index: u64) -> u64 {
    seed_state(seed_state(seed ^ seed_state(stream as u64)).wrapping_add(index))
}
