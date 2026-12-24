//! An allocation-free Settlers of Catan rules engine.
//!
//! The two invariants that everything else follows from:
//!
//! - `GameState` is `Copy` and heap-free, at most 320 bytes. Copying a state is
//!   a few nanoseconds, which is why there is no undo machinery anywhere.
//! - Legal actions are **generated, never filtered**. `generate` returns a
//!   fixed struct of bitmasks and applies cost gates before producing any
//!   category, so unaffordable moves are never enumerated in the first place.
//!
//! See the crate README for the measurement discipline these exist to serve.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod action;
pub mod board;
pub mod cards;
pub mod counters;
pub mod event;
pub mod legal;
pub mod policy;
pub mod rng;
pub mod rules;
pub mod sim;
pub mod state;
pub mod topology;
pub mod view;

pub use action::Action;
pub use board::Board;
pub use legal::LegalActions;
pub use state::{GameState, N_PLAYERS, Phase, PlayerState};
pub use topology::PortLayout;
pub use view::{PlayerView, SeatView};
