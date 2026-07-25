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

pub mod topology;
