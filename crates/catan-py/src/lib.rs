//! The thick boundary between Python and the engine.
//!
//! One call crosses it per *batch* of decisions, never per action: forced moves
//! and every opponent seat advance inside Rust, on a rayon pool, with the GIL
//! released. Everything except [`python`] is plain Rust and tested as such.

pub mod bots;
mod python;
pub mod search;
pub mod sim;
pub mod table;
pub mod venv;

pub use table::{BoardMode, Seat};
pub use venv::{Config, VecEnv};
