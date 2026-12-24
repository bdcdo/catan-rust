//! A 4-player evaluation arena for `catan-core`.
//!
//! The protocol it implements is `docs/BENCHMARK.md`; this crate is where each
//! clause of it becomes code:
//!
//! - [`duel`]: every board is played four times, the candidate once in each
//!   seat, against three copies of the baseline.
//! - [`stats`]: Wilson intervals, and the board-level cluster bootstrap that is
//!   the interval to quote.
//! - [`compare`]: four different players, in all 24 seating orders.
//! - [`sprt`]: a sequential test over board clusters, Fishtest style.
//! - [`rating`]: Plackett-Luce over finishing orders.
//! - [`osp`]: the Open Seat Protocol, as referee and as agent.

pub mod board;
pub mod compare;
pub mod duel;
pub mod game;
pub mod osp;
pub mod policy;
pub mod rating;
pub mod runner;
pub mod seed;
pub mod sprt;
pub mod stats;
