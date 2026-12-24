//! The benchmark board.

use catan_core::{Board, PortLayout};

/// Where the benchmark protocol has the harbors.
pub const BENCHMARK_PORTS: PortLayout = PortLayout::Classic;

/// The board of the benchmark protocol for `seed`: [`Board::shuffled`] with the
/// harbors at [`BENCHMARK_PORTS`].
pub fn benchmark_board(seed: u64) -> Board {
    Board::shuffled(seed).with_port_layout(BENCHMARK_PORTS)
}
