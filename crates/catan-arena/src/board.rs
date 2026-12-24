//! The benchmark board.

use catan_core::{Board, PortLayout};

/// The board of the benchmark protocol for `seed`: [`Board::shuffled`] with the
/// harbors in the classic positions.
pub fn benchmark_board(seed: u64) -> Board {
    Board::shuffled(seed).with_port_layout(PortLayout::Classic)
}
