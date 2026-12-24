//! The benchmark board.
//!
//! [`Board::shuffled`] decides resources, number tokens and harbor kinds. The
//! harbors are then moved to where the classic frame has them.
//!
//! `catan-core` spaces its nine harbors 3-3-4 starting at coastline edge 0,
//! which is not the classic board under any of its twelve symmetries: six
//! harbors coincide and three are one edge off. Engines that accept only the
//! classic positions (Catanatron's adapter is one) turn such a board down, so
//! the arena moves them: `port_edges` and `port_masks` both change, and
//! `catan_core::topology::PORT_EDGES` does **not** describe an arena board.

use catan_core::Board;
use catan_core::board::N_PORT_KINDS;
use catan_core::topology::{COASTLINE, EDGE_END_MASK, N_PORTS};

/// Positions along [`COASTLINE`] of the classic board's nine harbors.
pub const CLASSIC_HARBOR_COAST: [usize; N_PORTS] = [0, 3, 7, 10, 13, 17, 20, 23, 27];

/// The edge under harbor `i`.
pub fn harbor_edge(i: usize) -> u8 {
    COASTLINE[CLASSIC_HARBOR_COAST[i]]
}

/// Put the harbors, in the order of `port_kind`, on `edges`.
pub(crate) fn set_harbors(board: &mut Board, edges: [u8; N_PORTS]) {
    board.port_edges = edges;
    board.port_masks = [0; N_PORT_KINDS];
    for (&edge, &kind) in edges.iter().zip(&board.port_kind) {
        board.port_masks[kind as usize] |= EDGE_END_MASK[edge as usize];
    }
}

/// The board of the benchmark protocol for `seed`.
pub fn benchmark_board(seed: u64) -> Board {
    let mut board = Board::shuffled(seed);
    set_harbors(&mut board, core::array::from_fn(harbor_edge));
    board
}

#[cfg(test)]
mod tests {
    use super::*;
    use catan_core::topology::BOUNDARY_EDGES;

    #[test]
    fn harbors_sit_on_the_coast_and_never_share_a_corner() {
        for seed in 0..50 {
            let b = benchmark_board(seed);
            let union = b.port_masks.iter().fold(0u64, |a, &m| a | m);
            let sum: u32 = b.port_masks.iter().map(|m| m.count_ones()).sum();
            assert_eq!((union.count_ones(), sum), (18, 18), "seed {seed}");
            for (&edge, &kind) in b.port_edges.iter().zip(&b.port_kind) {
                let ends = EDGE_END_MASK[edge as usize];
                assert_eq!(b.port_masks[kind as usize] & ends, ends, "seed {seed}");
            }
        }
        for i in 0..N_PORTS {
            assert!(BOUNDARY_EDGES & (1u128 << harbor_edge(i)) != 0);
        }
    }
}
