//! The randomized board generators.

use std::collections::BTreeSet;

use catan_core::board::{Board, RESOURCE_BAG, SPIRAL, STANDARD_PORT_KINDS, TOKEN_ORDER};
use catan_core::cards::DESERT;
use catan_core::topology::symmetry::{HEX_PERM, N_SYMMETRIES};
use catan_core::topology::*;

fn sorted<const K: usize>(mut xs: [u8; K]) -> [u8; K] {
    xs.sort_unstable();
    xs
}

/// Adjacency from axial coordinates, independent of `HEX_NEIGHBOR_MASK`.
fn adjacent(a: usize, b: usize) -> bool {
    let (qa, ra) = HEX_COORDS[a];
    let (qb, rb) = HEX_COORDS[b];
    let (dq, dr) = ((qb - qa) as i32, (rb - ra) as i32);
    (dq.abs() + dr.abs() + (dq + dr).abs()) / 2 == 1
}

/// The bags and the derived tables every generator has to get right.
fn assert_well_formed(b: &Board) {
    assert_eq!(sorted(b.hex_resource), sorted(RESOURCE_BAG));
    assert_eq!(sorted(b.port_kind), sorted(STANDARD_PORT_KINDS));
    assert_eq!(b.port_edges, PORT_EDGES);
    assert_eq!(b.hex_resource[b.desert as usize], DESERT);
    let mut tokens: Vec<u8> = b.hex_number.into_iter().filter(|&n| n != 0).collect();
    assert_eq!(b.hex_number[b.desert as usize], 0);
    tokens.sort_unstable();
    assert_eq!(tokens, sorted(TOKEN_ORDER));
}

#[test]
fn hex_neighbor_mask_agrees_with_the_coordinates() {
    for (a, &mask) in HEX_NEIGHBOR_MASK.iter().enumerate() {
        for b in 0..N_HEXES {
            assert_eq!(mask & (1 << b) != 0, adjacent(a, b), "{a} {b}");
        }
    }
}

/// Seed, resources, numbers, port kinds.
type Pinned = (u64, [u8; 19], [u8; 19], [u8; 9]);

/// Recorded from `main` before the other generators were added: a seed has to
/// keep naming the same board.
#[test]
fn shuffled_boards_have_not_moved() {
    #[rustfmt::skip]
    let pinned: [Pinned; 3] = [
        (0, [1, 2, 0, 4, 1, 3, 0, 4, 3, 3, 0, 2, 4, 2, 2, 3, 0, 1, 5], [5, 2, 6, 8, 10, 9, 3, 4, 3, 11, 4, 8, 11, 6, 5, 10, 12, 9, 0], [1, 5, 2, 0, 5, 4, 5, 3, 5]),
        (7, [0, 1, 2, 4, 4, 1, 0, 3, 3, 2, 0, 2, 3, 4, 2, 5, 3, 1, 0], [5, 2, 6, 8, 10, 9, 3, 4, 3, 11, 4, 8, 11, 6, 5, 0, 12, 9, 10], [5, 5, 2, 3, 1, 0, 5, 5, 4]),
        (12345, [3, 1, 3, 1, 2, 2, 0, 0, 3, 2, 4, 0, 5, 2, 0, 3, 1, 4, 4], [5, 2, 6, 8, 10, 9, 3, 4, 3, 11, 4, 8, 0, 6, 5, 10, 11, 12, 9], [0, 5, 5, 1, 2, 3, 5, 5, 4]),
    ];
    for (seed, resource, number, ports) in pinned {
        let b = Board::shuffled(seed);
        assert_eq!(b.hex_resource, resource, "seed {seed}");
        assert_eq!(b.hex_number, number, "seed {seed}");
        assert_eq!(b.port_kind, ports, "seed {seed}");
    }
}

/// Which of the twelve spirals carry `TOKEN_ORDER` on this board.
fn spirals_of(b: &Board) -> Vec<usize> {
    (0..N_SYMMETRIES)
        .filter(|&s| {
            SPIRAL
                .iter()
                .map(|&h| b.hex_number[HEX_PERM[s][h as usize] as usize])
                .filter(|&n| n != 0)
                .eq(TOKEN_ORDER)
        })
        .collect()
}

#[test]
fn the_twelve_spirals_cover_six_corners_both_ways() {
    // Two consecutive hexes fix both the starting corner and the direction.
    let starts: BTreeSet<(u8, u8)> = (0..N_SYMMETRIES)
        .map(|s| {
            (
                HEX_PERM[s][SPIRAL[0] as usize],
                HEX_PERM[s][SPIRAL[1] as usize],
            )
        })
        .collect();
    assert_eq!(starts.len(), 12);
    let corners: BTreeSet<u8> = starts.iter().map(|&(first, _)| first).collect();
    assert_eq!(corners, BTreeSet::from([0, 2, 7, 11, 16, 18]));

    for (s, perm) in HEX_PERM.iter().enumerate() {
        let walk = SPIRAL.map(|h| perm[h as usize] as usize);
        for w in walk.windows(2) {
            assert!(adjacent(w[0], w[1]), "spiral {s} jumps");
        }
        assert_eq!(walk[18], 9, "spiral {s} must end at the centre");
    }
}

#[test]
fn random_spiral_lays_the_tokens_along_every_spiral() {
    let mut used = BTreeSet::new();
    for seed in 0..600u64 {
        let b = Board::random_spiral(seed);
        assert_well_formed(&b);
        assert_eq!(b, Board::random_spiral(seed));
        let spirals = spirals_of(&b);
        assert!(!spirals.is_empty(), "seed {seed} follows no spiral");
        used.extend(spirals);
    }
    assert_eq!(used.len(), N_SYMMETRIES);
}

#[test]
fn random_tokens_never_puts_red_numbers_side_by_side() {
    let mut reds = BTreeSet::new();
    let mut deserts = BTreeSet::new();
    let mut off_spiral = 0;
    for seed in 0..5_000u64 {
        let b = Board::random_tokens(seed);
        assert_well_formed(&b);
        for x in 0..N_HEXES {
            if !matches!(b.hex_number[x], 6 | 8) {
                continue;
            }
            reds.insert(x);
            for y in 0..N_HEXES {
                assert!(
                    !(adjacent(x, y) && matches!(b.hex_number[y], 6 | 8)),
                    "seed {seed}: red numbers on {x} and {y}"
                );
            }
        }
        deserts.insert(b.desert);
        off_spiral += u32::from(spirals_of(&b).is_empty());
    }
    assert_eq!(reds.len(), N_HEXES, "some hex never gets a 6 or an 8");
    assert_eq!(deserts.len(), N_HEXES, "the desert never reaches some hex");
    assert!(
        off_spiral > 4_900,
        "the tokens are still following a spiral"
    );
    assert_eq!(Board::random_tokens(3), Board::random_tokens(3));
    assert_ne!(Board::random_tokens(3), Board::random_tokens(4));
}
