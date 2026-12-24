//! Per-board configuration: which resource and number token sits on each hex,
//! and where each port sits and what kind it is.
//!
//! Every constructor puts the ports at the classic positions;
//! [`Board::with_port_layout`] moves them.
//!
//! This is deliberately *not* part of `GameState`. It never changes during a
//! game, and folding it in would blow the 320-byte `Copy` budget for no gain.
//! Every rules function therefore takes `(&GameState, &Board, ...)`.

use crate::cards::*;
use crate::topology::symmetry::{HEX_PERM, N_SYMMETRIES};
use crate::topology::*;

/// Hexes in spiral order: the outer ring clockwise from the top-left, then the
/// inner ring, then the centre. Number tokens are laid down in this order,
/// skipping the desert. The rulebook walks counter-clockwise; this is the mirror
/// image, which keeps 6 and 8 apart just the same.
#[rustfmt::skip]
pub const SPIRAL: [u8; N_HEXES] = [
    0, 1, 2, 6, 11, 15, 18, 17, 16, 12, 7, 3, // outer ring, 12 hexes
    4, 5, 10, 14, 13, 8,                      // inner ring, 6 hexes
    9,                                        // centre
];

/// The 18 number tokens in the order the rules lay them along the spiral.
#[rustfmt::skip]
pub const TOKEN_ORDER: [u8; 18] = [
    5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11,
];

/// The 19 hex resources of a standard board: 4 wood, 3 brick, 4 sheep,
/// 4 wheat, 3 ore, 1 desert.
#[rustfmt::skip]
pub const RESOURCE_BAG: [u8; N_HEXES] = [
    WOOD, WOOD, WOOD, WOOD,
    BRICK, BRICK, BRICK,
    SHEEP, SHEEP, SHEEP, SHEEP,
    WHEAT, WHEAT, WHEAT, WHEAT,
    ORE, ORE, ORE,
    DESERT,
];

/// Port kinds in coastline order: `0..=4` is a 2:1 port for that resource,
/// [`GENERIC_PORT`] is a 3:1. Four generic and five specific, per the rules.
pub const GENERIC_PORT: u8 = 5;
pub const N_PORT_KINDS: usize = 6;

#[rustfmt::skip]
pub const STANDARD_PORT_KINDS: [u8; N_PORTS] = [
    GENERIC_PORT, WHEAT, ORE, GENERIC_PORT, SHEEP, GENERIC_PORT, BRICK, WOOD, GENERIC_PORT,
];

/// Bit positions in `PlayerState::ports`.
pub const PORT_BIT_GENERIC: u8 = 1 << GENERIC_PORT;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Board {
    /// `0..=4` resource, or [`DESERT`].
    pub hex_resource: [u8; N_HEXES],
    /// Dice value on each hex; `0` on the desert.
    pub hex_number: [u8; N_HEXES],
    pub desert: u8,
    /// For each roll `2..=12`, the producing hexes and what they produce.
    ///
    /// Indexed by the roll itself, so slots 0, 1 and 7 are always empty. Three
    /// slots per roll is headroom: the standard board never puts more than two
    /// hexes on a number.
    pub roll_hexes: [[(u8, u8); 3]; 13],
    pub roll_len: [u8; 13],
    /// Port kind per port, in coastline order.
    pub port_kind: [u8; N_PORTS],
    /// The edge each port sits on, in the same order: one [`PortLayout`]'s
    /// [`edges`](PortLayout::edges) on every board dealt here, and anywhere on
    /// the coast after [`permute_board`](crate::topology::symmetry::permute_board)
    /// or [`with_port_edges`](Board::with_port_edges).
    pub port_edges: [u8; N_PORTS],
    /// `port_masks[k]` is the set of intersections granting port kind `k`.
    ///
    /// The only form kept: settling on `v` costs six test-and-or pairs, which
    /// the compiler unrolls. A per-intersection `[u8; 54]` lookup would hold
    /// exactly the same fact in a second place, and the masks are disjoint, so
    /// "which port is at `v`" is one scan away when a caller wants it.
    pub port_masks: [u64; N_PORT_KINDS],
}

impl Board {
    /// Build the derived tables from a raw layout.
    pub fn new(
        hex_resource: [u8; N_HEXES],
        hex_number: [u8; N_HEXES],
        port_kind: [u8; N_PORTS],
    ) -> Board {
        let mut desert = NONE;
        for (h, &r) in hex_resource.iter().enumerate() {
            if r == DESERT {
                assert_eq!(desert, NONE, "a standard board has exactly one desert");
                desert = h as u8;
            }
        }
        assert_ne!(desert, NONE, "a standard board has a desert");

        let mut roll_hexes = [[(0u8, 0u8); 3]; 13];
        let mut roll_len = [0u8; 13];
        for (h, &n) in hex_number.iter().enumerate() {
            if n == 0 {
                assert_eq!(h as u8, desert, "only the desert has no number");
                continue;
            }
            assert!((2..=12).contains(&n) && n != 7, "invalid number token {n}");
            let slot = &mut roll_len[n as usize];
            assert!(
                (*slot as usize) < 3,
                "more than three hexes on the number {n}"
            );
            roll_hexes[n as usize][*slot as usize] = (h as u8, hex_resource[h]);
            *slot += 1;
        }

        Board {
            hex_resource,
            hex_number,
            desert,
            roll_hexes,
            roll_len,
            port_kind,
            port_edges: [NONE; N_PORTS],
            port_masks: [0; N_PORT_KINDS],
        }
        .with_port_layout(PortLayout::default())
    }

    /// The same hexes, numbers and port kinds with the ports at `layout`'s
    /// positions.
    pub fn with_port_layout(self, layout: PortLayout) -> Board {
        // No two ports of a layout share an intersection — that is what makes
        // the masks disjoint, and it is a compile-time assertion in `topology`.
        self.with_port_edges(layout.edges())
    }

    /// The same, with port `i` on `edges[i]`: for a board dealt elsewhere,
    /// whose ports may be on any coastal edges.
    pub fn with_port_edges(mut self, edges: [u8; N_PORTS]) -> Board {
        self.port_edges = edges;
        self.port_masks = [0; N_PORT_KINDS];
        for (&edge, &kind) in self.port_edges.iter().zip(&self.port_kind) {
            assert!((kind as usize) < N_PORT_KINDS, "invalid port kind {kind}");
            self.port_masks[kind as usize] |= EDGE_END_MASK[edge as usize];
        }
        self
    }

    /// A fixed board: resources laid along the spiral with the desert at the
    /// centre, tokens in the canonical order. Deterministic, and the default
    /// for tests and benchmarks so that positions stay comparable.
    pub fn standard() -> Board {
        // RESOURCE_BAG ends with the desert, and the spiral ends at the centre.
        Board::from_spiral(RESOURCE_BAG)
    }

    /// A random but well-formed board: the resource bag and the port kinds are
    /// permuted, then laid down exactly as [`Board::standard`] lays them.
    ///
    /// This exists for the property tests, which otherwise assert everything
    /// about a single fixed layout — one where the desert is always the centre
    /// hex. It is deliberately *not* used by the benchmarks or the throughput
    /// gate: those need positions that stay comparable between runs, and
    /// PERF.md means nothing if the board moves under it.
    pub fn shuffled(seed: u64) -> Board {
        let (_, bag, ports) = shuffled_bags(seed);
        Board::from_spiral_with_ports(bag, ports)
    }

    /// [`shuffled`](Board::shuffled), with the spiral also started from a
    /// random one of the six corners and run in a random direction — the twelve
    /// images of [`SPIRAL`] under the board's symmetries.
    pub fn random_spiral(seed: u64) -> Board {
        let (mut rng, bag, ports) = shuffled_bags(seed);
        let sym = crate::rng::below_unbiased(&mut rng, N_SYMMETRIES as u32) as usize;
        let spiral = SPIRAL.map(|h| HEX_PERM[sym][h as usize]);
        Board::lay_along(&spiral, bag, ports)
    }

    /// Resources, port kinds and number tokens all shuffled, with no two of the
    /// red numbers (6 and 8, in any combination) on adjacent hexes — the
    /// rulebook's condition for a fully random set-up.
    ///
    /// Tokens are reshuffled until the rule holds, which picks uniformly among
    /// the legal layouts. This runs once per board, so the retries are free.
    pub fn random_tokens(seed: u64) -> Board {
        let (mut rng, bag, ports) = shuffled_bags(seed);
        let reading_order: [u8; N_HEXES] = core::array::from_fn(|h| h as u8);
        let mut tokens = TOKEN_ORDER;
        loop {
            shuffle(&mut rng, &mut tokens);
            let numbers = tokens_along(&reading_order, &bag, &tokens);
            if !red_numbers_touch(&numbers) {
                return Board::new(bag, numbers, ports);
            }
        }
    }

    /// Lay `bag` along the spiral, then lay the number tokens along the spiral
    /// skipping the desert. `bag` must be a permutation of [`RESOURCE_BAG`].
    pub fn from_spiral(bag: [u8; N_HEXES]) -> Board {
        Board::from_spiral_with_ports(bag, STANDARD_PORT_KINDS)
    }

    /// [`from_spiral`](Board::from_spiral) with the port kinds chosen too.
    pub fn from_spiral_with_ports(bag: [u8; N_HEXES], port_kind: [u8; N_PORTS]) -> Board {
        Board::lay_along(&SPIRAL, bag, port_kind)
    }

    fn lay_along(spiral: &[u8; N_HEXES], bag: [u8; N_HEXES], port_kind: [u8; N_PORTS]) -> Board {
        let mut hex_resource = [DESERT; N_HEXES];
        for (i, &h) in spiral.iter().enumerate() {
            hex_resource[h as usize] = bag[i];
        }
        let hex_number = tokens_along(spiral, &hex_resource, &TOKEN_ORDER);
        Board::new(hex_resource, hex_number, port_kind)
    }
}

/// The resource bag and the port kinds shuffled for `seed`, and the generator
/// for whatever else the board draws.
fn shuffled_bags(seed: u64) -> (u64, [u8; N_HEXES], [u8; N_PORTS]) {
    let mut rng = crate::rng::seed_state(seed);
    let mut bag = RESOURCE_BAG;
    shuffle(&mut rng, &mut bag);
    let mut ports = STANDARD_PORT_KINDS;
    shuffle(&mut rng, &mut ports);
    (rng, bag, ports)
}

/// Lay `tokens` on the hexes in `order`, skipping the desert.
fn tokens_along(
    order: &[u8; N_HEXES],
    hex_resource: &[u8; N_HEXES],
    tokens: &[u8; 18],
) -> [u8; N_HEXES] {
    let mut hex_number = [0u8; N_HEXES];
    let mut t = 0;
    for &h in order {
        if hex_resource[h as usize] == DESERT {
            continue;
        }
        hex_number[h as usize] = tokens[t];
        t += 1;
    }
    assert_eq!(t, tokens.len());
    hex_number
}

fn red_numbers_touch(numbers: &[u8; N_HEXES]) -> bool {
    let red = (0..N_HEXES)
        .filter(|&h| matches!(numbers[h], 6 | 8))
        .fold(0u32, |m, h| m | (1 << h));
    (0..N_HEXES).any(|h| red & (1 << h) != 0 && HEX_NEIGHBOR_MASK[h] & red != 0)
}

/// Fisher-Yates, on the exactly-uniform reduction rather than the cheap one.
/// This runs once per board, never on the hot path, so there is no reason to
/// take the bias.
fn shuffle<const K: usize>(state: &mut u64, xs: &mut [u8; K]) {
    let mut i = K;
    while i > 1 {
        i -= 1;
        let j = crate::rng::below_unbiased(state, i as u32 + 1) as usize;
        xs.swap(i, j);
    }
}

impl Default for Board {
    fn default() -> Self {
        Board::standard()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spiral_is_a_permutation_and_is_contiguous() {
        let mut seen = [false; N_HEXES];
        for &h in SPIRAL.iter() {
            assert!(!seen[h as usize], "spiral repeats hex {h}");
            seen[h as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));

        // Consecutive spiral entries must be axially adjacent, except where the
        // walk steps from the outer ring to the inner one and from the inner
        // ring to the centre.
        let adj = |a: u8, b: u8| {
            let (qa, ra) = HEX_COORDS[a as usize];
            let (qb, rb) = HEX_COORDS[b as usize];
            let (dq, dr) = ((qb - qa) as i32, (rb - ra) as i32);
            (dq.abs() + dr.abs() + (dq + dr).abs()) / 2 == 1
        };
        for w in SPIRAL.windows(2) {
            assert!(adj(w[0], w[1]), "spiral jumps from {} to {}", w[0], w[1]);
        }
        assert!(adj(SPIRAL[11], SPIRAL[0]), "outer ring must close");
        assert!(adj(SPIRAL[17], SPIRAL[12]), "inner ring must close");
    }

    #[test]
    fn token_multiset_is_correct() {
        let mut count = [0u32; 13];
        for &t in TOKEN_ORDER.iter() {
            count[t as usize] += 1;
        }
        assert_eq!(count[2], 1);
        assert_eq!(count[12], 1);
        assert_eq!(count[7], 0);
        for n in [3, 4, 5, 6, 8, 9, 10, 11] {
            assert_eq!(count[n], 2, "number {n}");
        }
        assert_eq!(TOKEN_ORDER.len(), 18);
    }

    #[test]
    fn resource_bag_is_correct() {
        let mut count = [0u32; 6];
        for &r in RESOURCE_BAG.iter() {
            count[r as usize] += 1;
        }
        assert_eq!(count, [4, 3, 4, 4, 3, 1]);
    }

    #[test]
    fn standard_board_roll_tables() {
        let b = Board::standard();
        assert_eq!(b.roll_len[7], 0, "nobody produces on a seven");
        assert_eq!(b.roll_len[0], 0);
        assert_eq!(b.roll_len[1], 0);
        let producing: u32 = b.roll_len.iter().map(|&n| n as u32).sum();
        assert_eq!(producing, 18, "18 hexes carry a number");
        assert_eq!(b.hex_number[b.desert as usize], 0);

        // Every producing entry must agree with hex_resource, and no producing
        // hex may be the desert.
        for roll in 2..=12u8 {
            for slot in 0..b.roll_len[roll as usize] as usize {
                let (h, r) = b.roll_hexes[roll as usize][slot];
                assert_eq!(b.hex_number[h as usize], roll);
                assert_eq!(b.hex_resource[h as usize], r);
                assert_ne!(r, DESERT);
            }
        }
    }

    #[test]
    fn standard_board_puts_the_desert_in_the_centre() {
        let b = Board::standard();
        assert_eq!(b.desert, 9);
        assert_eq!(HEX_COORDS[9], (0, 0));
    }

    #[test]
    fn ports_are_well_formed() {
        for layout in PortLayout::ALL {
            let b = Board::standard().with_port_layout(layout);
            // Four generic, one 2:1 of each resource.
            let mut kinds = [0u32; N_PORT_KINDS];
            for &k in b.port_kind.iter() {
                kinds[k as usize] += 1;
            }
            assert_eq!(kinds, [1, 1, 1, 1, 1, 4], "5 specific ports and 4 generic");

            // 18 distinct intersections carry a port, and port_masks partitions
            // them: the union has 18 bits and so does the sum of the parts,
            // which can only both hold if no intersection appears in two masks.
            let union = b.port_masks.iter().fold(0u64, |a, &m| a | m);
            assert_eq!(union.count_ones(), 18);
            let sum: u32 = b.port_masks.iter().map(|m| m.count_ones()).sum();
            assert_eq!(sum, 18, "port_masks must be disjoint");

            // Each mask must match the ports of that kind, edge by edge.
            for (p, (&e, &kind)) in b.port_edges.iter().zip(&b.port_kind).enumerate() {
                let ends = EDGE_END_MASK[e as usize];
                assert_eq!(
                    b.port_masks[kind as usize] & ends,
                    ends,
                    "port {p} is missing from the mask for kind {kind}"
                );
                // Every port sits on the coast.
                assert!(BOUNDARY_EDGES & (1u128 << e) != 0);
            }
        }
    }

    /// The corner pairs of the classic board's nine harbors, transcribed from
    /// `Bridges/osp/classic-board.json` in OfficialLahusa/Lanzenbrecher (the
    /// Open Seat Protocol's reference board) into this crate's intersection ids.
    /// Written as corners so it does not lean on [`COASTLINE`] positions.
    const CLASSIC_HARBORS: [(u8, u8); N_PORTS] = [
        (0, 3),
        (1, 5),
        (10, 15),
        (11, 16),
        (26, 32),
        (33, 38),
        (42, 46),
        (47, 51),
        (49, 52),
    ];

    #[test]
    fn every_constructor_deals_the_classic_harbor_positions() {
        for b in [
            Board::standard(),
            Board::shuffled(3),
            Board::random_spiral(3),
            Board::random_tokens(3),
        ] {
            let mut corners = b.port_edges.map(|e| EDGE_ENDS[e as usize]);
            corners.sort_unstable();
            assert_eq!(corners, CLASSIC_HARBORS);
        }
    }

    #[test]
    fn a_port_layout_moves_only_the_ports() {
        let classic = Board::shuffled(5);
        let shifted = classic.clone().with_port_layout(PortLayout::Shifted);
        assert_eq!(shifted.hex_resource, classic.hex_resource);
        assert_eq!(shifted.hex_number, classic.hex_number);
        assert_eq!(shifted.port_kind, classic.port_kind);
        assert_eq!(shifted.port_edges, PortLayout::Shifted.edges());
        assert_ne!(shifted.port_masks, classic.port_masks);
        assert_eq!(shifted.with_port_layout(PortLayout::Classic), classic);
    }

    #[test]
    fn every_shuffled_board_is_well_formed() {
        // The property tests take a board per case, so a malformed one would
        // show up as a confusing rules failure rather than as a board bug.
        for seed in 0..200u64 {
            let b = Board::shuffled(seed);

            let mut res = [0u32; 6];
            for &r in b.hex_resource.iter() {
                res[r as usize] += 1;
            }
            assert_eq!(res, [4, 3, 4, 4, 3, 1], "seed {seed}: wrong resource bag");

            assert_eq!(b.hex_number[b.desert as usize], 0);
            let producing: u32 = b.roll_len.iter().map(|&n| n as u32).sum();
            assert_eq!(producing, 18, "seed {seed}");
            assert_eq!(b.roll_len[7], 0);

            let mut kinds = [0u32; N_PORT_KINDS];
            for &k in b.port_kind.iter() {
                kinds[k as usize] += 1;
            }
            assert_eq!(kinds, [1, 1, 1, 1, 1, 4], "seed {seed}: wrong port bag");
            let sum: u32 = b.port_masks.iter().map(|m| m.count_ones()).sum();
            assert_eq!(sum, 18, "seed {seed}: port masks overlap");
        }
    }

    #[test]
    fn shuffling_actually_moves_the_desert_around() {
        // If the shuffle were a no-op the property tests would silently go on
        // covering exactly one layout, which is the thing this is here to fix.
        let deserts: std::collections::BTreeSet<u8> =
            (0..200u64).map(|s| Board::shuffled(s).desert).collect();
        assert!(
            deserts.len() > 10,
            "the desert only landed on {} distinct hexes",
            deserts.len()
        );
        assert_eq!(Board::shuffled(7).desert, Board::shuffled(7).desert);
    }
}
