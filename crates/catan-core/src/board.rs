//! Per-board configuration: which resource and number token sits on each hex,
//! and which kind of port sits on each port edge.
//!
//! This is deliberately *not* part of `GameState`. It never changes during a
//! game, and folding it in would blow the 320-byte `Copy` budget for no gain.
//! Every rules function therefore takes `(&GameState, &Board, ...)`.

use crate::cards::*;
use crate::topology::*;

/// Hexes in spiral order: the outer ring clockwise from the top-left, then the
/// inner ring, then the centre. Number tokens are laid down in this order,
/// skipping the desert, exactly as the physical game instructs.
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

#[derive(Clone)]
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
    /// Port kind reachable from each intersection, or [`NONE`].
    pub port_at: [u8; N_INTERSECTIONS],
    /// `port_masks[k]` is the set of intersections granting port kind `k`.
    /// This is the form the hot path uses: settling on `v` costs six
    /// test-and-or pairs, which the compiler unrolls.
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

        let mut port_at = [NONE; N_INTERSECTIONS];
        let mut port_masks = [0u64; N_PORT_KINDS];
        for (p, &kind) in port_kind.iter().enumerate() {
            assert!((kind as usize) < N_PORT_KINDS, "invalid port kind {kind}");
            let m = PORT_INTERSECTIONS[p];
            port_masks[kind as usize] |= m;
            let mut rest = m;
            while rest != 0 {
                let v = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                debug_assert_eq!(port_at[v], NONE, "two ports on intersection {v}");
                port_at[v] = kind;
            }
        }

        Board {
            hex_resource,
            hex_number,
            desert,
            roll_hexes,
            roll_len,
            port_kind,
            port_at,
            port_masks,
        }
    }

    /// A fixed board: resources laid along the spiral with the desert at the
    /// centre, tokens in the canonical order. Deterministic, and the default
    /// for tests and benchmarks so that positions stay comparable.
    pub fn standard() -> Board {
        // RESOURCE_BAG ends with the desert, and the spiral ends at the centre.
        Board::from_spiral(RESOURCE_BAG)
    }

    /// Lay `bag` along the spiral, then lay the number tokens along the spiral
    /// skipping the desert. `bag` must be a permutation of [`RESOURCE_BAG`].
    pub fn from_spiral(bag: [u8; N_HEXES]) -> Board {
        let mut hex_resource = [DESERT; N_HEXES];
        for (i, &h) in SPIRAL.iter().enumerate() {
            hex_resource[h as usize] = bag[i];
        }
        let mut hex_number = [0u8; N_HEXES];
        let mut t = 0;
        for &h in SPIRAL.iter() {
            if hex_resource[h as usize] == DESERT {
                continue;
            }
            hex_number[h as usize] = TOKEN_ORDER[t];
            t += 1;
        }
        assert_eq!(t, TOKEN_ORDER.len());
        Board::new(hex_resource, hex_number, STANDARD_PORT_KINDS)
    }

    /// Total number of producing hexes. Always 18 on a standard board.
    pub fn producing_hexes(&self) -> u32 {
        self.roll_len.iter().map(|&n| n as u32).sum()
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
        assert_eq!(b.producing_hexes(), 18, "18 hexes carry a number");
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
        let b = Board::standard();
        // Four generic, one 2:1 of each resource.
        let mut kinds = [0u32; N_PORT_KINDS];
        for &k in b.port_kind.iter() {
            kinds[k as usize] += 1;
        }
        assert_eq!(kinds, [1, 1, 1, 1, 1, 4], "5 specific ports and 4 generic");

        // 18 distinct intersections carry a port, and port_masks partitions them.
        let with_port = b.port_at.iter().filter(|&&k| k != NONE).count();
        assert_eq!(with_port, 18);
        let union = b.port_masks.iter().fold(0u64, |a, &m| a | m);
        assert_eq!(union.count_ones(), 18);
        let sum: u32 = b.port_masks.iter().map(|m| m.count_ones()).sum();
        assert_eq!(sum, 18, "port_masks must be disjoint");

        // port_at and port_masks must agree.
        for (v, &k) in b.port_at.iter().enumerate() {
            if k == NONE {
                assert!(union & (1u64 << v) == 0);
            } else {
                assert!(b.port_masks[k as usize] & (1u64 << v) != 0);
            }
        }

        // Every port sits on the coast.
        for &e in PORT_EDGES.iter() {
            assert!(BOUNDARY_EDGES & (1u128 << e) != 0);
        }
    }
}
