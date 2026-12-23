//! The 12 isometries of the hexagonal board — the dihedral group D6 — as
//! permutations of hex, intersection and edge ids.
//!
//! Derived at compile time from the same integer coordinates as the topology
//! itself, so there is nothing to transcribe. A symmetry is an index `0..12`:
//!
//! - `0..6` rotate counter-clockwise by `sym * 60°`; `0` is the identity.
//! - `6..12` mirror left to right first, then rotate by `(sym - 6) * 60°`.
//!
//! Every table reads "where does this go": `VERTEX_PERM[sym][v]` is the
//! intersection that `v` lands on.
//!
//! **The port frame is less symmetric than the board.** The nine port positions
//! of [`PORT_EDGES`](super::PORT_EDGES) only repeat every 120°, so nine of the
//! twelve symmetries move ports to coastal edges the printed frame never uses.
//! [`permute_board`] carries the positions along, which keeps the permuted game
//! exactly equivalent, but the result is not a board that
//! [`Board::new`] could have built.

use super::coords::hex_center;
use super::derive::{edge_id, vertex_id};
use super::{HEX_INTERSECTIONS, N_EDGES, N_HEXES, N_INTERSECTIONS, N_PORTS, T};
use crate::action::*;
use crate::board::Board;

/// Six rotations, each with and without a mirror.
pub const N_SYMMETRIES: usize = 12;

/// The image of a point, in the vertex units of [`super::coords`].
///
/// One unit of `x` is `√3/2` of a hex side and one unit of `y` is half a side,
/// which is why a 60° turn has this integer form. It is exact for every point
/// with `x + y` even, and all hex centres and corners have that.
const fn transform(sym: usize, p: (i32, i32)) -> (i32, i32) {
    let (mut x, mut y) = p;
    if sym >= 6 {
        x = -x;
    }
    let mut turns = sym % 6;
    while turns > 0 {
        (x, y) = ((x - y) / 2, (3 * x + y) / 2);
        turns -= 1;
    }
    (x, y)
}

const fn hex_at(centre: (i32, i32)) -> u8 {
    let mut h = 0;
    while h < N_HEXES {
        let (x, y) = hex_center(T.hex_coords[h].0, T.hex_coords[h].1);
        if x == centre.0 && y == centre.1 {
            return h as u8;
        }
        h += 1;
    }
    panic!("point is not the centre of a board hex");
}

pub const HEX_PERM: [[u8; N_HEXES]; N_SYMMETRIES] = {
    let mut out = [[0u8; N_HEXES]; N_SYMMETRIES];
    let mut s = 0;
    while s < N_SYMMETRIES {
        let mut h = 0;
        while h < N_HEXES {
            let (q, r) = T.hex_coords[h];
            out[s][h] = hex_at(transform(s, hex_center(q, r)));
            h += 1;
        }
        s += 1;
    }
    out
};

pub const VERTEX_PERM: [[u8; N_INTERSECTIONS]; N_SYMMETRIES] = {
    let mut out = [[0u8; N_INTERSECTIONS]; N_SYMMETRIES];
    let mut s = 0;
    while s < N_SYMMETRIES {
        let mut v = 0;
        while v < N_INTERSECTIONS {
            out[s][v] = vertex_id(&T.vertex_coords, transform(s, T.vertex_coords[v]));
            v += 1;
        }
        s += 1;
    }
    out
};

/// An edge goes wherever its two endpoints go; [`edge_id`] fails the build if
/// that pair is not an edge.
pub const EDGE_PERM: [[u8; N_EDGES]; N_SYMMETRIES] = {
    let mut out = [[0u8; N_EDGES]; N_SYMMETRIES];
    let mut s = 0;
    while s < N_SYMMETRIES {
        let mut e = 0;
        while e < N_EDGES {
            let (a, b) = T.edge_ends[e];
            out[s][e] = edge_id(
                &T.edge_ends,
                VERTEX_PERM[s][a as usize],
                VERTEX_PERM[s][b as usize],
            );
            e += 1;
        }
        s += 1;
    }
    out
};

/// `INV_PERM[sym]` undoes `sym`.
pub const INV_PERM: [usize; N_SYMMETRIES] = {
    let mut out = [0usize; N_SYMMETRIES];
    let mut s = 0;
    while s < N_SYMMETRIES {
        let mut t = 0;
        'search: loop {
            assert!(t < N_SYMMETRIES, "a symmetry has no inverse");
            let mut v = 0;
            while v < N_INTERSECTIONS {
                if VERTEX_PERM[t][VERTEX_PERM[s][v] as usize] as usize != v {
                    t += 1;
                    continue 'search;
                }
                v += 1;
            }
            break;
        }
        out[s] = t;
        s += 1;
    }
    out
};

// The hex and vertex tables are derived independently of each other, so check
// that they describe the same motion: the corners of a hex must land on the
// corners of its image. The exhaustive version is in `tests/symmetry.rs`.
const _: () = {
    let mut s = 0;
    while s < N_SYMMETRIES {
        let mut h = 0;
        while h < N_HEXES {
            let image = HEX_INTERSECTIONS[HEX_PERM[s][h] as usize];
            let mut v = 0;
            while v < N_INTERSECTIONS {
                if HEX_INTERSECTIONS[h] & (1u64 << v) != 0 {
                    assert!(
                        image & (1u64 << VERTEX_PERM[s][v]) != 0,
                        "hex and intersection permutations disagree"
                    );
                }
                v += 1;
            }
            h += 1;
        }
        s += 1;
    }
};

/// Move every set bit of a hex mask.
#[inline]
pub fn permute_hexes(sym: usize, mask: u32) -> u32 {
    let perm = &HEX_PERM[sym];
    let mut rest = mask;
    let mut out = 0;
    while rest != 0 {
        out |= 1u32 << perm[rest.trailing_zeros() as usize];
        rest &= rest - 1;
    }
    out
}

/// Move every set bit of an intersection mask.
#[inline]
pub fn permute_vertices(sym: usize, mask: u64) -> u64 {
    let perm = &VERTEX_PERM[sym];
    let mut rest = mask;
    let mut out = 0;
    while rest != 0 {
        out |= 1u64 << perm[rest.trailing_zeros() as usize];
        rest &= rest - 1;
    }
    out
}

/// Move every set bit of an edge mask.
#[inline]
pub fn permute_edges(sym: usize, mask: u128) -> u128 {
    let perm = &EDGE_PERM[sym];
    let mut rest = mask;
    let mut out = 0;
    while rest != 0 {
        out |= 1u128 << perm[rest.trailing_zeros() as usize];
        rest &= rest - 1;
    }
    out
}

/// The same move on the mirrored or rotated board.
///
/// Only settlements, cities, roads and the robber name a place. Everything else
/// — trades, resource picks, stealing from a seat — is returned unchanged.
///
/// # Panics
///
/// If a placing action's argument is outside the board, which no generated
/// action is.
#[inline]
pub fn permute_action(sym: usize, a: Action) -> Action {
    let arg = a.arg() as usize;
    let moved = match a.kind() {
        K_BUILD_SETTLEMENT | K_BUILD_CITY => VERTEX_PERM[sym][arg],
        K_BUILD_ROAD => EDGE_PERM[sym][arg],
        K_MOVE_ROBBER => HEX_PERM[sym][arg],
        _ => return a,
    };
    Action::new(a.kind(), moved)
}

/// Resources, number tokens and ports, all carried to their new places.
pub fn permute_board(sym: usize, board: &Board) -> Board {
    let mut resource = board.hex_resource;
    let mut number = board.hex_number;
    for (h, &to) in HEX_PERM[sym].iter().enumerate() {
        resource[to as usize] = board.hex_resource[h];
        number[to as usize] = board.hex_number[h];
    }
    let edges: [u8; N_PORTS] = board.port_edges.map(|e| EDGE_PERM[sym][e as usize]);
    Board::with_ports_at(resource, number, edges, board.port_kind)
}
