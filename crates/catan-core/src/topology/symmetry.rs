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
//! **The port frame is less symmetric than the board.** The nine positions of a
//! [`PortLayout`](super::PortLayout) only repeat every 120°. Six symmetries keep
//! the classic ring, three of them mirrors; only the three rotations keep the
//! shifted one. The others move ports to coastal edges the layout never uses.
//! [`permute_board`] carries the positions along, which keeps the permuted game
//! exactly equivalent, but the result is not a board that the [`Board`]
//! constructors could have built.

use super::coords::hex_center;
use super::derive::{edge_id, vertex_id};
use super::{COASTLINE, N_EDGES, N_HEXES, N_INTERSECTIONS, N_PORTS, T};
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

/// `INV_PERM[sym]` undoes `sym`: a rotation turns back the rest of the way, and
/// a mirror undoes itself.
pub const INV_PERM: [usize; N_SYMMETRIES] = [0, 5, 4, 3, 2, 1, 6, 7, 8, 9, 10, 11];

fn permute_bits(perm: &[u8], mask: u128) -> u128 {
    let mut rest = mask;
    let mut out = 0;
    while rest != 0 {
        out |= 1u128 << perm[rest.trailing_zeros() as usize];
        rest &= rest - 1;
    }
    out
}

/// Move every set bit of a hex mask.
#[inline]
pub fn permute_hexes(sym: usize, mask: u32) -> u32 {
    permute_bits(&HEX_PERM[sym], mask.into()) as u32
}

/// Move every set bit of an intersection mask.
#[inline]
pub fn permute_vertices(sym: usize, mask: u64) -> u64 {
    permute_bits(&VERTEX_PERM[sym], mask.into()) as u64
}

/// Move every set bit of an edge mask.
#[inline]
pub fn permute_edges(sym: usize, mask: u128) -> u128 {
    permute_bits(&EDGE_PERM[sym], mask)
}

/// The same move on the mirrored or rotated board.
///
/// Only settlements, cities, roads and the robber name a place. Everything else
/// — trades, resource picks, stealing from a seat — is returned unchanged.
///
/// # Panics
///
/// For a placing action, if `sym` is not below [`N_SYMMETRIES`] or the argument
/// is outside the board, which no generated action is.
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
    // A mirrored frame runs the other way round the coast, so put the ports
    // back in coastline order.
    let mut ports: [(u8, u8); N_PORTS] = core::array::from_fn(|p| {
        let edge = EDGE_PERM[sym][board.port_edges[p] as usize];
        (edge, board.port_kind[p])
    });
    ports.sort_unstable_by_key(|&(e, _)| COASTLINE.iter().position(|&c| c == e));
    Board {
        port_edges: ports.map(|(e, _)| e),
        port_kind: ports.map(|(_, kind)| kind),
        port_masks: board.port_masks.map(|m| permute_vertices(sym, m)),
        ..Board::new(resource, number, board.port_kind)
    }
}
