//! Static board topology: 19 hexes, 54 intersections, 72 edges.
//!
//! The standard board's *structure* never varies — only which resource and
//! number token lands on which hex. So everything structural is a table,
//! derived once at compile time by [`derive::build`] and validated by
//! [`derive::validate`] before the crate will even compile.

pub mod coords;
pub mod derive;

pub use derive::{N_EDGES, N_HEXES, N_INTERSECTIONS, NONE, Tables};

/// The one instance. Field access on it constant-folds, so the flat aliases
/// below are exactly as cheap as hand-written literals would have been.
pub const T: Tables = derive::build();

// The build breaks, not a test, if any of these fail.
const _: () = derive::validate(&T);

pub const HEX_INTERSECTIONS: [u64; N_HEXES] = T.hex_intersections;
pub const HEX_EDGES: [[u8; 6]; N_HEXES] = T.hex_edges;
pub const INTERSECTION_HEXES: [[u8; 3]; N_INTERSECTIONS] = T.intersection_hexes;
pub const INTERSECTION_HEX_COUNT: [u8; N_INTERSECTIONS] = T.intersection_hex_count;
pub const NEIGHBOR_MASK: [u64; N_INTERSECTIONS] = T.neighbor_mask;
pub const INTERSECTION_EDGES: [[u8; 3]; N_INTERSECTIONS] = T.intersection_edges;
pub const INTERSECTION_DEGREE: [u8; N_INTERSECTIONS] = T.intersection_degree;
pub const INTERSECTION_EDGE_MASK: [u128; N_INTERSECTIONS] = T.intersection_edge_mask;
pub const EDGE_ENDS: [(u8, u8); N_EDGES] = T.edge_ends;
pub const EDGE_END_MASK: [u64; N_EDGES] = T.edge_end_mask;
pub const EDGE_ADJACENT: [u128; N_EDGES] = T.edge_adjacent;
pub const BOUNDARY_EDGES: u128 = T.boundary_edges;
pub const HEX_COORDS: [(i8, i8); N_HEXES] = T.hex_coords;
pub const VERTEX_COORDS: [(i32, i32); N_INTERSECTIONS] = T.vertex_coords;

/// All 54 intersection bits set. Guards against stray high bits in a `u64`
/// intersection mask.
pub const MASK_54: u64 = (1u64 << N_INTERSECTIONS) - 1;
/// All 72 edge bits set.
pub const MASK_72: u128 = (1u128 << N_EDGES) - 1;
/// All 19 hex bits set.
pub const MASK_19: u32 = (1u32 << N_HEXES) - 1;

/// Intersections blocked for building once a settlement sits on `v`: `v`
/// itself plus its neighbours (the distance rule).
#[inline]
pub const fn block_mask(v: u8) -> u64 {
    NEIGHBOR_MASK[v as usize] | (1u64 << v)
}
