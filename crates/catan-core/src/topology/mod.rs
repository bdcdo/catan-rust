//! Static board topology: 19 hexes, 54 intersections, 72 edges.
//!
//! The standard board's *structure* never varies — only which resource and
//! number token lands on which hex. So everything structural is a table,
//! derived once at compile time by [`derive::build`] and validated by
//! [`derive::validate`] before the crate will even compile.

pub mod coords;
pub mod derive;
pub mod symmetry;

pub use derive::{N_COASTAL, N_EDGES, N_HEXES, N_INTERSECTIONS, N_PORTS, NONE, Tables};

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
pub const BOUNDARY_EDGES: u128 = T.boundary_edges;

/// Hexes sharing a side with each hex, i.e. exactly two corners.
pub const HEX_NEIGHBOR_MASK: [u32; N_HEXES] = {
    let mut out = [0u32; N_HEXES];
    let mut a = 0;
    while a < N_HEXES {
        let mut b = 0;
        while b < N_HEXES {
            if (HEX_INTERSECTIONS[a] & HEX_INTERSECTIONS[b]).count_ones() == 2 {
                out[a] |= 1 << b;
            }
            b += 1;
        }
        a += 1;
    }
    out
};

/// Edges sharing an endpoint with `e`, excluding `e` itself. See
/// [`derive::edge_adjacent`] for why this is a `const fn` and not a table.
#[inline]
pub const fn edge_adjacent(e: u8) -> u128 {
    derive::edge_adjacent(&T, e as usize)
}
pub const COASTLINE: [u8; N_COASTAL] = T.coastline;

/// Where the 9 ports sit along the 30-edge coastline.
///
/// Both layouts space them alike: six gaps of two free edges and three gaps of
/// three, the repeating `2, 2, 3` pattern. A gap of at least two guarantees no
/// two ports share an intersection, which is the property the rules actually
/// depend on. They differ in where on the coast that ring starts, and no
/// symmetry of the board turns one into the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PortLayout {
    /// The classic board's harbor positions, the ones other Catan engines use.
    #[default]
    Classic,
    /// The classic ring moved three edges forward along [`COASTLINE`]: the same
    /// spacing against different hexes. `catan-core` dealt only this one before
    /// the classic layout existed.
    Shifted,
}

impl PortLayout {
    pub const ALL: [PortLayout; 2] = [PortLayout::Classic, PortLayout::Shifted];

    /// The name [`FromStr`](core::str::FromStr) reads.
    pub const fn name(self) -> &'static str {
        match self {
            PortLayout::Classic => "classic",
            PortLayout::Shifted => "shifted",
        }
    }

    /// Edge ids carrying a port, in coastline order.
    pub const fn edges(self) -> [u8; N_PORTS] {
        let at: [usize; N_PORTS] = match self {
            PortLayout::Classic => [0, 3, 7, 10, 13, 17, 20, 23, 27],
            PortLayout::Shifted => [0, 3, 6, 10, 13, 16, 20, 23, 26],
        };
        let mut out = [NONE; N_PORTS];
        let mut i = 0;
        while i < N_PORTS {
            out[i] = COASTLINE[at[i]];
            i += 1;
        }
        out
    }
}

impl core::str::FromStr for PortLayout {
    type Err = String;

    fn from_str(s: &str) -> Result<PortLayout, String> {
        PortLayout::ALL
            .into_iter()
            .find(|layout| layout.name() == s)
            .ok_or_else(|| format!("ports must be classic or shifted, not {s:?}"))
    }
}

const _: () = {
    // The coastline is a permutation of the boundary edges.
    let mut seen = 0u128;
    let mut i = 0;
    while i < N_COASTAL {
        let e = COASTLINE[i];
        assert!(
            BOUNDARY_EDGES & (1u128 << e) != 0,
            "coastline leaves the coast"
        );
        assert!(seen & (1u128 << e) == 0, "coastline repeats an edge");
        seen |= 1u128 << e;
        i += 1;
    }
    assert!(seen == BOUNDARY_EDGES);

    // Consecutive coastline edges share an intersection.
    let mut i = 0;
    while i < N_COASTAL {
        let a = COASTLINE[i];
        let b = COASTLINE[(i + 1) % N_COASTAL];
        assert!(
            EDGE_END_MASK[a as usize] & EDGE_END_MASK[b as usize] != 0,
            "coastline walk is not contiguous"
        );
        i += 1;
    }

    // No two ports share an intersection. This is the invariant that matters:
    // a settlement can only ever grant one port per corner it sits on.
    let mut l = 0;
    while l < PortLayout::ALL.len() {
        let edges = PortLayout::ALL[l].edges();
        let mut used = 0u64;
        let mut i = 0;
        while i < N_PORTS {
            let m = EDGE_END_MASK[edges[i] as usize];
            assert!(m.count_ones() == 2);
            assert!(used & m == 0, "two ports share an intersection");
            used |= m;
            i += 1;
        }
        assert!(used.count_ones() == 18, "9 ports touch 18 distinct corners");
        l += 1;
    }
};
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
