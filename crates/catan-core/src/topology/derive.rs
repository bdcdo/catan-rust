//! Derivation of every structural table from the coordinate scheme.
//!
//! This is the single source of truth for board topology. It is a `const fn`,
//! so the tables are baked into `.rodata` exactly as if they had been written
//! out by hand, and any violated invariant is a **compile error** rather than a
//! test failure.
//!
//! Writing the ~600 numbers by hand was the alternative, and it is the worse
//! one: a transcription typo there produces a board that *plays* and is subtly
//! wrong, contaminating every downstream test. A `build.rs` would work but
//! creates two sources of truth; a `LazyLock` would put an atomic load and a
//! branch on every table access on the hot path and would block constant
//! folding.
//!
//! The same function also runs at runtime, so tests can call `build()` normally
//! and get real assertion messages and a debugger.

use super::coords::{CORNER_OFFSETS, hex_center, hexes, vertex_before};

pub const N_HEXES: usize = 19;
pub const N_INTERSECTIONS: usize = 54;
pub const N_EDGES: usize = 72;
pub const N_COASTAL: usize = 30;
pub const N_PORTS: usize = 9;

/// Sentinel for an absent entry in the fixed-width adjacency arrays.
pub const NONE: u8 = 255;

/// Edges sharing an endpoint with `e`, excluding `e` itself.
///
/// Derived rather than stored: it is one OR away from `intersection_edge_mask`,
/// and storing it would put 1152 bytes of the same fact in a second place. It
/// constant-folds at every call site just as an array lookup would.
pub const fn edge_adjacent(t: &Tables, e: usize) -> u128 {
    let (a, b) = t.edge_ends[e];
    (t.intersection_edge_mask[a as usize] | t.intersection_edge_mask[b as usize]) & !(1u128 << e)
}

/// Every structural table for the standard board. Nothing here depends on which
/// resource or number token lands where; that is [`crate::board::Board`].
pub struct Tables {
    /// Bitmask of the 6 intersections of each hex.
    pub hex_intersections: [u64; N_HEXES],
    /// Edge id of each hex side, indexed by side (see [`CORNER_OFFSETS`]).
    pub hex_edges: [[u8; 6]; N_HEXES],
    /// The 1..=3 hexes touching each intersection, ascending, `NONE`-padded.
    pub intersection_hexes: [[u8; 3]; N_INTERSECTIONS],
    /// How many hexes touch each intersection. **18 intersections touch
    /// exactly one hex** — the common claim that it is always 2 or 3 is wrong.
    pub intersection_hex_count: [u8; N_INTERSECTIONS],
    /// Adjacent intersections. This is the distance rule: a settlement at `v`
    /// blocks `NEIGHBOR_MASK[v] | bit(v)`.
    pub neighbor_mask: [u64; N_INTERSECTIONS],
    /// The 2..=3 edges at each intersection, ascending, `NONE`-padded.
    pub intersection_edges: [[u8; 3]; N_INTERSECTIONS],
    pub intersection_degree: [u8; N_INTERSECTIONS],
    /// Same as `intersection_edges` as a bitmask. The workhorse of the road
    /// frontier recompute and of the longest-road DFS.
    pub intersection_edge_mask: [u128; N_INTERSECTIONS],
    /// Endpoints of each edge, `(min, max)`, sorted lexicographically.
    pub edge_ends: [(u8, u8); N_EDGES],
    /// `bit(a) | bit(b)` — keeps each player's `road_ends` incremental with a
    /// single OR per road built.
    pub edge_end_mask: [u64; N_EDGES],
    /// The 30 coastal edges (those belonging to exactly one hex).
    pub boundary_edges: u128,
    /// The same 30 edges in walk order around the coastline, starting from the
    /// lowest-numbered boundary edge. Ports are placed by position in this
    /// sequence, which is far more legible than raw edge ids.
    pub coastline: [u8; N_COASTAL],
    /// Axial coordinates of each hex, for diagnostics and port transcription.
    pub hex_coords: [(i8, i8); N_HEXES],
    /// Integer coordinates of each intersection, for diagnostics.
    pub vertex_coords: [(i32, i32); N_INTERSECTIONS],
}

const fn vertex_id(uniq: &[(i32, i32); N_INTERSECTIONS], p: (i32, i32)) -> u8 {
    let mut j = 0;
    while j < N_INTERSECTIONS {
        if uniq[j].0 == p.0 && uniq[j].1 == p.1 {
            return j as u8;
        }
        j += 1;
    }
    panic!("corner coordinate is not one of the 54 intersections");
}

const fn edge_id(ends: &[(u8, u8); N_EDGES], a: u8, b: u8) -> u8 {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    let mut j = 0;
    while j < N_EDGES {
        if ends[j].0 == a && ends[j].1 == b {
            return j as u8;
        }
        j += 1;
    }
    panic!("vertex pair is not one of the 72 edges");
}

pub const fn build() -> Tables {
    let hex_coords = hexes();

    // ---- every hex corner, in hex-major order -----------------------------
    let mut raw = [(0i32, 0i32); N_HEXES * 6];
    let mut h = 0;
    while h < N_HEXES {
        let (cx, cy) = hex_center(hex_coords[h].0, hex_coords[h].1);
        let mut c = 0;
        while c < 6 {
            raw[h * 6 + c] = (cx + CORNER_OFFSETS[c].0, cy + CORNER_OFFSETS[c].1);
            c += 1;
        }
        h += 1;
    }

    // ---- dedupe to 54 vertices, then sort into canonical order -------------
    let mut uniq = [(0i32, 0i32); N_INTERSECTIONS];
    let mut m = 0usize;
    let mut i = 0;
    while i < N_HEXES * 6 {
        let p = raw[i];
        let mut seen = false;
        let mut j = 0;
        while j < m {
            if uniq[j].0 == p.0 && uniq[j].1 == p.1 {
                seen = true;
                break;
            }
            j += 1;
        }
        if !seen {
            assert!(m < N_INTERSECTIONS, "more than 54 distinct intersections");
            uniq[m] = p;
            m += 1;
        }
        i += 1;
    }
    assert!(
        m == N_INTERSECTIONS,
        "board must have exactly 54 intersections"
    );

    // Selection sort rather than insertion sort. Both are O(n^2) over 54 elements
    // in const context and produce the same array; the difference is that the
    // insertion sort's inner guard was `j > 0 && vertex_before(..)`, and `j > 0`
    // could never be false — hex 0's first corner happens to be the global
    // minimum, so nothing is ever inserted ahead of position 0. A loop condition
    // no input can falsify is a branch no test can reach.
    let mut i = 0;
    while i < N_INTERSECTIONS {
        let mut best = i;
        let mut j = i + 1;
        while j < N_INTERSECTIONS {
            if vertex_before(uniq[j], uniq[best]) {
                best = j;
            }
            j += 1;
        }
        let swap = uniq[i];
        uniq[i] = uniq[best];
        uniq[best] = swap;
        i += 1;
    }

    // ---- hex -> intersections, intersection -> hexes -----------------------
    let mut hex_intersections = [0u64; N_HEXES];
    let mut intersection_hexes = [[NONE; 3]; N_INTERSECTIONS];
    let mut intersection_hex_count = [0u8; N_INTERSECTIONS];
    let mut h = 0;
    while h < N_HEXES {
        let mut c = 0;
        while c < 6 {
            let v = vertex_id(&uniq, raw[h * 6 + c]) as usize;
            hex_intersections[h] |= 1u64 << v;
            let n = intersection_hex_count[v] as usize;
            assert!(n < 3, "an intersection cannot touch more than 3 hexes");
            intersection_hexes[v][n] = h as u8;
            intersection_hex_count[v] = (n + 1) as u8;
            c += 1;
        }
        h += 1;
    }

    // ---- edges: dedupe the 114 hex sides down to 72, then sort -------------
    let mut edge_ends = [(0u8, 0u8); N_EDGES];
    let mut k = 0usize;
    let mut h = 0;
    while h < N_HEXES {
        let mut c = 0;
        while c < 6 {
            let a = vertex_id(&uniq, raw[h * 6 + c]);
            let b = vertex_id(&uniq, raw[h * 6 + (c + 1) % 6]);
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            let mut seen = false;
            let mut j = 0;
            while j < k {
                if edge_ends[j].0 == a && edge_ends[j].1 == b {
                    seen = true;
                    break;
                }
                j += 1;
            }
            if !seen {
                assert!(k < N_EDGES, "more than 72 distinct edges");
                edge_ends[k] = (a, b);
                k += 1;
            }
            c += 1;
        }
        h += 1;
    }
    assert!(k == N_EDGES, "board must have exactly 72 edges");

    let mut i = 1;
    while i < N_EDGES {
        let key = edge_ends[i];
        let mut j = i;
        while j > 0
            && (key.0 < edge_ends[j - 1].0
                || (key.0 == edge_ends[j - 1].0 && key.1 < edge_ends[j - 1].1))
        {
            edge_ends[j] = edge_ends[j - 1];
            j -= 1;
        }
        edge_ends[j] = key;
        i += 1;
    }

    // ---- hex sides, and the coastal edges ----------------------------------
    let mut hex_edges = [[NONE; 6]; N_HEXES];
    let mut edge_hex_count = [0u8; N_EDGES];
    let mut h = 0;
    while h < N_HEXES {
        let mut c = 0;
        while c < 6 {
            let a = vertex_id(&uniq, raw[h * 6 + c]);
            let b = vertex_id(&uniq, raw[h * 6 + (c + 1) % 6]);
            let e = edge_id(&edge_ends, a, b);
            hex_edges[h][c] = e;
            edge_hex_count[e as usize] += 1;
            c += 1;
        }
        h += 1;
    }

    let mut boundary_edges = 0u128;
    let mut e = 0;
    while e < N_EDGES {
        // Two assertions rather than `== 1 || == 2`: a disjunction only ever
        // evaluates its right half when the left one fails, so the right half's
        // false case is unreachable by construction. Split, each is a plain
        // comparison, and a failure names which bound went.
        assert!(
            edge_hex_count[e] != 0,
            "every edge borders at least one hex"
        );
        assert!(
            edge_hex_count[e] <= 2,
            "no edge borders more than two hexes"
        );
        if edge_hex_count[e] == 1 {
            boundary_edges |= 1u128 << e;
        }
        e += 1;
    }

    // ---- everything else is derived from edge_ends -------------------------
    let mut edge_end_mask = [0u64; N_EDGES];
    let mut neighbor_mask = [0u64; N_INTERSECTIONS];
    let mut intersection_edges = [[NONE; 3]; N_INTERSECTIONS];
    let mut intersection_degree = [0u8; N_INTERSECTIONS];
    let mut intersection_edge_mask = [0u128; N_INTERSECTIONS];

    let mut e = 0;
    while e < N_EDGES {
        let (a, b) = edge_ends[e];
        edge_end_mask[e] = (1u64 << a) | (1u64 << b);
        neighbor_mask[a as usize] |= 1u64 << b;
        neighbor_mask[b as usize] |= 1u64 << a;

        let mut side = 0;
        while side < 2 {
            let v = if side == 0 { a as usize } else { b as usize };
            let d = intersection_degree[v] as usize;
            assert!(d < 3, "an intersection cannot have more than 3 edges");
            intersection_edges[v][d] = e as u8;
            intersection_degree[v] = (d + 1) as u8;
            intersection_edge_mask[v] |= 1u128 << e;
            side += 1;
        }
        e += 1;
    }

    // ---- walk the coastline ------------------------------------------------
    // Deterministic start: the lowest-numbered boundary edge, walking toward
    // its higher-numbered endpoint. Nothing depends on which way round this
    // goes, only that it is fixed.
    // `trailing_zeros` rather than a scan: edge 0 is a boundary edge on this
    // board, so the scan's body was a line no input could execute.
    let start = boundary_edges.trailing_zeros() as usize;
    let mut coastline = [NONE; N_COASTAL];
    coastline[0] = start as u8;
    let mut prev = start as u8;
    let mut v = edge_ends[start].1;
    let mut i = 1;
    while i < N_COASTAL {
        let mut next = NONE;
        // Scans all three slots rather than breaking on the first match. The
        // break meant the loop always exited early, so `c < 3` was never false
        // and `cand != NONE` never saw the `NONE` padding of a degree-2 vertex —
        // two branches nothing could reach. `next == NONE` keeps it first-match.
        let mut c = 0;
        while c < 3 {
            let cand = intersection_edges[v as usize][c];
            // `cand != NONE` leads, not `next == NONE`: a conjunction stops at its
            // first false operand, so putting the already-found test first meant
            // the `NONE` padding of a degree-2 vertex was never examined once a
            // match had been made.
            if cand != NONE && next == NONE && cand != prev && boundary_edges & (1u128 << cand) != 0
            {
                next = cand;
            }
            c += 1;
        }
        assert!(next != NONE, "a coastal vertex has two coastal edges");
        coastline[i] = next;
        let (a, b) = edge_ends[next as usize];
        v = if a == v { b } else { a };
        prev = next;
        i += 1;
    }
    // The walk must close: after 30 edges we are back at the start's other end.
    assert!(
        v == edge_ends[start].0,
        "the coastline must be a single closed cycle of 30 edges"
    );

    Tables {
        hex_intersections,
        hex_edges,
        intersection_hexes,
        intersection_hex_count,
        neighbor_mask,
        intersection_edges,
        intersection_degree,
        intersection_edge_mask,
        edge_ends,
        edge_end_mask,
        boundary_edges,
        coastline,
        hex_coords,
        vertex_coords: uniq,
    }
}

/// Structural invariants cheap enough to check at compile time. Invoked as
/// `const _: () = validate(&T);` so a broken derivation breaks the *build*.
pub const fn validate(t: &Tables) {
    // Hex incidences: 19 hexes x 6 corners = 114.
    let mut total = 0u32;
    let mut h = 0;
    while h < N_HEXES {
        assert!(
            t.hex_intersections[h].count_ones() == 6,
            "each hex has exactly 6 corners"
        );
        total += 6;
        h += 1;
    }
    assert!(total == 114);

    // The histogram that the design doc got wrong: 18 intersections touch one
    // hex, 12 touch two, 24 touch three. 18 + 24 + 72 = 114.
    let (mut one, mut two, mut three) = (0u32, 0u32, 0u32);
    let mut v = 0;
    while v < N_INTERSECTIONS {
        match t.intersection_hex_count[v] {
            1 => one += 1,
            2 => two += 1,
            3 => three += 1,
            _ => panic!("intersection touches 0 or >3 hexes"),
        }
        v += 1;
    }
    assert!(one == 18, "18 intersections touch exactly one hex");
    assert!(two == 12);
    assert!(three == 24);
    assert!(one + two * 2 + three * 3 == 114);

    // Degree histogram: 18 of degree 2, 36 of degree 3; sum = 2 * 72.
    let (mut d2, mut d3, mut dsum) = (0u32, 0u32, 0u32);
    let mut v = 0;
    while v < N_INTERSECTIONS {
        let d = t.intersection_degree[v] as u32;
        assert!(
            d == t.neighbor_mask[v].count_ones(),
            "degree must equal neighbour count"
        );
        assert!(
            d == t.intersection_edge_mask[v].count_ones(),
            "degree must equal incident-edge count"
        );
        match d {
            2 => d2 += 1,
            3 => d3 += 1,
            _ => panic!("intersection degree must be 2 or 3"),
        }
        dsum += d;
        v += 1;
    }
    assert!(d2 == 18);
    assert!(d3 == 36);
    assert!(dsum == 2 * N_EDGES as u32);

    // Adjacency is symmetric.
    let mut a = 0;
    while a < N_INTERSECTIONS {
        let mut b = 0;
        while b < N_INTERSECTIONS {
            let ab = t.neighbor_mask[a] & (1u64 << b) != 0;
            let ba = t.neighbor_mask[b] & (1u64 << a) != 0;
            assert!(ab == ba, "neighbour relation must be symmetric");
            b += 1;
        }
        a += 1;
    }

    // Edges are canonically oriented and strictly sorted, hence duplicate-free.
    let mut e = 0;
    while e < N_EDGES {
        let (a, b) = t.edge_ends[e];
        assert!(a < b, "edge endpoints must be stored as (min, max)");
        assert!(
            t.edge_end_mask[e] == (1u64 << a) | (1u64 << b),
            "edge_end_mask must agree with edge_ends"
        );
        assert!(
            edge_adjacent(t, e) & (1u128 << e) == 0,
            "an edge is not adjacent to itself"
        );
        let expect =
            t.intersection_degree[a as usize] as u32 + t.intersection_degree[b as usize] as u32 - 2;
        assert!(
            edge_adjacent(t, e).count_ones() == expect,
            "adjacent edge count must be deg(a) + deg(b) - 2"
        );
        if e > 0 {
            let p = t.edge_ends[e - 1];
            // Packed into one key rather than `p.0 < a || (p.0 == a && p.1 < b)`:
            // the short-circuit form is three branches whose outcomes are not all
            // reachable, and `(min, max)` compared as a single u16 *is* the
            // lexicographic order being asserted.
            let prev_key = ((p.0 as u16) << 8) | p.1 as u16;
            let this_key = ((a as u16) << 8) | b as u16;
            assert!(prev_key < this_key, "edges must be strictly sorted");
        }
        e += 1;
    }

    // Edge adjacency is symmetric.
    let mut a = 0;
    while a < N_EDGES {
        let mut b = 0;
        while b < N_EDGES {
            let ab = edge_adjacent(t, a) & (1u128 << b) != 0;
            let ba = edge_adjacent(t, b) & (1u128 << a) != 0;
            assert!(ab == ba, "edge adjacency must be symmetric");
            b += 1;
        }
        a += 1;
    }

    assert!(
        t.boundary_edges.count_ones() == 30,
        "the coastline is 30 edges"
    );
}

// The two lookups below are private, take a table as an argument, and diverge on
// input the real board cannot produce. `tests/topology_runtime.rs` covers
// everything reachable through the public surface; these two rejection paths are
// only reachable from inside the module, so they are tested from inside it.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lookups_find_what_is_there() {
        let t = build();
        // Every corner coordinate resolves to its own index, and every edge to
        // its own id — the identity that makes `build`'s two passes agree.
        let mut v = 0;
        while v < N_INTERSECTIONS {
            assert_eq!(vertex_id(&t.vertex_coords, t.vertex_coords[v]), v as u8);
            v += 1;
        }
        let mut e = 0;
        while e < N_EDGES {
            let (a, b) = t.edge_ends[e];
            assert_eq!(edge_id(&t.edge_ends, a, b), e as u8);
            // And the reversed pair, since `edge_id` canonicalises.
            assert_eq!(edge_id(&t.edge_ends, b, a), e as u8);
            e += 1;
        }
    }

    #[test]
    #[should_panic(expected = "corner coordinate is not one of the 54 intersections")]
    fn a_coordinate_off_the_board_has_no_vertex() {
        let t = build();
        vertex_id(&t.vertex_coords, (1_000, 1_000));
    }

    #[test]
    #[should_panic(expected = "vertex pair is not one of the 72 edges")]
    fn two_vertices_that_are_not_adjacent_have_no_edge() {
        let t = build();
        // Vertex 0 is a corner of the top-left hex; 53 is at the opposite end of
        // the board, so no edge joins them.
        edge_id(&t.edge_ends, 0, 53);
    }
}
