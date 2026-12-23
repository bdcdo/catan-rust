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

pub(super) const fn vertex_id(uniq: &[(i32, i32); N_INTERSECTIONS], p: (i32, i32)) -> u8 {
    let mut j = 0;
    while j < N_INTERSECTIONS {
        if uniq[j].0 == p.0 && uniq[j].1 == p.1 {
            return j as u8;
        }
        j += 1;
    }
    panic!("corner coordinate is not one of the 54 intersections");
}

pub(super) const fn edge_id(ends: &[(u8, u8); N_EDGES], a: u8, b: u8) -> u8 {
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

    let mut i = 1;
    while i < N_INTERSECTIONS {
        let key = uniq[i];
        let mut j = i;
        while j > 0 && vertex_before(key, uniq[j - 1]) {
            uniq[j] = uniq[j - 1];
            j -= 1;
        }
        uniq[j] = key;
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
        assert!(
            edge_hex_count[e] == 1 || edge_hex_count[e] == 2,
            "every edge borders one or two hexes"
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
    let mut start = 0usize;
    while boundary_edges & (1u128 << start) == 0 {
        start += 1;
    }
    let mut coastline = [NONE; N_COASTAL];
    coastline[0] = start as u8;
    let mut prev = start as u8;
    let mut v = edge_ends[start].1;
    let mut i = 1;
    while i < N_COASTAL {
        let mut next = NONE;
        let mut c = 0;
        while c < 3 {
            let cand = intersection_edges[v as usize][c];
            if cand != NONE && cand != prev && boundary_edges & (1u128 << cand) != 0 {
                next = cand;
                break;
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
            assert!(
                p.0 < a || (p.0 == a && p.1 < b),
                "edges must be strictly sorted"
            );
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
