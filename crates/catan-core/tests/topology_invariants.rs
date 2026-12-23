//! Structural invariants that need traversal, and so cannot live in the
//! compile-time `validate` in `topology::derive`.
//!
//! The compile-time checks already cover counts, histograms, symmetry and
//! degree. What is left here is connectivity and the checks that verify the
//! derived graph really is *the Catan board* rather than merely a graph with
//! the right statistics.

use catan_core::topology::*;

fn bits_u64(m: u64) -> Vec<u8> {
    (0..64).filter(|i| m & (1u64 << i) != 0).collect()
}

fn bits_u128(m: u128) -> Vec<u8> {
    (0..128).filter(|i| m & (1u128 << i) != 0).collect()
}

#[test]
fn intersection_graph_is_connected() {
    let mut seen = 1u64;
    let mut frontier = vec![0u8];
    while let Some(v) = frontier.pop() {
        for n in bits_u64(NEIGHBOR_MASK[v as usize]) {
            if seen & (1u64 << n) == 0 {
                seen |= 1u64 << n;
                frontier.push(n);
            }
        }
    }
    assert_eq!(seen, MASK_54, "all 54 intersections must be reachable");
}

#[test]
fn edge_graph_is_connected() {
    let mut seen = 1u128;
    let mut frontier = vec![0u8];
    while let Some(e) = frontier.pop() {
        for n in bits_u128(edge_adjacent(e)) {
            if seen & (1u128 << n) == 0 {
                seen |= 1u128 << n;
                frontier.push(n);
            }
        }
    }
    assert_eq!(seen, MASK_72, "all 72 edges must be reachable");
}

#[test]
fn every_hex_is_a_six_cycle() {
    // A hex's 6 corners must induce exactly 6 edges, and within that induced
    // subgraph every corner must have degree 2. A graph with the right counts
    // but the wrong wiring fails here.
    for h in 0..N_HEXES {
        let corners = HEX_INTERSECTIONS[h];
        assert_eq!(corners.count_ones(), 6);

        let induced: Vec<usize> = (0..N_EDGES)
            .filter(|&e| {
                let (a, b) = EDGE_ENDS[e];
                corners & (1u64 << a) != 0 && corners & (1u64 << b) != 0
            })
            .collect();
        assert_eq!(induced.len(), 6, "hex {h} must induce exactly 6 edges");

        for v in bits_u64(corners) {
            let deg = induced
                .iter()
                .filter(|&&e| EDGE_ENDS[e].0 == v || EDGE_ENDS[e].1 == v)
                .count();
            assert_eq!(deg, 2, "corner {v} of hex {h} must have induced degree 2");
        }

        // And those 6 edges are exactly the 6 recorded sides.
        let mut sides = HEX_EDGES[h].to_vec();
        sides.sort_unstable();
        let mut induced_u8: Vec<u8> = induced.iter().map(|&e| e as u8).collect();
        induced_u8.sort_unstable();
        assert_eq!(sides, induced_u8, "HEX_EDGES must be the induced 6-cycle");
    }
}

#[test]
fn coastline_is_a_single_thirty_cycle() {
    let boundary = bits_u128(BOUNDARY_EDGES);
    assert_eq!(boundary.len(), 30);

    // Walk it. Every boundary vertex must have exactly two boundary edges, and
    // the walk must return to the start after exactly 30 steps — one cycle, not
    // two disjoint loops with the right total size.
    let is_boundary = |e: u8| BOUNDARY_EDGES & (1u128 << e) != 0;
    let start = boundary[0];
    let mut prev = start;
    let mut vertex = EDGE_ENDS[start as usize].1;
    let mut steps = 1;
    loop {
        let next = bits_u128(INTERSECTION_EDGE_MASK[vertex as usize])
            .into_iter()
            .find(|&e| e != prev && is_boundary(e))
            .expect("a boundary vertex has exactly two boundary edges");
        let (a, b) = EDGE_ENDS[next as usize];
        vertex = if a == vertex { b } else { a };
        prev = next;
        steps += 1;
        if next == start {
            break;
        }
        assert!(steps <= 30, "coastline walk did not close within 30 edges");
    }
    assert_eq!(steps, 31, "the coastline is one cycle of exactly 30 edges");
}

#[test]
fn rows_have_the_expected_shape() {
    let mut ys: Vec<i32> = VERTEX_COORDS.iter().map(|c| c.1).collect();
    ys.sort_unstable();
    ys.dedup();
    ys.reverse();
    let rows: Vec<usize> = ys
        .iter()
        .map(|&y| VERTEX_COORDS.iter().filter(|c| c.1 == y).count())
        .collect();
    assert_eq!(rows, vec![3, 4, 4, 5, 5, 6, 6, 5, 5, 4, 4, 3]);

    let hex_rows: Vec<usize> = (-2i8..=2)
        .map(|r| HEX_COORDS.iter().filter(|c| c.1 == r).count())
        .collect();
    assert_eq!(hex_rows, vec![3, 4, 5, 4, 3]);
}

#[test]
fn intersections_are_numbered_top_to_bottom_left_to_right() {
    for v in 1..N_INTERSECTIONS {
        let (px, py) = VERTEX_COORDS[v - 1];
        let (x, y) = VERTEX_COORDS[v];
        assert!(
            py > y || (py == y && px < x),
            "intersection {v} breaks the (-y, x) ordering"
        );
    }
}

#[test]
fn hexes_share_two_intersections_iff_axially_adjacent() {
    for (a, mask) in HEX_NEIGHBOR_MASK.iter().enumerate() {
        assert_eq!(mask & (1 << a), 0, "hex {a} is its own neighbour");
    }
    for a in 0..N_HEXES {
        for b in (a + 1)..N_HEXES {
            let shared = (HEX_INTERSECTIONS[a] & HEX_INTERSECTIONS[b]).count_ones();
            let (qa, ra) = HEX_COORDS[a];
            let (qb, rb) = HEX_COORDS[b];
            // Axial distance.
            let (dq, dr) = ((qb - qa) as i32, (rb - ra) as i32);
            let dist = (dq.abs() + dr.abs() + (dq + dr).abs()) / 2;
            let expect = if dist == 1 { 2 } else { 0 };
            assert_eq!(
                shared, expect,
                "hexes {a} and {b} at axial distance {dist} share {shared} corners"
            );
            assert_eq!(HEX_NEIGHBOR_MASK[a] & (1 << b) != 0, dist == 1, "{a} {b}");
            assert_eq!(HEX_NEIGHBOR_MASK[b] & (1 << a) != 0, dist == 1, "{b} {a}");
        }
    }
}

#[test]
fn intersection_edges_agree_with_edge_ends() {
    for v in 0..N_INTERSECTIONS {
        let listed: Vec<u8> = INTERSECTION_EDGES[v]
            .iter()
            .copied()
            .filter(|&e| e != NONE)
            .collect();
        let actual: Vec<u8> = (0..N_EDGES as u8)
            .filter(|&e| {
                let (a, b) = EDGE_ENDS[e as usize];
                a as usize == v || b as usize == v
            })
            .collect();
        assert_eq!(listed, actual, "INTERSECTION_EDGES[{v}]");
        assert_eq!(listed.len(), INTERSECTION_DEGREE[v] as usize);
        assert_eq!(
            bits_u128(INTERSECTION_EDGE_MASK[v]),
            actual,
            "INTERSECTION_EDGE_MASK[{v}]"
        );
    }
}

#[test]
fn intersection_hexes_agree_with_hex_intersections() {
    for v in 0..N_INTERSECTIONS {
        let listed: Vec<u8> = INTERSECTION_HEXES[v]
            .iter()
            .copied()
            .filter(|&h| h != NONE)
            .collect();
        let actual: Vec<u8> = (0..N_HEXES as u8)
            .filter(|&h| HEX_INTERSECTIONS[h as usize] & (1u64 << v) != 0)
            .collect();
        assert_eq!(listed, actual, "INTERSECTION_HEXES[{v}]");
        assert_eq!(listed.len(), INTERSECTION_HEX_COUNT[v] as usize);
    }
}

#[test]
fn eighteen_intersections_touch_exactly_one_hex() {
    // Stated as its own test because the design document claimed every
    // intersection touches 2 or 3 hexes. It does not, and writing the invariant
    // that way would have sent the tables in the wrong direction.
    let ones = INTERSECTION_HEX_COUNT.iter().filter(|&&c| c == 1).count();
    assert_eq!(ones, 18);
    // All of them are on the coast.
    for v in 0..N_INTERSECTIONS {
        if INTERSECTION_HEX_COUNT[v] == 1 {
            assert_eq!(
                INTERSECTION_DEGREE[v], 2,
                "a one-hex intersection is a coastal corner"
            );
        }
    }
}

#[test]
fn masks_stay_within_their_domains() {
    for m in HEX_INTERSECTIONS {
        assert_eq!(m & !MASK_54, 0);
    }
    for v in 0..N_INTERSECTIONS {
        assert_eq!(NEIGHBOR_MASK[v] & !MASK_54, 0);
        assert_eq!(INTERSECTION_EDGE_MASK[v] & !MASK_72, 0);
        assert_eq!(block_mask(v as u8) & !MASK_54, 0);
    }
    for (e, &ends) in EDGE_END_MASK.iter().enumerate() {
        assert_eq!(edge_adjacent(e as u8) & !MASK_72, 0);
        assert_eq!(ends & !MASK_54, 0);
    }
    assert_eq!(BOUNDARY_EDGES & !MASK_72, 0);
}

#[test]
fn block_mask_matches_the_distance_rule() {
    for v in 0..N_INTERSECTIONS as u8 {
        let m = block_mask(v);
        assert!(m & (1u64 << v) != 0);
        assert_eq!(
            m.count_ones(),
            INTERSECTION_DEGREE[v as usize] as u32 + 1,
            "a settlement blocks itself plus its neighbours"
        );
    }
}
