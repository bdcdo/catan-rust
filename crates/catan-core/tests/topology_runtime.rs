//! The topology derivation, run at run time.
//!
//! `topology::T` is `derive::build()` evaluated in const context and
//! `const _: () = derive::validate(&T)` checks it while the crate compiles. That
//! is the right place for both — a broken derivation should break the build, not
//! a test run. But it means neither function has ever executed as *code*: 449
//! lines of table construction and 115 lines of structural checking, reached only
//! by the const evaluator.
//!
//! `derive.rs`'s own doc comment already promised this file existed:
//!
//! > The same function also runs at runtime, so tests can call `build()`
//! > normally.
//!
//! Nothing did. So the two paths were never compared, and the assertion messages
//! the module keeps for "a debugger and real assertion messages" had never been
//! formatted by anything.
//!
//! What this adds beyond coverage: the const evaluator and the compiled code are
//! different interpreters of the same source. Asserting they agree, field by
//! field, is a real check on both.

use catan_core::topology::coords::{CORNER_OFFSETS, hex_center, hexes, vertex_before};
use catan_core::topology::derive::{self, Tables};
use catan_core::topology::*;

/// Every table, built at run time, equals the one baked in at compile time.
#[test]
fn the_runtime_derivation_matches_the_const_one() {
    let t = derive::build();

    assert_eq!(t.hex_intersections, HEX_INTERSECTIONS);
    assert_eq!(t.hex_edges, HEX_EDGES);
    assert_eq!(t.intersection_hexes, INTERSECTION_HEXES);
    assert_eq!(t.intersection_hex_count, INTERSECTION_HEX_COUNT);
    assert_eq!(t.neighbor_mask, NEIGHBOR_MASK);
    assert_eq!(t.intersection_edges, INTERSECTION_EDGES);
    assert_eq!(t.intersection_degree, INTERSECTION_DEGREE);
    assert_eq!(t.intersection_edge_mask, INTERSECTION_EDGE_MASK);
    assert_eq!(t.edge_ends, EDGE_ENDS);
    assert_eq!(t.edge_end_mask, EDGE_END_MASK);
    assert_eq!(t.boundary_edges, BOUNDARY_EDGES);
    assert_eq!(t.coastline, COASTLINE);
    assert_eq!(t.hex_coords, HEX_COORDS);
    assert_eq!(t.vertex_coords, VERTEX_COORDS);
}

/// `build()` is deterministic: two runtime calls agree.
///
/// Cheap, and it is the property that would break first if anything in there
/// ever came to depend on address or iteration order.
#[test]
fn the_derivation_is_deterministic() {
    let a = derive::build();
    let b = derive::build();
    assert_eq!(a.edge_ends, b.edge_ends);
    assert_eq!(a.vertex_coords, b.vertex_coords);
    assert_eq!(a.coastline, b.coastline);
}

/// The compile-time validator, run as code.
#[test]
fn the_validator_accepts_the_real_tables() {
    derive::validate(&derive::build());
    // And the two accessors it leans on.
    for e in 0..N_EDGES {
        assert_eq!(
            derive::edge_adjacent(&derive::build(), e),
            edge_adjacent(e as u8)
        );
    }
}

// ---------------------------------------------------------------------------
// The validator's rejection paths.
//
// `Tables` is `pub` with `pub` fields and is not `#[non_exhaustive]`, so a
// deliberately broken one can be built with functional update syntax. Without
// this, `validate`'s two `panic!` arms are the only branches in the module that
// no input can reach — and a validator whose rejection path has never run is a
// validator nobody has tested.
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "each hex has exactly 6 corners")]
fn a_hex_with_five_corners_is_rejected() {
    let mut hex_intersections = HEX_INTERSECTIONS;
    hex_intersections[0] &= hex_intersections[0] - 1; // drop one corner
    derive::validate(&Tables {
        hex_intersections,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "intersection touches 0 or >3 hexes")]
fn an_intersection_touching_no_hex_is_rejected() {
    let mut intersection_hex_count = INTERSECTION_HEX_COUNT;
    intersection_hex_count[0] = 0;
    derive::validate(&Tables {
        intersection_hex_count,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "18 intersections touch exactly one hex")]
fn the_hex_count_histogram_is_checked() {
    // A legal count, but the wrong one: this is the claim the design document
    // got backwards, so it gets its own rejection test rather than riding on the
    // 0-or-more-than-3 arm above.
    let mut intersection_hex_count = INTERSECTION_HEX_COUNT;
    let one = intersection_hex_count
        .iter_mut()
        .find(|c| **c == 1)
        .expect("18 intersections touch exactly one hex");
    *one = 2;
    derive::validate(&Tables {
        intersection_hex_count,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "intersection degree must be 2 or 3")]
fn an_intersection_of_degree_four_is_rejected() {
    // Degree, neighbours and incident edges all have to agree before the
    // histogram arm is reached, so all three move together.
    let mut intersection_degree = INTERSECTION_DEGREE;
    let mut neighbor_mask = NEIGHBOR_MASK;
    let mut intersection_edge_mask = INTERSECTION_EDGE_MASK;
    intersection_degree[0] = 4;
    neighbor_mask[0] = 0b1111;
    intersection_edge_mask[0] = 0b1111;
    derive::validate(&Tables {
        intersection_degree,
        neighbor_mask,
        intersection_edge_mask,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "degree must equal neighbour count")]
fn a_degree_that_disagrees_with_the_neighbours_is_rejected() {
    let mut intersection_degree = INTERSECTION_DEGREE;
    intersection_degree[0] = if intersection_degree[0] == 2 { 3 } else { 2 };
    derive::validate(&Tables {
        intersection_degree,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "neighbour relation must be symmetric")]
fn an_asymmetric_neighbour_relation_is_rejected() {
    let mut neighbor_mask = NEIGHBOR_MASK;
    // Add a one-way link from a vertex to one it does not neighbour, keeping the
    // popcount consistent with the degree by moving an existing bit rather than
    // adding one.
    let v = 0usize;
    let victim = neighbor_mask[v].trailing_zeros();
    let free = (0..N_INTERSECTIONS as u32)
        .find(|&w| w != v as u32 && neighbor_mask[v] & (1u64 << w) == 0)
        .expect("some vertex is not a neighbour of vertex 0");
    // Moving a bit rather than adding one keeps the popcount — and therefore the
    // degree checks earlier in `validate` — satisfied, so the symmetry check is
    // the one that fires.
    neighbor_mask[v] &= !(1u64 << victim);
    neighbor_mask[v] |= 1u64 << free;
    derive::validate(&Tables {
        neighbor_mask,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "edge endpoints must be stored as (min, max)")]
fn an_unsorted_edge_is_rejected() {
    let mut edge_ends = EDGE_ENDS;
    let (a, b) = edge_ends[0];
    edge_ends[0] = (b, a);
    derive::validate(&Tables {
        edge_ends,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "edge_end_mask must agree with edge_ends")]
fn an_edge_end_mask_that_drifted_is_rejected() {
    let mut edge_end_mask = EDGE_END_MASK;
    edge_end_mask[0] = 0;
    derive::validate(&Tables {
        edge_end_mask,
        ..derive::build()
    });
}

#[test]
#[should_panic(expected = "the coastline is 30 edges")]
fn a_coastline_of_the_wrong_length_is_rejected() {
    derive::validate(&Tables {
        boundary_edges: 0,
        ..derive::build()
    });
}

// ---------------------------------------------------------------------------
// coords.rs, which had no test of any kind: every one of its three functions is
// called only by `build()`, and `build()` only ran in const context.
// ---------------------------------------------------------------------------

#[test]
fn hex_centers_are_the_documented_lattice() {
    // "A hex center sits at (2q + r, -3r)."
    for &(q, r) in hexes().iter() {
        assert_eq!(
            hex_center(q, r),
            (2 * q as i32 + r as i32, -3 * r as i32),
            "hex ({q},{r})"
        );
    }
    assert_eq!(hex_center(0, 0), (0, 0), "the centre hex is the origin");
    assert_eq!(hex_center(2, -2), (2, 6));
    assert_eq!(hex_center(-2, 2), (-2, -6));
}

#[test]
fn the_nineteen_hexes_are_the_radius_two_hexagon() {
    let hs = hexes();
    assert_eq!(hs.len(), 19);
    assert_eq!(hs, HEX_COORDS);

    // The defining predicate, checked independently of how `hexes` walks them.
    for &(q, r) in hs.iter() {
        assert!(
            q.abs() <= 2 && r.abs() <= 2 && (q + r).abs() <= 2,
            "hex ({q},{r}) is outside the radius-2 hexagon"
        );
    }
    // Rows of 3, 4, 5, 4, 3, top row first. The `lo`/`hi` clamps in `hexes` are
    // what produce this, and each clamp has to go both ways across the five rows.
    let mut rows = [0usize; 5];
    for &(_, r) in hs.iter() {
        rows[(r + 2) as usize] += 1;
    }
    assert_eq!(rows, [3, 4, 5, 4, 3]);

    // And nothing inside the hexagon is missing.
    let mut count = 0;
    for q in -2i8..=2 {
        for r in -2i8..=2 {
            if (q + r).abs() <= 2 {
                assert!(hs.contains(&(q, r)), "hex ({q},{r}) is missing");
                count += 1;
            }
        }
    }
    assert_eq!(count, 19);
}

#[test]
fn vertex_ordering_is_top_row_first_then_left_to_right() {
    // Both sides of the `||`, and both sides of the `&&` inside it.
    assert!(vertex_before((0, 5), (0, 4)), "higher y comes first");
    assert!(!vertex_before((0, 4), (0, 5)));
    assert!(vertex_before((0, 4), (1, 4)), "same row, smaller x first");
    assert!(!vertex_before((1, 4), (0, 4)));
    assert!(!vertex_before((0, 4), (0, 4)), "not before itself");

    // The ordering the table is actually built with.
    for w in VERTEX_COORDS.windows(2) {
        assert!(
            vertex_before(w[0], w[1]),
            "vertex coords are not in the documented order: {:?} then {:?}",
            w[0],
            w[1]
        );
    }
}

#[test]
fn corner_offsets_walk_the_hex_once() {
    // Consecutive offsets are the two ends of one hex side, which is the property
    // edge enumeration rests on: each must be a unit step of the vertex lattice.
    assert_eq!(CORNER_OFFSETS.len(), 6);
    for c in 0..6 {
        let (x0, y0) = CORNER_OFFSETS[c];
        let (x1, y1) = CORNER_OFFSETS[(c + 1) % 6];
        let (dx, dy) = ((x1 - x0).abs(), (y1 - y0).abs());
        assert!(
            (dx, dy) == (1, 1) || (dx, dy) == (0, 2),
            "offsets {c} and {} are not a hex side apart: {:?}",
            (c + 1) % 6,
            (dx, dy)
        );
    }
    // The six offsets sum to zero: the corners are symmetric about the centre.
    let sum = CORNER_OFFSETS
        .iter()
        .fold((0, 0), |(x, y), &(dx, dy)| (x + dx, y + dy));
    assert_eq!(sum, (0, 0));
}
