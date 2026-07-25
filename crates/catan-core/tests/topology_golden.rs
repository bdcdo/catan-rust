//! Frozen snapshot of the canonical board numbering.
//!
//! Everything else in the engine — golden positions, port transcription, the
//! Catanatron mapping at M3 — is written against *these specific ids*. If
//! anyone edits `topology/coords.rs` and the numbering silently shifts, all of
//! that breaks at once and in confusing ways. This test fails first, and says
//! exactly what happened.
//!
//! Generated once by `cargo run -p catan-cli -- dump topology`. This is the one
//! place where hand-written table literals belong.

use catan_core::topology::*;

#[rustfmt::skip]
const GOLDEN_HEX_INTERSECTIONS: [u64; 19] = [
    0x0000000000001199, // hex  0 at ( 0,-2)
    0x0000000000002332, // hex  1 at ( 1,-2)
    0x0000000000004664, // hex  2 at ( 2,-2)
    0x0000000000431880, // hex  3 at (-1,-1)
    0x0000000000863100, // hex  4 at ( 0,-1)
    0x00000000010c6200, // hex  5 at ( 1,-1)
    0x000000000218c400, // hex  6 at ( 2,-1)
    0x0000000218610000, // hex  7 at (-2, 0)
    0x0000000430c20000, // hex  8 at (-1, 0)
    0x0000000861840000, // hex  9 at ( 0, 0)
    0x00000010c3080000, // hex 10 at ( 1, 0)
    0x0000002186100000, // hex 11 at ( 2, 0)
    0x000008c610000000, // hex 12 at (-2, 1)
    0x0000118c20000000, // hex 13 at (-1, 1)
    0x0000231840000000, // hex 14 at ( 0, 1)
    0x0000463080000000, // hex 15 at ( 1, 1)
    0x0009988000000000, // hex 16 at (-2, 2)
    0x0013310000000000, // hex 17 at (-1, 2)
    0x0026620000000000, // hex 18 at ( 0, 2)
];

#[rustfmt::skip]
const GOLDEN_EDGE_ENDS: [(u8, u8); 72] = [
    ( 0,  3), ( 0,  4), ( 1,  4), ( 1,  5), ( 2,  5), ( 2,  6),
    ( 3,  7), ( 4,  8), ( 5,  9), ( 6, 10), ( 7, 11), ( 7, 12),
    ( 8, 12), ( 8, 13), ( 9, 13), ( 9, 14), (10, 14), (10, 15),
    (11, 16), (12, 17), (13, 18), (14, 19), (15, 20), (16, 21),
    (16, 22), (17, 22), (17, 23), (18, 23), (18, 24), (19, 24),
    (19, 25), (20, 25), (20, 26), (21, 27), (22, 28), (23, 29),
    (24, 30), (25, 31), (26, 32), (27, 33), (28, 33), (28, 34),
    (29, 34), (29, 35), (30, 35), (30, 36), (31, 36), (31, 37),
    (32, 37), (33, 38), (34, 39), (35, 40), (36, 41), (37, 42),
    (38, 43), (39, 43), (39, 44), (40, 44), (40, 45), (41, 45),
    (41, 46), (42, 46), (43, 47), (44, 48), (45, 49), (46, 50),
    (47, 51), (48, 51), (48, 52), (49, 52), (49, 53), (50, 53),
];

#[test]
fn hex_intersections_match_the_snapshot() {
    assert_eq!(HEX_INTERSECTIONS, GOLDEN_HEX_INTERSECTIONS);
}

#[test]
fn edge_ends_match_the_snapshot() {
    assert_eq!(EDGE_ENDS, GOLDEN_EDGE_ENDS);
}

#[test]
fn hex_zero_is_the_top_left_hex() {
    // Worked by hand from the coordinate scheme, as an independent check that
    // the snapshot itself is not merely self-consistent nonsense.
    //
    // Hex 0 is at axial (0, -2), centre (-2, 6). Its corners are
    //   N (-2, 8) -> row y=8  is x in {-2, 0, 2}          -> id  0
    //   NW(-3, 7) -> row y=7  is x in {-3,-1, 1, 3}       -> id  3
    //   NE(-1, 7)                                         -> id  4
    //   SW(-3, 5) -> row y=5  is x in {-3,-1, 1, 3}       -> id  7
    //   SE(-1, 5)                                         -> id  8
    //   S (-2, 4) -> row y=4  is x in {-4,-2, 0, 2, 4}    -> id 12
    let expect = (1u64 << 0) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 8) | (1 << 12);
    assert_eq!(HEX_INTERSECTIONS[0], expect);
    assert_eq!(expect, 0x1199);
    assert_eq!(HEX_COORDS[0], (0, -2));
    assert_eq!(VERTEX_COORDS[0], (-2, 8));
}

#[test]
fn center_hex_is_index_nine() {
    // Index 9 must be the middle hex (0, 0). Several later tables assume the
    // reading order, and the robber starts on the desert which is usually here.
    assert_eq!(HEX_COORDS[9], (0, 0));
    assert_eq!(INTERSECTION_HEXES.len(), N_INTERSECTIONS);
    // All six of its corners touch three hexes: it is fully interior.
    for (v, &count) in INTERSECTION_HEX_COUNT.iter().enumerate() {
        if HEX_INTERSECTIONS[9] & (1u64 << v) != 0 {
            assert_eq!(count, 3, "corner {v} of the centre hex");
        }
    }
}
