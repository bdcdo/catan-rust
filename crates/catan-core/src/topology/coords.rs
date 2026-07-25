//! Integer coordinates for the standard Catan board.
//!
//! The decisive choice here: vertices get **integer** coordinates, so two hexes
//! share a corner *iff their corner coordinates are bit-identical*. No floating
//! point, no epsilon comparison, no hashing. That turns a geometry problem into
//! an integer-equality problem, which is what makes the whole derivation
//! `const`-evaluable.
//!
//! Hexes are pointy-top, addressed in axial `(q, r)` coordinates. The board is
//! the hexagon of radius 2: `|q| <= 2 && |r| <= 2 && |q + r| <= 2`, which is 19
//! hexes in rows of 3, 4, 5, 4, 3.
//!
//! Vertex units: `x` is half a hex width, `y` is half a hex side. A hex center
//! sits at `(2q + r, -3r)` and its six corners at the offsets below.

/// Corner offsets from a hex center, in the order N, NE, SE, S, SW, NW.
///
/// Consecutive entries `(c, c + 1 mod 6)` are always the two endpoints of one
/// hex side, which is how edges get enumerated. Side `c` therefore runs from
/// corner `c` to corner `c + 1`: side 0 is upper-right, 1 right, 2 lower-right,
/// 3 lower-left, 4 left, 5 upper-left.
pub const CORNER_OFFSETS: [(i32, i32); 6] = [(0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1)];

/// Center of the hex at axial `(q, r)` in vertex units.
#[inline]
pub const fn hex_center(q: i8, r: i8) -> (i32, i32) {
    (2 * (q as i32) + (r as i32), -3 * (r as i32))
}

/// The 19 board hexes in reading order: `r` ascending (top row first), then `q`
/// ascending (left to right). Rows are 3, 4, 5, 4, 3.
pub const fn hexes() -> [(i8, i8); 19] {
    let mut out = [(0i8, 0i8); 19];
    let mut n = 0usize;
    let mut r = -2i8;
    while r <= 2 {
        let lo = if -2 > -2 - r { -2 } else { -2 - r };
        let hi = if 2 < 2 - r { 2 } else { 2 - r };
        let mut q = lo;
        while q <= hi {
            out[n] = (q, r);
            n += 1;
            q += 1;
        }
        r += 1;
    }
    assert!(n == 19, "board must have exactly 19 hexes");
    out
}

/// Vertex ordering: top row first (`y` descending), left to right (`x`
/// ascending). Produces rows of 3, 4, 4, 5, 5, 6, 6, 5, 5, 4, 4, 3.
#[inline]
pub const fn vertex_before(a: (i32, i32), b: (i32, i32)) -> bool {
    a.1 > b.1 || (a.1 == b.1 && a.0 < b.0)
}
