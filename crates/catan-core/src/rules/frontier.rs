//! Where a player may build, derived rather than stored.
//!
//! Storing a `frontier: u128` per player was the alternative. It costs 64
//! bytes, which takes `PlayerState` from 64 to 80 and `GameState` from 304 to
//! 368 — 48 over the ceiling, and 21% on every search-node copy at M4.
//!
//! But the budget is the second reason. The first is that the frontier is *not*
//! monotone, unlike `occupied`, `blocked` and `road_ends`. When an opponent
//! settles on `v`, every other player's frontier loses the edges at `v` — but
//! only if `v` was their sole route to them, and an edge is reachable from
//! either endpoint. Removing correctly means re-deriving per-edge reachability,
//! which is this function, done incrementally and badly. That class of bug
//! produces games that look right and are silently wrong.
//!
//! The recompute costs roughly 35-70 cycles and runs only after the cost gate
//! passes, against a per-decision budget of about 1400 cycles at the M2 target.

use crate::state::{GameState, PlayerState};
use crate::topology::*;

/// Edges where player `p` may legally build a road.
///
/// A road may extend from any intersection the player already reaches — by road
/// or by building — except one occupied by an opponent, since a road may not be
/// built through an enemy settlement.
#[inline]
pub fn road_frontier(s: &GameState, p: usize) -> u128 {
    let me = &s.players[p];
    let mine = me.buildings();
    // Every vertex I reach, minus the ones an opponent has built on.
    let mut reach = (me.road_ends | mine) & !(s.occupied & !mine);
    let mut f = 0u128;
    while reach != 0 {
        f |= INTERSECTION_EDGE_MASK[reach.trailing_zeros() as usize];
        reach &= reach - 1;
    }
    f & !s.all_roads()
}

/// Intersections where player `p` may build a settlement: reached by one of
/// their roads, and not blocked by the distance rule.
#[inline]
pub fn settlement_spots(s: &GameState, me: &PlayerState) -> u64 {
    me.road_ends & !s.blocked & MASK_54
}

/// During setup, the settlement that still needs its road.
///
/// Derived rather than stored. In the first round a player has one settlement
/// and no roads. In the second they have two, and exactly one has no road of
/// theirs on it — the round-one road is incident to the round-one settlement by
/// construction, and it cannot also touch the new one, since two settlements can
/// never be adjacent.
/// Returns `None` for a player with no such settlement, which is not a reachable
/// state during setup — `SetupRoad` is only ever entered straight after a
/// settlement went up. It used to say so with `debug_assert!(false, ..)` and
/// return a `NONE` sentinel, which made two lines here dead in a debug build and
/// two *different* lines dead in a release build: the sentinel branch could only
/// run once the assertion had been compiled out. An `Option` states the same
/// thing in the type, and both arms are then reachable in every build.
#[inline]
pub fn setup_pending_vertex(me: &PlayerState) -> Option<u8> {
    let mut m = me.settlements;
    while m != 0 {
        let v = m.trailing_zeros();
        m &= m - 1;
        if INTERSECTION_EDGE_MASK[v as usize] & me.roads == 0 {
            return Some(v as u8);
        }
    }
    None
}

/// Edges legal for the free setup road: those touching the settlement just
/// placed and not already built on.
#[inline]
pub fn setup_road_spots(s: &GameState, me: &PlayerState) -> u128 {
    match setup_pending_vertex(me) {
        Some(v) => INTERSECTION_EDGE_MASK[v as usize] & !s.all_roads(),
        None => 0,
    }
}
