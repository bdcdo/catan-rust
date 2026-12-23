//! Longest road: the one part of the engine that is not O(1).
//!
//! Two triggers, and no others. A player's own road length can only change when
//! they build a road, or when an opponent's new settlement cuts their network.
//! Broadening those triggers is the first thing to suspect if this shows up in
//! a profile.
//!
//! The search is a depth-first longest path over the player's road bitboard.
//! Longest path is NP-hard in general, but with at most fifteen edges and a
//! branching factor of at most two it is trivial and stays in L1.

use crate::cards::MIN_LONGEST_ROAD;
use crate::state::{GameState, N_PLAYERS, NO_HOLDER};
use crate::topology::*;

/// Longest continuous road for one player.
///
/// `cut` is the set of intersections carrying an opponent's building: a path
/// may *end* at one, but never pass through it.
pub fn longest_road(roads: u128, road_ends: u64, cut: u64) -> u8 {
    if roads == 0 {
        return 0;
    }
    let mut best = 0u8;
    let mut starts = road_ends;
    while starts != 0 {
        let v = starts.trailing_zeros() as u8;
        starts &= starts - 1;
        // A path may start at a cut vertex and travel outward; it just may not
        // pass through one.
        let mut incident = INTERSECTION_EDGE_MASK[v as usize] & roads;
        while incident != 0 {
            let e = incident.trailing_zeros() as u8;
            incident &= incident - 1;
            let len = 1 + extend(roads, cut, other_end(e, v), 1u128 << e);
            if len > best {
                best = len;
            }
        }
    }
    best
}

#[inline]
fn other_end(e: u8, v: u8) -> u8 {
    let (a, b) = EDGE_ENDS[e as usize];
    if a == v { b } else { a }
}

/// Longest continuation after arriving at `v`, having used `visited`.
fn extend(roads: u128, cut: u64, v: u8, visited: u128) -> u8 {
    if cut & (1u64 << v) != 0 {
        return 0;
    }
    let mut best = 0u8;
    let mut incident = INTERSECTION_EDGE_MASK[v as usize] & roads & !visited;
    while incident != 0 {
        let e = incident.trailing_zeros() as u8;
        incident &= incident - 1;
        let len = 1 + extend(roads, cut, other_end(e, v), visited | (1u128 << e));
        if len > best {
            best = len;
        }
    }
    best
}

/// The intersections that break player `p`'s roads: anything an opponent has
/// built on.
#[inline]
pub fn cut_vertices(s: &GameState, p: usize) -> u64 {
    s.occupied & !s.players[p].buildings()
}

/// Recompute one player's road length from scratch.
#[inline]
pub fn recompute(s: &mut GameState, p: usize) {
    let cut = cut_vertices(s, p);
    let me = &s.players[p];
    s.players[p].longest_road = longest_road(me.roads, me.road_ends, cut);
}

/// Re-award the longest road card.
///
/// The holder keeps it on a tie. If the holder is beaten and several challengers
/// tie for the new best, nobody holds it until someone breaks the tie.
pub fn reaward(s: &mut GameState) {
    let best = (0..N_PLAYERS)
        .map(|p| s.players[p].longest_road)
        .max()
        .unwrap_or(0);

    if best < MIN_LONGEST_ROAD {
        s.longest_road_holder = NO_HOLDER;
        return;
    }
    if s.longest_road_holder != NO_HOLDER
        && s.players[s.longest_road_holder as usize].longest_road == best
    {
        return;
    }
    let mut winner = NO_HOLDER;
    let mut ties = 0;
    for p in 0..N_PLAYERS {
        if s.players[p].longest_road == best {
            winner = p as u8;
            ties += 1;
        }
    }
    s.longest_road_holder = if ties == 1 { winner } else { NO_HOLDER };
}

/// Trigger one: `p` just built a road.
pub fn on_road_built(s: &mut GameState, p: usize) {
    recompute(s, p);
    reaward(s);
}

/// Trigger two: a settlement went up on `v`, possibly cutting an opponent.
///
/// Only a player with two or more roads meeting at `v` can be cut: with one or
/// none there was no path through `v` to break.
pub fn on_settlement_built(s: &mut GameState, builder: usize, v: u8) {
    let incident = INTERSECTION_EDGE_MASK[v as usize];
    let mut changed = false;
    for p in 0..N_PLAYERS {
        if p == builder {
            continue;
        }
        if (incident & s.players[p].roads).count_ones() >= 2 {
            recompute(s, p);
            changed = true;
        }
    }
    if changed {
        reaward(s);
    }
}
