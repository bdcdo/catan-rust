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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    /// Build a road set from edge ids and derive its endpoints.
    fn roads(edges: &[u8]) -> (u128, u64) {
        let mut m = 0u128;
        let mut ends = 0u64;
        for &e in edges {
            m |= 1u128 << e;
            ends |= EDGE_END_MASK[e as usize];
        }
        (m, ends)
    }

    /// Walk `n` edges outward from vertex `start`, never revisiting a vertex —
    /// for building test shapes without hand-picking edge ids.
    ///
    /// Byte-for-byte the same helper as in `tests/golden_positions.rs`. It is
    /// duplicated rather than shared because an integration test cannot see a
    /// `#[cfg(test)]` item, and the alternative — exporting test scaffolding
    /// from the public API — is worse than twenty repeated lines. Keep them in
    /// step.
    fn straight_path(start: u8, n: usize) -> Vec<u8> {
        let mut used = 1u64 << start;
        let mut out = Vec::new();
        let mut v = start;
        'outer: for _ in 0..n {
            let mut incident = INTERSECTION_EDGE_MASK[v as usize];
            while incident != 0 {
                let e = incident.trailing_zeros() as u8;
                incident &= incident - 1;
                let w = other_end(e, v);
                if used & (1u64 << w) == 0 {
                    out.push(e);
                    used |= 1u64 << w;
                    v = w;
                    continue 'outer;
                }
            }
            break;
        }
        out
    }

    #[test]
    fn empty_network_is_zero() {
        assert_eq!(longest_road(0, 0, 0), 0);
    }

    #[test]
    fn a_straight_run_measures_its_length() {
        for n in 1..=8usize {
            let path = straight_path(0, n);
            assert_eq!(path.len(), n, "could not lay a path of {n}");
            let (m, ends) = roads(&path);
            assert_eq!(longest_road(m, ends, 0), n as u8);
        }
    }

    #[test]
    fn a_branch_counts_only_the_longest_arm() {
        // Lay a path of 5 and hang a spur off it. The network has 6 edges, but
        // a path can only use one arm of the fork, so the answer depends on
        // where the spur landed — assert against an exhaustive reference rather
        // than a guessed number.
        let trunk = straight_path(0, 5);
        let (m, ends) = roads(&trunk);
        let spur = (0..N_EDGES as u8)
            .find(|&e| m & (1u128 << e) == 0 && EDGE_END_MASK[e as usize] & ends != 0)
            .expect("a five-road path must have some free adjacent edge");
        let (m, ends) = roads(&[trunk.as_slice(), &[spur]].concat());
        assert_eq!(m.count_ones(), 6);
        let got = longest_road(m, ends, 0);
        assert_eq!(got, reference_longest(m), "DFS disagreed with brute force");
        assert!(got >= 5, "the trunk alone is already 5");
    }

    #[test]
    fn a_closed_loop_counts_every_edge() {
        // The six edges of a hex form a cycle; the longest path uses all six.
        let hex_sides: Vec<u8> = HEX_EDGES[9].to_vec();
        let (m, ends) = roads(&hex_sides);
        assert_eq!(m.count_ones(), 6);
        assert_eq!(longest_road(m, ends, 0), 6);
    }

    #[test]
    fn an_enemy_settlement_splits_the_road() {
        let path = straight_path(0, 6);
        let (m, ends) = roads(&path);
        assert_eq!(longest_road(m, ends, 0), 6);

        // Cut at the vertex between the third and fourth edges: 3 + 3.
        let mut v = 0u8;
        for &e in path.iter().take(3) {
            v = other_end(e, v);
        }
        let cut = 1u64 << v;
        assert_eq!(
            longest_road(m, ends, cut),
            3,
            "an enemy building must break the path at that vertex"
        );

        // A cut at the far end removes nothing: a path may end on it.
        let mut last = 0u8;
        for &e in path.iter() {
            last = other_end(e, last);
        }
        assert_eq!(longest_road(m, ends, 1u64 << last), 6);
    }

    #[test]
    fn the_holder_keeps_the_card_on_a_tie() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.players[0].longest_road = 5;
        reaward(&mut s);
        assert_eq!(s.longest_road_holder, 0);

        // A challenger who only draws level does not take it.
        s.players[1].longest_road = 5;
        reaward(&mut s);
        assert_eq!(s.longest_road_holder, 0, "ties go to the incumbent");

        // Beating it does.
        s.players[1].longest_road = 6;
        reaward(&mut s);
        assert_eq!(s.longest_road_holder, 1);
    }

    #[test]
    fn nobody_holds_it_below_five_or_on_a_broken_tie() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.players[0].longest_road = 4;
        reaward(&mut s);
        assert_eq!(s.longest_road_holder, NO_HOLDER, "four roads is not enough");

        // Holder gets cut below two tied challengers: nobody holds it.
        s.players[0].longest_road = 7;
        reaward(&mut s);
        assert_eq!(s.longest_road_holder, 0);
        s.players[0].longest_road = 2;
        s.players[1].longest_road = 6;
        s.players[2].longest_road = 6;
        reaward(&mut s);
        assert_eq!(
            s.longest_road_holder, NO_HOLDER,
            "a tie among challengers leaves the card unclaimed"
        );
    }

    /// Exhaustive longest path over all edge subsets used as a permutation, for
    /// cross-checking the DFS on small networks.
    fn reference_longest(roads: u128) -> u8 {
        let edges: Vec<u8> = (0..N_EDGES as u8)
            .filter(|&e| roads & (1u128 << e) != 0)
            .collect();
        let mut best = 0u8;
        // Try every ordering of every subset by simple recursive walk from each
        // possible starting edge and orientation.
        for &e0 in &edges {
            for start in [EDGE_ENDS[e0 as usize].0, EDGE_ENDS[e0 as usize].1] {
                let len = walk(&edges, start, 0u128);
                if len > best {
                    best = len;
                }
            }
        }
        best
    }

    fn walk(edges: &[u8], v: u8, used: u128) -> u8 {
        let mut best = 0u8;
        for &e in edges {
            if used & (1u128 << e) != 0 {
                continue;
            }
            let (a, b) = EDGE_ENDS[e as usize];
            if a != v && b != v {
                continue;
            }
            let w = if a == v { b } else { a };
            let len = 1 + walk(edges, w, used | (1u128 << e));
            if len > best {
                best = len;
            }
        }
        best
    }
}
