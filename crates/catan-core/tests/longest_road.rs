//! Longest road: the DFS, the award, and the two triggers.
//!
//! These lived in a `#[cfg(test)]` module inside `src/rules/longest_road.rs`,
//! which forced `straight_path` and the brute-force reference to be written twice
//! — the copy there carried a comment asking whoever came next to keep the two in
//! step by hand. They are now in `tests/common`, written once.
//!
//! Moving them also fixed the thing that made the reference nearly useless: it
//! took no `cut` argument, so it could not check the subtlest rule in the engine
//! — a path may **end** at an opponent's building but never pass through one.
//! `check_invariants` cross-checks the cached length by calling the production
//! `longest_road`, which verifies the cache is fresh and says nothing at all about
//! whether the DFS is right. Two hand-written assertions were the whole of the
//! evidence. Now there is a property.

mod common;

use catan_core::board::Board;
use catan_core::cards::MIN_LONGEST_ROAD;
use catan_core::rules::longest_road::{longest_road, reaward};
use catan_core::state::{GameState, NO_HOLDER};
use catan_core::topology::*;
use common::*;

// ---------------------------------------------------------------------------
// The DFS
// ---------------------------------------------------------------------------

#[test]
fn empty_network_is_zero() {
    assert_eq!(longest_road(0, 0, 0), 0);
}

#[test]
fn a_straight_run_measures_its_length() {
    for n in 1..=8usize {
        let path = straight_path(0, n);
        assert_eq!(path.len(), n, "could not lay a path of {n}");
        let (m, ends) = roads_from(&path);
        assert_eq!(longest_road(m, ends, 0), n as u8);
    }
}

#[test]
fn a_branch_counts_only_the_longest_arm() {
    // Lay a path of 5 and hang a spur off it. The network has 6 edges, but a path
    // can only use one arm of the fork, so the answer depends on where the spur
    // landed — assert against the exhaustive reference rather than a guess.
    let trunk = straight_path(0, 5);
    let (m, ends) = roads_from(&trunk);
    let spur = (0..N_EDGES as u8)
        .find(|&e| m & (1u128 << e) == 0 && EDGE_END_MASK[e as usize] & ends != 0)
        .expect("a five-road path must have some free adjacent edge");
    let (m, ends) = roads_from(&[trunk.as_slice(), &[spur]].concat());
    assert_eq!(m.count_ones(), 6);
    let got = longest_road(m, ends, 0);
    assert_eq!(
        got,
        reference_longest(m, 0),
        "DFS disagreed with brute force"
    );
    assert!(got >= 5, "the trunk alone is already 5");
}

#[test]
fn a_closed_loop_counts_every_edge() {
    // The six edges of a hex form a cycle; the longest path uses all six.
    let hex_sides: Vec<u8> = HEX_EDGES[9].to_vec();
    let (m, ends) = roads_from(&hex_sides);
    assert_eq!(m.count_ones(), 6);
    assert_eq!(longest_road(m, ends, 0), 6);
}

#[test]
fn an_enemy_settlement_splits_the_road() {
    let path = straight_path(0, 6);
    let (m, ends) = roads_from(&path);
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
    assert_eq!(longest_road(m, ends, cut), reference_longest(m, cut));

    // A cut at the far end removes nothing: a path may end on it.
    let mut last = 0u8;
    for &e in path.iter() {
        last = other_end(e, last);
    }
    assert_eq!(longest_road(m, ends, 1u64 << last), 6);
    assert_eq!(
        longest_road(m, ends, 1u64 << last),
        reference_longest(m, 1u64 << last)
    );
}

/// The DFS against exhaustive search, over networks grown at random, with every
/// vertex of the network tried as a cut in turn.
///
/// This is the property the issue called the highest-value item in its list, and
/// the reason is the asymmetry it covers: "may end at, may not pass through" has
/// two ways to be wrong, and a network with a cut at an interior vertex and a
/// network with a cut at a leaf distinguish them. Ten edges keeps the brute force
/// tractable while allowing branches and cycles.
#[test]
fn the_dfs_agrees_with_brute_force_under_every_cut() {
    let mut checked = 0u32;
    let mut cuts_that_shortened = 0u32;
    for seed in 0..40u64 {
        let mut rng = catan_core::rng::seed_state(seed);
        // Grow a connected network by repeatedly adding an edge adjacent to it.
        let start = (catan_core::rng::next_u32(&mut rng) % N_EDGES as u32) as u8;
        let mut m = 1u128 << start;
        for _ in 0..9 {
            let mut candidates = 0u128;
            let mut rest = m;
            while rest != 0 {
                let e = rest.trailing_zeros() as u8;
                rest &= rest - 1;
                candidates |= edge_adjacent(e);
            }
            candidates &= !m & MASK_72;
            if candidates == 0 {
                break;
            }
            let k = catan_core::rng::next_u32(&mut rng) % candidates.count_ones();
            m |= 1u128 << catan_core::legal::select_bit_u128(candidates, k);
        }

        let mut ends = 0u64;
        let mut rest = m;
        while rest != 0 {
            let e = rest.trailing_zeros() as u8;
            rest &= rest - 1;
            ends |= EDGE_END_MASK[e as usize];
        }

        let uncut = longest_road(m, ends, 0);
        assert_eq!(uncut, reference_longest(m, 0), "no cut, network {m:#x}");

        // Every vertex of the network, one at a time.
        let mut vs = ends;
        while vs != 0 {
            let v = vs.trailing_zeros();
            vs &= vs - 1;
            let cut = 1u64 << v;
            let got = longest_road(m, ends, cut);
            assert_eq!(
                got,
                reference_longest(m, cut),
                "network {m:#x} cut at {v}: DFS says {got}"
            );
            assert!(got <= uncut, "a cut cannot lengthen a road");
            if got < uncut {
                cuts_that_shortened += 1;
            }
            checked += 1;
        }
    }
    assert!(checked > 200, "only {checked} cuts were tried");
    // Without this the property could pass on networks where no cut ever
    // mattered, which is exactly the vacuous version of it.
    assert!(
        cuts_that_shortened > 20,
        "only {cuts_that_shortened} cuts changed the answer, so the rule was barely tested"
    );
}

// ---------------------------------------------------------------------------
// The award
// ---------------------------------------------------------------------------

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

/// A cut that hands the card to a single challenger, and the four-point swing.
///
/// The suite had the holder → nobody case (`golden_positions.rs`) and the
/// holder → two tied challengers → nobody case, but not the transfer. Four points
/// change hands in one action here — minus two for the old holder and plus two for
/// the new one — and nothing checked that either half happened.
#[test]
fn cutting_the_holder_transfers_the_card_to_a_single_challenger() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);

    // Seat 0 takes the card with a seven-road chain.
    let held = straight_path(0, 7);
    assert_eq!(held.len(), 7);
    for &e in &held {
        road(&mut s, 0, e);
    }
    assert_eq!(s.players[0].longest_road, 7);
    assert_eq!(s.longest_road_holder, 0);
    assert_eq!(s.players[0].vps, 2, "the card is worth two points");

    // Seat 1 builds a five-road chain somewhere else: not enough to take it.
    let rival = straight_path(30, 5);
    assert_eq!(rival.len(), 5);
    for &e in &rival {
        road(&mut s, 1, e);
    }
    assert_eq!(s.players[1].longest_road, 5);
    assert_eq!(s.longest_road_holder, 0, "five does not beat seven");
    assert_eq!(s.players[1].vps, 0);

    // Seat 2 settles in the middle of seat 0's chain. Three edges in leaves 3 and
    // 4, so seat 1's five is now the unique maximum.
    let mut v = 0u8;
    for &e in held.iter().take(3) {
        v = other_end(e, v);
    }
    settle(&mut s, &b, 2, v);
    catan_core::rules::victory::refresh(&mut s);

    assert_eq!(s.players[0].longest_road, 4, "seven cut three in becomes 4");
    assert_eq!(
        s.longest_road_holder, 1,
        "the card goes to the only remaining five"
    );
    // The four-point swing, which is the part that had no test.
    assert_eq!(s.players[0].vps, 0, "the old holder loses two points");
    assert_eq!(s.players[1].vps, 2, "the new holder gains two");
    // And a settlement is worth one, so seat 2 is on one.
    assert_eq!(s.players[2].vps, 1);
}

// ---------------------------------------------------------------------------
// Trigger two: the `>= 2` incident-roads shortcut
// ---------------------------------------------------------------------------

/// A settlement cuts exactly the players whose path ran through that vertex.
///
/// `on_settlement_built` skips any player with fewer than two roads meeting at
/// `v`, on the grounds that there was no path through `v` to break. That is an
/// optimisation, so it is not what this asserts: the assertion is the *rule* —
/// after the settlement, every player's cached length equals a from-scratch
/// recompute, whoever was and was not visited.
///
/// Stated that way, removing the shortcut keeps this test green, and breaking the
/// shortcut's condition — skipping someone who should have been cut — fails it.
/// An earlier version of this test corrupted the cache first and asserted that the
/// skipped player *kept the wrong value*, which pinned the optimisation in place
/// and would have failed on a correct engine that simply recomputed everyone.
#[test]
fn a_settlement_cuts_exactly_the_players_whose_path_it_broke() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);

    // Seat 0 gets a chain, and `middle` is three edges along it: two of seat 0's
    // roads meet there, so a settlement can break it.
    let path = straight_path(0, 6);
    for &e in &path {
        road(&mut s, 0, e);
    }
    let mut middle = 0u8;
    for &e in path.iter().take(3) {
        middle = other_end(e, middle);
    }
    assert_eq!(
        (INTERSECTION_EDGE_MASK[middle as usize] & s.players[0].roads).count_ones(),
        2,
        "the chosen vertex must carry two of seat 0's roads"
    );

    // Seat 1 gets a single road elsewhere, so at most one of theirs touches
    // `middle` — in fact none.
    road(&mut s, 1, 60);
    assert!(INTERSECTION_EDGE_MASK[middle as usize] & s.players[1].roads == 0);

    let before: Vec<u8> = (0..4).map(|p| s.players[p].longest_road).collect();
    settle(&mut s, &b, 2, middle);

    // The rule: seat 0's path is broken, and everybody's cache is right.
    assert_eq!(
        s.players[0].longest_road, 3,
        "six cut three in becomes three"
    );
    assert_eq!(
        s.players[1].longest_road, before[1],
        "a player with no road at the vertex cannot have been cut"
    );
    for p in 0..4 {
        let cut = s.occupied & !s.players[p].buildings();
        assert_eq!(
            s.players[p].longest_road,
            longest_road(s.players[p].roads, s.players[p].road_ends, cut),
            "player {p}'s cached length is stale after the settlement"
        );
        // And against the independent brute force, not only against the DFS.
        assert_eq!(
            s.players[p].longest_road,
            reference_longest(s.players[p].roads, cut),
            "player {p}'s length disagrees with exhaustive search"
        );
    }
}

/// A settlement that touches nobody's road leaves every length and the award
/// exactly as they were.
///
/// The engine reaches that conclusion by not recomputing anyone, but the claim
/// being tested is the observable one: nothing moved. Written as "a deliberately
/// wrong holder survives" it would instead have pinned the early exit, and would
/// fail on an engine that recomputed unconditionally and got the same answer.
#[test]
fn a_settlement_touching_no_roads_changes_nothing() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    for &e in straight_path(0, 5).iter() {
        road(&mut s, 0, e);
    }
    assert_eq!(s.longest_road_holder, 0);

    let lengths: Vec<u8> = (0..4).map(|p| s.players[p].longest_road).collect();
    let holder = s.longest_road_holder;
    let vps: Vec<u8> = (0..4).map(|p| s.players[p].vps).collect();

    let far = (0..N_INTERSECTIONS as u8)
        .find(|&v| {
            INTERSECTION_EDGE_MASK[v as usize] & s.all_roads() == 0 && s.blocked & (1u64 << v) == 0
        })
        .expect("some vertex touches no road");
    settle(&mut s, &b, 1, far);

    assert_eq!(
        (0..4)
            .map(|p| s.players[p].longest_road)
            .collect::<Vec<_>>(),
        lengths,
        "no length may change"
    );
    assert_eq!(s.longest_road_holder, holder, "the award may not move");
    // Seat 1 gains the settlement's own point and nothing else.
    assert_eq!(s.players[1].vps, vps[1] + 1);
    for p in [0usize, 2, 3] {
        assert_eq!(s.players[p].vps, vps[p], "player {p}'s score moved");
    }
}

/// `MIN_LONGEST_ROAD` is five, and the card is worth two points once held.
#[test]
fn the_award_threshold_is_five() {
    assert_eq!(MIN_LONGEST_ROAD, 5);
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    for n in 1..=MIN_LONGEST_ROAD {
        let mut fresh = GameState::new(1, &b);
        for &e in straight_path(0, n as usize).iter() {
            road(&mut fresh, 0, e);
        }
        let expect = if n >= MIN_LONGEST_ROAD { 0 } else { NO_HOLDER };
        assert_eq!(
            fresh.longest_road_holder, expect,
            "{n} roads awarded the card to {}",
            fresh.longest_road_holder
        );
        s = fresh;
    }
    assert_eq!(s.players[0].vps, 2);
    // The card is the only thing scoring here: no settlements, no cities.
    assert_eq!(s.players[0].settlements, 0);
}
