//! Shared scaffolding for the integration tests.
//!
//! Each `tests/*.rs` is its own crate, so anything two of them need has to live
//! here or be written twice. Before this module existed, `straight_path` was
//! duplicated byte-for-byte between `tests/golden_positions.rs` and a
//! `#[cfg(test)]` module inside `src/rules/longest_road.rs`, with a comment in
//! each asking whoever came next to keep the two in step.
//!
//! Two rules for what belongs here.
//!
//! **The reference implementations must never read the field they cross-check.**
//! `occupied_ref`, `blocked_ref`, `road_vertices_ref` and `ports_ref` recompute
//! from the raw player bitboards and never touch `s.occupied`, `s.blocked`,
//! `road_ends` or `ports`. A reference that consults the cache it is verifying
//! proves nothing.
//!
//! **The fixtures must only build states the engine can actually reach.** A
//! fixture that pokes a bitboard and stops describes a position no game can
//! produce, so a test written against it can fail for a reason the engine will
//! never encounter — or, worse, pass because the invariant it would have broken
//! was never computed. `settle` and `road` therefore go through the real
//! transition and leave every derived field current.

#![allow(dead_code)]

use std::collections::BTreeSet;

use catan_core::action::*;
use catan_core::board::{Board, N_PORT_KINDS};
use catan_core::cards::*;
use catan_core::legal::LegalActions;
use catan_core::policy::{Policies, RandomPolicy};
use catan_core::rules;
use catan_core::sim::MAX_ACTIONS;
use catan_core::state::{
    GameState, N_PLAYERS, NO_HOLDER, Phase, PlayerState, SETUP_TURNS, flags, turn_owner,
};
use catan_core::topology::*;
use proptest::prelude::*;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

pub fn fresh() -> (Board, GameState) {
    let b = Board::standard();
    let s = GameState::new(1, &b);
    (b, s)
}

/// Put a settlement down the way `apply` would, so derived fields stay honest.
///
/// Restores `phase` and `current` afterwards: a caller wants a settlement, not a
/// half-finished setup turn.
pub fn settle(s: &mut GameState, board: &Board, p: usize, v: u8) {
    let (phase, current, turn) = (s.phase, s.current, s.turn);
    s.current = p as u8;
    s.phase = Phase::SetupSettlement;
    s.turn = 0; // first round, so no starting resources are handed out
    rules::apply(s, board, Action::new(K_BUILD_SETTLEMENT, v));
    s.turn = turn;
    s.phase = phase;
    s.current = current;
}

/// Put a road down and refresh what a road changes.
///
/// The bitboards alone are not a state: `longest_road`, `longest_road_holder`
/// and the victory points that follow from the card would all be stale, and
/// `check_invariants` would reject the result. This is the same discipline
/// `place_road` follows in `src/rules/mod.rs`.
pub fn road(s: &mut GameState, p: usize, e: u8) {
    assert_eq!(
        s.all_roads() & (1u128 << e),
        0,
        "edge {e} already carries a road"
    );
    s.players[p].roads |= 1u128 << e;
    s.players[p].road_ends |= EDGE_END_MASK[e as usize];
    rules::longest_road::on_road_built(s, p);
    rules::victory::refresh(s);
}

/// Give `p` a hand, taking the cards out of the bank so conservation holds.
///
/// A fixture that writes a hand and stops breaks the one invariant asserted at
/// every decision of every property-test game.
pub fn give(s: &mut GameState, p: usize, hand: [u8; N_RESOURCES]) {
    for (r, ((stock, held), want)) in s
        .bank
        .iter_mut()
        .zip(s.players[p].hand.iter_mut())
        .zip(hand)
        .enumerate()
    {
        assert!(*stock >= want, "the bank cannot fund resource {r}");
        *stock -= want;
        *held += want;
    }
}

pub fn legal(s: &GameState) -> LegalActions {
    rules::generate(s)
}

/// Walk `n` edges outward from vertex `start`, never revisiting a vertex — for
/// building test shapes without hand-picking edge ids.
pub fn straight_path(start: u8, n: usize) -> Vec<u8> {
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

/// The far end of edge `e` from `v`.
pub fn other_end(e: u8, v: u8) -> u8 {
    let (a, b) = EDGE_ENDS[e as usize];
    if a == v { b } else { a }
}

/// Build a road bitboard from edge ids and derive its endpoint mask.
pub fn roads_from(edges: &[u8]) -> (u128, u64) {
    let mut m = 0u128;
    let mut ends = 0u64;
    for &e in edges {
        m |= 1u128 << e;
        ends |= EDGE_END_MASK[e as usize];
    }
    (m, ends)
}

/// A seat holding one playable `kind`, about to roll.
///
/// Deliberately does *not* set `flags::ROLLED`: the point of the pre-roll
/// fixtures is that a card played here must hand control back to `Roll` and not
/// to `Main`.
pub fn about_to_roll_holding(kind: u8) -> (Board, GameState) {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.current = 0;
    s.phase = Phase::Roll;
    s.players[0].devs[kind as usize] = 1;
    s.dev_deck[kind as usize] -= 1;
    s.bought_this_turn = [0; N_DEV_KINDS];
    (b, s)
}

// ---------------------------------------------------------------------------
// Policies for tests
// ---------------------------------------------------------------------------

/// A random game that also counts how many times the policy was consulted.
///
/// The engine must not consult a policy on a forced position: a policy that
/// consumed randomness there would make its stream depend on how many forced
/// positions it happened to be shown, and eliding them would then change the
/// games. That property is asserted outside the policy in `sim::play_game`, so
/// it holds for every implementation by construction — and this is what checks
/// that it really does.
pub struct CountingPolicies {
    inner: [RandomPolicy; N_PLAYERS],
    pub calls: u64,
}

impl CountingPolicies {
    pub fn new(seed: u64) -> CountingPolicies {
        CountingPolicies {
            inner: RandomPolicy::seats(seed),
            calls: 0,
        }
    }
}

impl Policies for CountingPolicies {
    fn choose(&mut self, seat: u8, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        self.calls += 1;
        self.inner.choose(seat, s, board, la, n)
    }
}

/// Returns an index one past the end, which no legal position admits.
///
/// Exists to prove the `k < n` guard in the playout loop is load-bearing rather
/// than decorative.
pub struct OutOfRangePolicies;

impl Policies for OutOfRangePolicies {
    fn choose(
        &mut self,
        _seat: u8,
        _s: &GameState,
        _board: &Board,
        _la: &LegalActions,
        n: u32,
    ) -> u32 {
        n
    }
}

// ---------------------------------------------------------------------------
// An independent, deliberately slow legality filter.
//
// It brute-forces the entire action space with predicates recomputed from the
// raw player bitboards. In particular it never reads `s.blocked`,
// `s.occupied`, `road_ends` or `ports` — the incremental fields it exists to
// cross-check.
// ---------------------------------------------------------------------------

pub fn occupied_ref(s: &GameState) -> u64 {
    s.players
        .iter()
        .fold(0, |a, p| a | p.settlements | p.cities)
}

pub fn blocked_ref(s: &GameState) -> u64 {
    let occ = occupied_ref(s);
    let mut out = occ;
    for (v, &neighbours) in NEIGHBOR_MASK.iter().enumerate() {
        if occ & (1u64 << v) != 0 {
            out |= neighbours;
        }
    }
    out
}

pub fn all_roads_ref(s: &GameState) -> u128 {
    s.players.iter().fold(0, |a, p| a | p.roads)
}

/// Intersections touched by one of `me`'s roads, recomputed edge by edge.
pub fn road_vertices_ref(me: &PlayerState) -> u64 {
    let mut out = 0u64;
    for (e, &(a, b)) in EDGE_ENDS.iter().enumerate() {
        if me.roads & (1u128 << e) != 0 {
            out |= (1u64 << a) | (1u64 << b);
        }
    }
    out
}

/// Port access recomputed from the board and the player's buildings.
pub fn ports_ref(s: &GameState, board: &Board, p: usize) -> u8 {
    let mine = s.players[p].settlements | s.players[p].cities;
    let mut out = 0u8;
    for k in 0..N_PORT_KINDS {
        if board.port_masks[k] & mine != 0 {
            out |= 1 << k;
        }
    }
    out
}

/// Every maritime rate `ports` allows for giving away `r`.
///
/// Not an interval — a 2:1 port for `r` with no generic port allows 2 and 4 and
/// not 3.
pub fn rates_ref(ports: u8, r: usize) -> Vec<u8> {
    let mut out = vec![4];
    if ports & (1 << catan_core::board::GENERIC_PORT) != 0 {
        out.push(3);
    }
    if ports & (1 << r) != 0 {
        out.push(2);
    }
    out
}

/// Can `p` legally build a road on `e`?
pub fn road_ok_ref(s: &GameState, p: usize, e: usize) -> bool {
    if all_roads_ref(s) & (1u128 << e) != 0 {
        return false;
    }
    let me = &s.players[p];
    let mine = me.settlements | me.cities;
    let enemy = occupied_ref(s) & !mine;
    let my_road_vs = road_vertices_ref(me);
    let (a, b) = EDGE_ENDS[e];
    [a, b].iter().any(|&u| {
        let bit = 1u64 << u;
        mine & bit != 0 || (my_road_vs & bit != 0 && enemy & bit == 0)
    })
}

pub fn reference_legal_actions(s: &GameState, board: &Board) -> BTreeSet<Action> {
    let mut out = BTreeSet::new();
    let p = s.current as usize;
    let me = &s.players[p];
    let mut add = |k: u8, arg: u8| {
        out.insert(Action::new(k, arg));
    };

    match s.phase {
        Phase::SetupSettlement => {
            let blocked = blocked_ref(s);
            for v in 0..N_INTERSECTIONS as u8 {
                if blocked & (1u64 << v) == 0 {
                    add(K_BUILD_SETTLEMENT, v);
                }
            }
        }

        Phase::SetupRoad => {
            // The settlement that has no road of ours on it yet.
            let mut pending = None;
            for v in 0..N_INTERSECTIONS as u8 {
                if me.settlements & (1u64 << v) != 0
                    && INTERSECTION_EDGE_MASK[v as usize] & me.roads == 0
                {
                    pending = Some(v);
                }
            }
            if let Some(v) = pending {
                let taken = all_roads_ref(s);
                for e in 0..N_EDGES as u8 {
                    if INTERSECTION_EDGE_MASK[v as usize] & (1u128 << e) != 0
                        && taken & (1u128 << e) == 0
                    {
                        add(K_BUILD_ROAD, e);
                    }
                }
            }
        }

        Phase::Roll => {
            add(K_ROLL, 0);
            // Derived here the long way round rather than by calling the same
            // helper the engine uses — that is the whole point of this filter.
            if s.turn_flags & flags::DEV_PLAYED == 0 {
                for (kind, action) in [
                    (KNIGHT, K_PLAY_KNIGHT),
                    (ROAD_BUILDING, K_PLAY_ROAD_BUILDING),
                    (YEAR_OF_PLENTY, K_PLAY_YEAR_OF_PLENTY),
                    (MONOPOLY, K_PLAY_MONOPOLY),
                ] {
                    if me.devs[kind as usize] > s.bought_this_turn[kind as usize] {
                        add(action, 0);
                    }
                }
            }
        }

        Phase::Discard => {
            for r in 0..N_RESOURCES {
                if me.hand[r] > 0 {
                    add(K_DISCARD, r as u8);
                }
            }
        }

        Phase::MoveRobber => {
            for h in 0..N_HEXES as u8 {
                if h != s.robber {
                    add(K_MOVE_ROBBER, h);
                }
            }
        }

        Phase::Steal => {
            let corners = HEX_INTERSECTIONS[s.robber as usize];
            for q in 0..N_PLAYERS {
                if q == p {
                    continue;
                }
                let qs = &s.players[q];
                if corners & (qs.settlements | qs.cities) != 0 && qs.hand.iter().any(|&c| c > 0) {
                    add(K_STEAL_FROM, q as u8);
                }
            }
        }

        Phase::Main => {
            add(K_END_TURN, 0);

            let afford =
                |cost: [u8; N_RESOURCES]| me.hand.iter().zip(cost.iter()).all(|(h, c)| h >= c);

            if afford(COST_ROAD) && me.roads.count_ones() < MAX_ROADS {
                for e in 0..N_EDGES {
                    if road_ok_ref(s, p, e) {
                        add(K_BUILD_ROAD, e as u8);
                    }
                }
            }
            if afford(COST_SETTLEMENT) && me.settlements.count_ones() < MAX_SETTLEMENTS {
                let blocked = blocked_ref(s);
                let reach = road_vertices_ref(me);
                for v in 0..N_INTERSECTIONS as u8 {
                    if blocked & (1u64 << v) == 0 && reach & (1u64 << v) != 0 {
                        add(K_BUILD_SETTLEMENT, v);
                    }
                }
            }
            if afford(COST_CITY) && me.cities.count_ones() < MAX_CITIES {
                for v in 0..N_INTERSECTIONS as u8 {
                    if me.settlements & (1u64 << v) != 0 {
                        add(K_BUILD_CITY, v);
                    }
                }
            }
            if afford(COST_DEV) && s.dev_deck.iter().any(|&c| c > 0) {
                add(K_BUY_DEV, 0);
            }

            let ports = ports_ref(s, board, p);
            for give in 0..N_RESOURCES {
                for rate in rates_ref(ports, give) {
                    if me.hand[give] < rate {
                        continue;
                    }
                    for get in 0..N_RESOURCES {
                        if get != give && s.bank[get] > 0 {
                            let arg = (4 - rate as usize) * N_RESOURCES * N_RESOURCES
                                + give * N_RESOURCES
                                + get;
                            add(K_MARITIME_TRADE, arg as u8);
                        }
                    }
                }
            }

            if s.turn_flags & flags::DEV_PLAYED == 0 {
                for (kind, action) in [
                    (KNIGHT, K_PLAY_KNIGHT),
                    (ROAD_BUILDING, K_PLAY_ROAD_BUILDING),
                    (YEAR_OF_PLENTY, K_PLAY_YEAR_OF_PLENTY),
                    (MONOPOLY, K_PLAY_MONOPOLY),
                ] {
                    if me.devs[kind as usize] > s.bought_this_turn[kind as usize] {
                        add(action, 0);
                    }
                }
            }
        }

        Phase::RoadBuilding1 | Phase::RoadBuilding2 => {
            let mut any = false;
            if me.roads.count_ones() < MAX_ROADS {
                for e in 0..N_EDGES {
                    if road_ok_ref(s, p, e) {
                        add(K_BUILD_ROAD, e as u8);
                        any = true;
                    }
                }
            }
            if !any {
                add(K_SKIP, 0);
            }
        }

        Phase::YearOfPlenty1 | Phase::YearOfPlenty2 => {
            let mut any = false;
            for r in 0..N_RESOURCES {
                if s.bank[r] > 0 {
                    add(K_CHOOSE_RESOURCE, r as u8);
                    any = true;
                }
            }
            if !any {
                add(K_SKIP, 0);
            }
        }

        Phase::Monopoly => {
            for r in 0..N_RESOURCES as u8 {
                add(K_CHOOSE_RESOURCE, r);
            }
        }

        Phase::GameOver => {}
    }

    out
}

// ---------------------------------------------------------------------------
// An exhaustive longest-path reference
// ---------------------------------------------------------------------------

/// Longest path over `roads` by brute force, honouring `cut`.
///
/// The production DFS is cross-checked against this. `cut` is the subtle half of
/// the rule and the reason this lives here rather than staying a `#[cfg(test)]`
/// helper inside the module it verifies: a path may *end* at a cut vertex but
/// never pass through one, and until this took a `cut` argument that rule was
/// held up by two hand-written assertions.
pub fn reference_longest(roads: u128, cut: u64) -> u8 {
    let edges: Vec<u8> = (0..N_EDGES as u8)
        .filter(|&e| roads & (1u128 << e) != 0)
        .collect();
    let mut best = 0u8;
    for &e0 in &edges {
        for start in [EDGE_ENDS[e0 as usize].0, EDGE_ENDS[e0 as usize].1] {
            let len = walk(&edges, start, 0u128, cut);
            if len > best {
                best = len;
            }
        }
    }
    best
}

fn walk(edges: &[u8], v: u8, used: u128, cut: u64) -> u8 {
    // Arriving at a cut vertex ends the path. Starting on one does not, which is
    // why this is gated on having travelled at least one edge.
    if used != 0 && cut & (1u64 << v) != 0 {
        return 0;
    }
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
        let len = 1 + walk(edges, w, used | (1u128 << e), cut);
        if len > best {
            best = len;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Driving a game
// ---------------------------------------------------------------------------

/// Play a game, calling `hook` before every action.
///
/// The counter returned is **actions**, not decisions: this driver applies
/// everything the engine offers and never elides a forced position, so it is not
/// comparable to `Stats::decisions`. Naming it `decisions` is how the two got
/// confused, and the whole documented point of `Stats` is that they differ.
pub fn drive<F>(seed: u64, choices: &[u16], board: &Board, mut hook: F) -> (GameState, u32)
where
    F: FnMut(&GameState, &LegalActions),
{
    let mut s = GameState::new(seed, board);
    let mut i = 0usize;
    let mut actions = 0u32;
    while s.phase != Phase::GameOver && actions < MAX_ACTIONS {
        let la = rules::generate(&s);
        let n = la.count();
        assert!(n > 0, "no legal action in {:?}", s.phase);
        hook(&s, &la);
        let pick = if choices.is_empty() {
            0
        } else {
            choices[i % choices.len()] as u32 % n
        };
        i += 1;
        rules::apply(&mut s, board, la.select(pick));
        actions += 1;
    }
    (s, actions)
}

/// Every structural invariant that must hold in every reachable state.
pub fn check_invariants(s: &GameState, board: &Board) {
    // P2: resource and development-card conservation.
    for r in 0..N_RESOURCES {
        let held: u32 = s.players.iter().map(|p| p.hand[r] as u32).sum();
        assert_eq!(held + s.bank[r] as u32, 19, "resource {r} is not conserved");
    }
    for (k, &initial) in DEV_DECK_START.iter().enumerate() {
        let held: u32 = s
            .players
            .iter()
            .map(|p| (p.devs[k] + p.devs_played[k]) as u32)
            .sum();
        assert_eq!(
            held + s.dev_deck[k] as u32,
            initial as u32,
            "dev kind {k} is not conserved"
        );
    }

    // P3: piece limits, and no two players on the same spot.
    for p in 0..N_PLAYERS {
        let ps = &s.players[p];
        assert!(ps.settlements.count_ones() <= MAX_SETTLEMENTS);
        assert!(ps.cities.count_ones() <= MAX_CITIES);
        assert!(ps.roads.count_ones() <= MAX_ROADS);
        assert_eq!(ps.settlements & ps.cities, 0, "a spot cannot be both");
        assert_eq!(ps.settlements & !MASK_54, 0);
        assert_eq!(ps.roads & !MASK_72, 0);
        for q in (p + 1)..N_PLAYERS {
            assert_eq!(
                (ps.settlements | ps.cities) & (s.players[q].settlements | s.players[q].cities),
                0,
                "players {p} and {q} share a building spot"
            );
            assert_eq!(ps.roads & s.players[q].roads, 0, "shared road");
        }
    }

    // P4: the incremental occupancy fields have not drifted.
    //
    // Cross-checked against this file's own references rather than against
    // `GameState::recompute_occupancy`, which is production code: a state where
    // both the incremental fields and the production recompute were wrong the
    // same way would have gone unnoticed.
    let occ = occupied_ref(s);
    assert_eq!(s.occupied, occ, "occupied drifted");
    assert_eq!(s.blocked, blocked_ref(s), "blocked drifted");
    // And the production recompute still has to agree with both.
    assert_eq!(
        s.recompute_occupancy(),
        (occ, blocked_ref(s)),
        "recompute_occupancy disagrees with the reference"
    );

    // No two buildings adjacent, anywhere.
    let mut m = occ;
    while m != 0 {
        let v = m.trailing_zeros();
        m &= m - 1;
        assert_eq!(
            NEIGHBOR_MASK[v as usize] & occ,
            0,
            "buildings adjacent at {v}"
        );
    }

    // P5: road_ends agrees with the roads themselves.
    for p in 0..N_PLAYERS {
        assert_eq!(
            s.players[p].road_ends,
            road_vertices_ref(&s.players[p]),
            "road_ends drifted for player {p}"
        );
        // And ports agree with the board.
        assert_eq!(
            s.players[p].ports,
            ports_ref(s, board, p),
            "ports drifted for player {p}"
        );
    }

    // P6: longest road matches a from-scratch recompute, and the holder is a
    // unique maximum of at least five.
    for p in 0..N_PLAYERS {
        let cut = occ & !(s.players[p].settlements | s.players[p].cities);
        let expect =
            rules::longest_road::longest_road(s.players[p].roads, s.players[p].road_ends, cut);
        assert_eq!(
            s.players[p].longest_road, expect,
            "cached longest road is stale for player {p}"
        );
    }
    if s.longest_road_holder != NO_HOLDER {
        let h = s.longest_road_holder as usize;
        let best = s.players[h].longest_road;
        assert!(best >= MIN_LONGEST_ROAD, "holder with only {best} roads");
        for p in 0..N_PLAYERS {
            assert!(
                s.players[p].longest_road <= best,
                "holder is not the maximum"
            );
        }
    }
    if s.largest_army != NO_HOLDER {
        let best = s.players[s.largest_army as usize].knights;
        assert!(best >= MIN_LARGEST_ARMY, "holder with only {best} knights");
        // The same maximality the longest-road block above asserts. Without it
        // an award to a non-maximum player is invisible to the whole suite.
        for p in 0..N_PLAYERS {
            assert!(
                s.players[p].knights <= best,
                "largest army holder is not the maximum"
            );
        }
    }

    // P7: victory points agree with their components.
    for p in 0..N_PLAYERS {
        assert_eq!(s.players[p].vps, s.recompute_vps(p), "vps stale for {p}");
    }

    // P16: the turn flags agree with the phase.
    //
    // `Main` is only ever reached after the dice, and `Roll` only before them.
    // Getting this wrong is how a development card played before the roll costs
    // its owner a whole turn of production, which is the bug the pre-roll
    // fixtures exist to catch — and this makes it a property rather than a
    // handful of goldens.
    match s.phase {
        Phase::Main => assert_ne!(
            s.turn_flags & flags::ROLLED,
            0,
            "Main without having rolled"
        ),
        Phase::Roll => assert_eq!(
            s.turn_flags & flags::ROLLED,
            0,
            "Roll after having already rolled"
        ),
        _ => {}
    }

    // P17: a card bought this turn is still in hand, and only the turn owner can
    // have bought one.
    let owner = turn_owner(s.turn) as usize;
    for (k, (&bought, &held)) in s
        .bought_this_turn
        .iter()
        .zip(s.players[owner].devs.iter())
        .enumerate()
    {
        assert!(
            bought <= held,
            "dev kind {k}: {bought} bought this turn but only {held} held"
        );
    }

    // P18: in the discard phase the current player owes at least one card,
    // holds enough cards to pay the debt, and will keep at least ceil(8/2) = 4.
    if s.phase == Phase::Discard {
        let held = s.players[s.current as usize].hand_size();
        assert!(s.discard_owed > 0, "the discard phase with nothing owed");
        assert!(
            s.discard_owed as u32 <= held,
            "seat {} owes {} cards but holds {held}",
            s.current,
            s.discard_owed
        );
        assert!(
            held - s.discard_owed as u32 >= HAND_LIMIT.div_ceil(2),
            "seat {} would keep fewer than half of the hand limit",
            s.current
        );
    }

    // P19: the indices stored in the state address something that exists.
    assert!(
        (s.robber as usize) < N_HEXES,
        "robber on hex {}, which does not exist",
        s.robber
    );
    assert!((s.current as usize) < N_PLAYERS);
    for (r, &stock) in s.bank.iter().enumerate() {
        assert!(stock <= 19, "bank holds {stock} of resource {r}");
    }
    for (k, (&left, &initial)) in s.dev_deck.iter().zip(DEV_DECK_START.iter()).enumerate() {
        assert!(left <= initial, "dev deck holds {left} of kind {k}");
    }

    // The actor is the turn owner outside the discard phase.
    if s.phase != Phase::Discard {
        assert_eq!(
            s.current,
            turn_owner(s.turn),
            "only discarding may hand control to another seat"
        );
        assert_eq!(
            s.discard_owed, 0,
            "a debt of cards outside the discard phase"
        );
    }
}

// ---------------------------------------------------------------------------
// Proptest configuration
// ---------------------------------------------------------------------------

/// The action-choice tape each property test plays back.
///
/// `drive` cycles it (`choices[i % len]`), so a short tape means a *periodic*
/// game: at 63 entries a 970-action game replays the same cycle fifteen times.
/// 256 keeps proptest's shrinking useful while making the repeat rare enough
/// that it is not the thing bounding coverage — the per-case board and state
/// seeds are.
pub fn choices_strategy() -> impl Strategy<Value = Vec<u16>> {
    prop::collection::vec(any::<u16>(), 1..256)
}

/// A deterministic choice tape of `len` entries, for the tests that are not
/// proptests but still need a tape long enough not to cycle.
///
/// `drive` replays `choices[i % len]`, so a tape shorter than the game makes the
/// game periodic. Uses the engine's own generator so the tape is reproducible
/// from the seed and needs no dependency.
pub fn tape(seed: u64, len: usize) -> Vec<u16> {
    let mut s = catan_core::rng::seed_state(seed);
    (0..len)
        .map(|_| catan_core::rng::next_u32(&mut s) as u16)
        .collect()
}

/// A per-case seed, deliberately not shrinkable.
///
/// Shrinking a seed does not give a simpler game, it gives a *different* one,
/// so proptest would spend its whole budget replaying full games from unrelated
/// seeds and then report a "minimal" case that is nothing of the kind. The
/// regressions file this replaced was the evidence: both saved cases had
/// "shrunk" to untouched 64-bit values. Only the choice tape is worth shrinking.
pub fn seed_strategy() -> impl Strategy<Value = u64> {
    any::<u64>().no_shrink()
}

/// Shared config: `cases` unless the environment overrides it, and a bounded
/// shrink.
///
/// `ProptestConfig::with_cases` overwrites whatever `PROPTEST_CASES` set, which
/// makes "run the suite ten times over" impossible without editing this file.
/// Deferring to the variable when it is present keeps that door open.
///
/// The shrink bound matters because every step replays a whole game against a
/// tape of up to 255 entries. Unbounded, one real failure is a CI job that runs
/// until the six-hour default kills it.
pub fn config(cases: u32) -> ProptestConfig {
    let mut c = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        c.cases = cases;
    }
    c.max_shrink_iters = 512;
    c.max_shrink_time = 60_000;
    c
}

/// A runner whose randomness is **pinned unless asked otherwise**.
///
/// Proptest seeds its runner from the operating system and nothing here pinned
/// it, so the same commit could be green on one run and red on the next. That is
/// a coverage feature and a merge-gate hazard at the same time, and it deserves
/// to be a decision rather than an accident: pinned for gating, and
/// `PROPTEST_UNPINNED=1` in a nightly job to do the exploring.
///
/// The properties take a runner rather than `proptest!`'s `#![proptest_config]`
/// because the macro builds its own runner and gives no way to seed it.
pub fn runner(cases: u32) -> proptest::test_runner::TestRunner {
    use proptest::test_runner::{RngAlgorithm, TestRng, TestRunner};
    let c = config(cases);
    if std::env::var_os("PROPTEST_UNPINNED").is_some() {
        TestRunner::new(c)
    } else {
        TestRunner::new_with_rng(c, TestRng::deterministic_rng(RngAlgorithm::ChaCha))
    }
}
