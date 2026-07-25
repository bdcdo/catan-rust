//! Property tests over reachable states.
//!
//! The generator drives real games rather than fabricating `GameState` values.
//! An `Arbitrary<GameState>` would spend all its time in states the rules can
//! never produce, and would say nothing about the ones they can.
//!
//! The centrepiece is `generate_equals_filter`. Everything about this engine's
//! speed rests on generating legal actions directly from bitmasks instead of
//! enumerating and filtering, and that is only safe if a slow, obvious,
//! independently written filter agrees with it at every decision of every game.

use std::collections::BTreeSet;

use catan_core::action::*;
use catan_core::board::{Board, N_PORT_KINDS};
use catan_core::cards::*;
use catan_core::legal::LegalActions;
use catan_core::rules;
use catan_core::sim::MAX_ACTIONS;
use catan_core::state::{GameState, N_PLAYERS, NO_HOLDER, Phase, PlayerState, flags, turn_owner};
use catan_core::topology::*;
use proptest::prelude::*;

// ---------------------------------------------------------------------------
// An independent, deliberately slow legality filter.
//
// It brute-forces the entire action space with predicates recomputed from the
// raw player bitboards. In particular it never reads `s.blocked`,
// `s.occupied`, `road_ends` or `ports` — the incremental fields it exists to
// cross-check.
// ---------------------------------------------------------------------------

fn occupied_ref(s: &GameState) -> u64 {
    s.players
        .iter()
        .fold(0, |a, p| a | p.settlements | p.cities)
}

fn blocked_ref(s: &GameState) -> u64 {
    let occ = occupied_ref(s);
    let mut out = occ;
    for (v, &neighbours) in NEIGHBOR_MASK.iter().enumerate() {
        if occ & (1u64 << v) != 0 {
            out |= neighbours;
        }
    }
    out
}

fn all_roads_ref(s: &GameState) -> u128 {
    s.players.iter().fold(0, |a, p| a | p.roads)
}

/// Intersections touched by one of `me`'s roads, recomputed edge by edge.
fn road_vertices_ref(me: &PlayerState) -> u64 {
    let mut out = 0u64;
    for (e, &(a, b)) in EDGE_ENDS.iter().enumerate() {
        if me.roads & (1u128 << e) != 0 {
            out |= (1u64 << a) | (1u64 << b);
        }
    }
    out
}

/// Port access recomputed from the board and the player's buildings.
fn ports_ref(s: &GameState, board: &Board, p: usize) -> u8 {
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
/// Derived from the port bits rather than from `PlayerState::trade_rates`, so
/// the two can disagree. That matters more here than in most of this file: the
/// engine used to emit only the best rate and this reference mirrored the
/// choice, so a divergence in the *rule* was invisible to the property.
///
/// Not an interval — a 2:1 port for `r` with no generic port allows 2 and 4 and
/// not 3.
fn rates_ref(ports: u8, r: usize) -> Vec<u8> {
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
fn road_ok_ref(s: &GameState, p: usize, e: usize) -> bool {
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

fn reference_legal_actions(s: &GameState, board: &Board) -> BTreeSet<Action> {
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
            // One action per resource still held: the player chooses the cards.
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
                            // The encoding spelled out rather than borrowed from
                            // `Action::trade`, so a mistake in it cannot be
                            // mirrored on both sides of this comparison.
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
// Driving a game
// ---------------------------------------------------------------------------

/// Play a game, calling `hook` before every action.
fn drive<F>(seed: u64, choices: &[u16], board: &Board, mut hook: F) -> (GameState, u32)
where
    F: FnMut(&GameState, &LegalActions),
{
    let mut s = GameState::new(seed, board);
    let mut i = 0usize;
    let mut decisions = 0u32;
    while s.phase != Phase::GameOver && decisions < MAX_ACTIONS {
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
        decisions += 1;
    }
    (s, decisions)
}

/// Every structural invariant that must hold in every reachable state.
fn check_invariants(s: &GameState, board: &Board) {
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
    let (occ, blk) = s.recompute_occupancy();
    assert_eq!(s.occupied, occ, "occupied drifted");
    assert_eq!(s.blocked, blk, "blocked drifted");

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
    } else {
        assert!(s.discard_owed > 0, "the discard phase with nothing owed");
        assert!(
            s.discard_owed as u32 <= s.players[s.current as usize].hand_size(),
            "owes {} cards but holds {}",
            s.discard_owed,
            s.players[s.current as usize].hand_size()
        );
    }
}

/// The action-choice tape each property test plays back.
///
/// `drive` cycles it (`choices[i % len]`), so a short tape means a *periodic*
/// game: at 63 entries a 970-decision game replays the same cycle fifteen
/// times. 256 keeps proptest's shrinking useful while making the repeat rare
/// enough that it is not the thing bounding coverage — the per-case board and
/// state seeds are.
fn choices_strategy() -> impl Strategy<Value = Vec<u16>> {
    prop::collection::vec(any::<u16>(), 1..256)
}

/// A per-case seed, deliberately not shrinkable.
///
/// Shrinking a seed does not give a simpler game, it gives a *different* one,
/// so proptest would spend its whole budget replaying full games from unrelated
/// seeds and then report a "minimal" case that is nothing of the kind. The
/// regressions file this replaced was the evidence: both saved cases had
/// "shrunk" to untouched 64-bit values. Only the choice tape is worth shrinking.
fn seed_strategy() -> impl Strategy<Value = u64> {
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
fn config(cases: u32) -> ProptestConfig {
    let mut c = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        c.cases = cases;
    }
    c.max_shrink_iters = 512;
    c.max_shrink_time = 60_000;
    c
}

// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(config(24))]

    /// P1. The single most valuable test here: it is what makes
    /// "generate, never filter" safe to rely on.
    #[test]
    fn generate_equals_filter(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        let mut checked = 0u32;
        drive(seed, &choices, &board, |s, la| {
            let fast: BTreeSet<Action> = la.to_vec().into_iter().collect();
            let slow = reference_legal_actions(s, &board);
            assert_eq!(
                fast, slow,
                "generation disagreed with the reference filter in {:?}", s.phase
            );
            checked += 1;
        });
        prop_assert!(checked > 50, "the game ended before exercising much");
    }
}

proptest! {
    #![proptest_config(config(48))]

    /// P2 through P7, at every decision of every game.
    #[test]
    fn invariants_hold_throughout(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        let (end, _) = drive(seed, &choices, &board, |s, _| check_invariants(s, &board));
        check_invariants(&end, &board);
    }

    /// P9 and P10: games terminate, and no reachable state is a dead end.
    #[test]
    fn games_terminate_without_deadlock(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        let (end, decisions) = drive(seed, &choices, &board, |_, la| {
            assert!(la.count() > 0);
        });
        prop_assert!(decisions < MAX_ACTIONS, "game did not finish in {decisions} actions");
        prop_assert_eq!(end.phase, Phase::GameOver);
        prop_assert!(rules::victory::winner(&end).is_some());
        prop_assert_eq!(rules::generate(&end).count(), 0, "a finished game offers no actions");
    }

    /// P13: every generated action is a kind the phase actually admits.
    #[test]
    fn generated_kinds_match_the_phase(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        drive(seed, &choices, &board, |s, la| {
            let allowed = PHASE_KINDS[s.phase.index()];
            for a in la.to_vec() {
                assert!(
                    allowed & (1 << a.kind()) != 0,
                    "kind {} is not legal in {:?}", a.kind(), s.phase
                );
                assert!(la.contains(a), "{a:?} enumerated but not contained");
            }
        });
    }

    /// P8: same seed and same choices give the same game, every time.
    #[test]
    fn replay_is_deterministic(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        let (a, da) = drive(seed, &choices, &board, |_, _| {});
        let (b, db) = drive(seed, &choices, &board, |_, _| {});
        prop_assert_eq!(da, db);
        prop_assert_eq!(a.fingerprint(), b.fingerprint());
        prop_assert!(a == b);
    }
}

proptest! {
    #![proptest_config(config(12))]

    /// P15: `select` is injective, so the enumeration never offers the same
    /// action twice.
    ///
    /// Note what is *not* asserted: distinct actions leading to distinct
    /// successors. Monopoly on two resources that nobody holds is a genuine
    /// counterexample — both name a different card and both change nothing. So
    /// successor-distinctness is checked only for the placement phases, where a
    /// duplicate really would mean a bug in the masks.
    #[test]
    fn select_is_injective(seed in seed_strategy(), board_seed in seed_strategy(), choices in choices_strategy()) {
        let board = Board::shuffled(board_seed);
        drive(seed, &choices, &board, |s, la| {
            let n = la.count();
            let listed = la.to_vec();
            assert_eq!(listed.len(), n as usize);
            let unique: BTreeSet<Action> = listed.iter().copied().collect();
            assert_eq!(unique.len(), n as usize, "duplicate action in {:?}", s.phase);

            let placement = matches!(
                s.phase,
                Phase::SetupSettlement
                    | Phase::SetupRoad
                    | Phase::MoveRobber
                    | Phase::RoadBuilding1
                    | Phase::RoadBuilding2
            );
            if !placement || !(2..=40).contains(&n) {
                return;
            }
            let mut seen = BTreeSet::new();
            for k in 0..n {
                let mut next = *s;
                rules::apply(&mut next, &board, la.select(k));
                assert!(
                    seen.insert(next.fingerprint()),
                    "two placements produced the same successor in {:?}", s.phase
                );
            }
        });
    }
}

/// P12: the check-ratio bound, asserted inside `generate` itself. Running a
/// full game in a debug build exercises it a few thousand times; this test
/// exists so the bound is visible in the suite rather than only implied.
#[cfg(debug_assertions)]
#[test]
fn check_ratio_bound_holds_over_full_games() {
    // A board per seed: the worst case for the bound is a hand of five
    // resources against a player holding several 2:1 ports, and that is a
    // layout question. On one fixed board it may simply never come up.
    for seed in 0..25u64 {
        let board = Board::shuffled(seed);
        catan_core::counters::reset();
        let (_end, decisions) = drive(seed, &[7, 3, 11, 2, 29, 5], &board, |_, _| {});
        assert_eq!(
            catan_core::counters::generate_calls(),
            decisions as u64,
            "generate must be called exactly once per decision"
        );
    }
}

/// Every seat wins at roughly a quarter of the time under uniform random play.
/// A seat bias here would mean a turn-order bug, which is exactly the sort of
/// thing that makes an A/B result meaningless.
#[test]
fn no_seat_has_an_implausible_advantage() {
    let board = Board::standard();
    let mut policies = catan_core::policy::RandomPolicy::seats(20240101);
    let stats = catan_core::sim::play_many(1, 400, &board, &mut policies);
    assert_eq!(stats.stalemates, 0);
    for (p, rate) in stats.win_rates().iter().enumerate() {
        assert!(
            (0.15..0.35).contains(rate),
            "seat {p} won {:.1}% of 400 games",
            rate * 100.0
        );
    }
}
