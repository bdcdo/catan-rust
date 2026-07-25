//! What the engine does when it is handed something it cannot be handed.
//!
//! `apply` does not check legality — `generate` is the authority, and the playout
//! loop only ever feeds back what `generate` produced. That makes every one of
//! these arms unreachable in a correct build, and it used to make them invisible:
//! they said `debug_assert!(false, ..)`, so a release build handed a malformed
//! action silently did nothing and carried on. They now diverge in both profiles,
//! which is why every test here works with or without debug assertions.
//!
//! Two reasons this is worth having beyond the coverage number:
//!
//! * it is the only executable statement of the `generate`/`apply` contract. The
//!   preconditions were written down in assertion strings that nothing had ever
//!   evaluated;
//! * the messages themselves are part of the interface. A release build that
//!   reached the empty-action-set path used to report
//!   `index out of bounds: the len is 18 but the index is 64` from three levels
//!   below the actual bug.

mod common;

use catan_core::action::*;
use catan_core::board::{Board, N_PORT_KINDS};
use catan_core::cards::*;
use catan_core::legal::{LegalActions, flag_of};
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, Phase, PlayerState, SETUP_TURNS};
use catan_core::topology::*;
use common::*;

/// A seat in `Main` with the dice already thrown.
fn in_main() -> (Board, GameState) {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = catan_core::state::flags::ROLLED;
    (b, s)
}

// ---------------------------------------------------------------------------
// apply: an action the phase does not admit
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "action kind 0 is not legal in Roll")]
fn a_build_in_the_roll_phase_is_rejected() {
    let (b, mut s) = about_to_roll_holding(KNIGHT);
    rules::apply(&mut s, &b, Action::new(K_BUILD_SETTLEMENT, 0));
}

#[test]
#[should_panic(expected = "is not legal in Main")]
fn a_roll_in_the_main_phase_is_rejected() {
    // The dice have been thrown; rolling again is not a thing the phase offers.
    let (b, mut s) = in_main();
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
}

#[test]
#[should_panic(expected = "is not legal in RoadBuilding1")]
fn a_roll_during_road_building_is_rejected() {
    let (b, mut s) = in_main();
    s.phase = Phase::RoadBuilding1;
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
}

#[test]
#[should_panic(expected = "is not legal in RoadBuilding2")]
fn the_second_road_building_step_names_itself() {
    // The two road-building phases share one arm, and the message has to name the
    // one control was actually in.
    let (b, mut s) = in_main();
    s.phase = Phase::RoadBuilding2;
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
}

#[test]
#[should_panic(expected = "is not legal in YearOfPlenty1")]
fn a_roll_during_year_of_plenty_is_rejected() {
    let (b, mut s) = in_main();
    s.phase = Phase::YearOfPlenty1;
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
}

#[test]
#[should_panic(expected = "is not legal in YearOfPlenty2")]
fn the_second_year_of_plenty_step_names_itself() {
    let (b, mut s) = in_main();
    s.phase = Phase::YearOfPlenty2;
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
}

#[test]
#[should_panic(expected = "is not legal in GameOver")]
fn an_action_after_the_game_ended_is_rejected() {
    let (b, mut s) = in_main();
    s.phase = Phase::GameOver;
    rules::apply(&mut s, &b, Action::new(K_END_TURN, 0));
}

#[test]
#[should_panic(expected = "bought a development card from an empty deck")]
fn buying_from_an_empty_deck_is_rejected() {
    let (b, mut s) = in_main();
    give(&mut s, 0, COST_DEV);
    // `generate` gates BUY_DEV on the deck having cards, so this can only be
    // reached by handing `apply` something generation would never have produced.
    for k in 0..N_DEV_KINDS {
        s.dev_deck[k] = 0;
    }
    rules::apply(&mut s, &b, Action::new(K_BUY_DEV, 0));
}

#[test]
#[should_panic(expected = "stole from a player with no cards")]
fn stealing_from_an_empty_hand_is_rejected() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    assert_eq!(s.players[1].hand, [0; N_RESOURCES]);
    rules::robber::steal(&mut s, 0, 1);
}

/// The whole set of illegal kinds per phase, so the contract is stated rather
/// than sampled.
///
/// `PHASE_KINDS` is the table `generate` is held to; this checks the other
/// direction — that `apply` rejects everything outside it — for the phases whose
/// dispatch has a catch-all arm.
#[test]
fn every_kind_outside_the_phase_table_is_rejected() {
    let mut checked = 0;
    for phase in [
        Phase::Roll,
        Phase::Main,
        Phase::RoadBuilding1,
        Phase::YearOfPlenty1,
    ] {
        let allowed = PHASE_KINDS[phase.index()];
        for kind in 0..N_KINDS as u8 {
            if allowed & (1 << kind) != 0 {
                continue;
            }
            let (b, mut s) = in_main();
            s.phase = phase;
            // Catch the panic rather than asserting on one arm at a time: this is
            // 40-odd cases and each needs its own unwind.
            let caught = std::panic::catch_unwind(move || {
                let mut s = s;
                rules::apply(&mut s, &b, Action::new(kind, 0));
            });
            assert!(
                caught.is_err(),
                "kind {kind} was accepted in {phase:?} but is not in its table"
            );
            checked += 1;
        }
    }
    assert!(checked > 30, "only {checked} kind/phase pairs were tried");
}

// ---------------------------------------------------------------------------
// Board::new: the six layout checks
//
// These are real `assert!`s, not debug assertions, so they fire in release too —
// `Board::new` is the boundary between "a layout somebody wrote down" and "a board
// the engine will trust for the rest of the game", and every rule downstream
// assumes it held. None of the six had a test.
// ---------------------------------------------------------------------------

/// The standard layout, as three arrays that can be perturbed one field at a
/// time.
fn standard_layout() -> ([u8; N_HEXES], [u8; N_HEXES], [u8; N_PORTS]) {
    let b = Board::standard();
    (b.hex_resource, b.hex_number, b.port_kind)
}

#[test]
fn the_standard_layout_is_accepted() {
    let (r, n, p) = standard_layout();
    let rebuilt = Board::new(r, n, p);
    assert_eq!(rebuilt.desert, Board::standard().desert);
    assert_eq!(rebuilt.roll_len, Board::standard().roll_len);
}

#[test]
#[should_panic(expected = "a standard board has exactly one desert")]
fn two_deserts_are_rejected() {
    let (mut r, mut n, p) = standard_layout();
    let other = (0..N_HEXES).find(|&h| r[h] != DESERT).unwrap();
    r[other] = DESERT;
    n[other] = 0; // otherwise the "only the desert has no number" check fires first
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "a standard board has a desert")]
fn a_board_with_no_desert_is_rejected() {
    let (mut r, mut n, p) = standard_layout();
    let desert = (0..N_HEXES).find(|&h| r[h] == DESERT).unwrap();
    r[desert] = WOOD;
    n[desert] = 8;
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "only the desert has no number")]
fn a_producing_hex_without_a_number_is_rejected() {
    let (r, mut n, p) = standard_layout();
    let producing = (0..N_HEXES).find(|&h| r[h] != DESERT).unwrap();
    n[producing] = 0;
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "invalid number token 7")]
fn the_robber_number_is_not_a_token() {
    // Seven is the robber, so no hex carries it — and it is inside `2..=12`, which
    // is why the check is a conjunction rather than a range test.
    let (r, mut n, p) = standard_layout();
    n[(0..N_HEXES).find(|&h| r[h] != DESERT).unwrap()] = 7;
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "invalid number token 13")]
fn a_number_outside_the_dice_range_is_rejected() {
    let (r, mut n, p) = standard_layout();
    n[(0..N_HEXES).find(|&h| r[h] != DESERT).unwrap()] = 13;
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "more than three hexes on the number")]
fn a_fourth_hex_on_one_number_is_rejected() {
    let (r, mut n, p) = standard_layout();
    // Three slots per roll is headroom; the standard board never exceeds two.
    let mut given = 0;
    for h in 0..N_HEXES {
        if r[h] != DESERT {
            n[h] = 8;
            given += 1;
            if given == 4 {
                break;
            }
        }
    }
    assert_eq!(given, 4);
    Board::new(r, n, p);
}

#[test]
#[should_panic(expected = "invalid port kind")]
fn a_port_kind_outside_the_table_is_rejected() {
    let (r, n, mut p) = standard_layout();
    p[0] = N_PORT_KINDS as u8;
    Board::new(r, n, p);
}

// ---------------------------------------------------------------------------
// Selecting an action a set does not contain
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "no legal action in this position")]
fn selecting_from_an_empty_set_says_so() {
    // The failure the issue describes: in release this used to surface as
    // `index out of bounds: the len is 18 but the index is 64`, because
    // `select_bit` returns 64 for an empty mask and the guard was a debug
    // assertion. Not reachable through any phase — every one has been traced —
    // but the diagnostic is what a future rules bug will be read through.
    let _ = LegalActions::EMPTY.select(0);
}

#[test]
#[should_panic(expected = "action index out of range: this set has 1")]
fn selecting_past_the_end_says_how_big_the_set_was() {
    let mut la = LegalActions::EMPTY;
    la.flags = 1 << catan_core::legal::flag::ROLL;
    assert_eq!(la.count(), 1);
    let _ = la.select(7);
}

// ---------------------------------------------------------------------------
// Malformed actions through the public predicates
// ---------------------------------------------------------------------------

/// `flag_of` maps an action argument onto a bit position, and two kinds can be
/// handed an argument that does not fit.
///
/// Unbounded, `CHOOSE_RESOURCE` with argument 5 landed on the first `STEAL_FROM`
/// bit — so `contains` reported a steal as legal when asked about a resource
/// choice — and `STEAL_FROM` with argument 19 asked `contains` to shift a `u32`
/// by 32, which is a panic in debug and nonsense in release.
#[test]
fn an_out_of_range_argument_maps_to_no_flag() {
    // In range, all of them.
    for r in 0..N_RESOURCES as u8 {
        assert!(flag_of(Action::new(K_CHOOSE_RESOURCE, r)).is_some());
    }
    for p in 0..N_PLAYERS as u8 {
        assert!(flag_of(Action::new(K_STEAL_FROM, p)).is_some());
    }
    // Out of range, none of them.
    for r in N_RESOURCES as u8..64 {
        assert_eq!(
            flag_of(Action::new(K_CHOOSE_RESOURCE, r)),
            None,
            "resource {r} does not exist"
        );
    }
    for p in N_PLAYERS as u8..64 {
        assert_eq!(flag_of(Action::new(K_STEAL_FROM, p)), None, "no seat {p}");
    }
    // And the kinds that live in a mask rather than a flag.
    for kind in [
        K_BUILD_SETTLEMENT,
        K_BUILD_CITY,
        K_BUILD_ROAD,
        K_MOVE_ROBBER,
        K_MARITIME_TRADE,
    ] {
        assert_eq!(flag_of(Action::new(kind, 0)), None);
    }
}

#[test]
fn contains_says_no_to_a_malformed_action() {
    let mut la = LegalActions::EMPTY;
    la.flags = u32::MAX; // every flag set, so a false answer can only come from the mapping
    assert!(la.contains(Action::new(K_CHOOSE_RESOURCE, 0)));
    // Would have aliased onto a steal bit and answered `true`.
    assert!(!la.contains(Action::new(K_CHOOSE_RESOURCE, 5)));
    // Would have shifted a u32 by 32.
    assert!(!la.contains(Action::new(K_STEAL_FROM, 19)));
    // And a kind that has no flag and no mask at all.
    assert!(!la.contains(Action::new(N_KINDS as u8, 0)));
}

// ---------------------------------------------------------------------------
// The setup-road frontier with nothing to attach to
// ---------------------------------------------------------------------------

/// `SetupRoad` is only ever entered directly after a settlement went up, so a
/// player with no settlement awaiting a road is not a reachable state.
///
/// It used to say so with `debug_assert!(false, ..)` and a `NONE` sentinel, which
/// left two lines dead in a debug build and two *different* lines dead in a
/// release build — the sentinel branch could only run once the assertion had been
/// compiled out. As an `Option` both arms are reachable, and the caller's
/// behaviour is now something a test can state.
#[test]
fn a_player_with_no_pending_settlement_has_no_setup_road() {
    let b = Board::standard();
    let s = GameState::new(1, &b);

    assert_eq!(
        rules::frontier::setup_pending_vertex(&PlayerState::EMPTY),
        None,
        "an empty player has no settlement awaiting a road"
    );
    assert_eq!(
        rules::frontier::setup_road_spots(&s, &PlayerState::EMPTY),
        0,
        "and therefore no legal setup road"
    );

    // A settlement with no road on it is the pending one.
    let mut me = PlayerState::EMPTY;
    me.settlements = 1u64 << 20;
    assert_eq!(rules::frontier::setup_pending_vertex(&me), Some(20));
    assert_eq!(
        rules::frontier::setup_road_spots(&s, &me),
        INTERSECTION_EDGE_MASK[20],
    );

    // Once every settlement has a road, there is nothing pending again.
    me.roads = INTERSECTION_EDGE_MASK[20] & (1u128 << INTERSECTION_EDGES[20][0]);
    assert_eq!(rules::frontier::setup_pending_vertex(&me), None);
    assert_eq!(rules::frontier::setup_road_spots(&s, &me), 0);
}

// ---------------------------------------------------------------------------
// The playout loop's guard on what a policy returns
// ---------------------------------------------------------------------------

/// A policy cannot fabricate an illegal move: it returns an index, and the index
/// is bounded.
///
/// The comment in `sim.rs` calls this load-bearing. It is a `debug_assert`, so
/// this only runs where those are live.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "policy chose index")]
fn a_policy_cannot_choose_past_the_end() {
    let b = Board::standard();
    let mut stats = catan_core::sim::Stats::default();
    catan_core::sim::play_game(1, &b, &mut OutOfRangePolicies, &mut stats);
}

/// The other half of the same contract: a forced position is not shown to the
/// policy at all.
///
/// `Discard` is the carve-out — it always has exactly one legal action and is
/// still counted as a decision, because which cards go is decided inside `apply`
/// and M3 has to turn that into a real choice. So the policy is consulted once
/// per decision *except* on discards, and `calls == decisions - discards`
/// exactly.
#[test]
fn the_policy_is_consulted_once_per_decision_except_on_discards() {
    let b = Board::standard();
    let mut stats = catan_core::sim::Stats::default();
    let mut pol = CountingPolicies::new(11);
    let out = catan_core::sim::play_game(11, &b, &mut pol, &mut stats);

    let discards = stats.phase_decisions[Phase::Discard.index()];
    assert!(discards > 0, "the game never reached a discard");
    assert_eq!(
        pol.calls,
        out.decisions as u64 - discards,
        "the policy was consulted {} times for {} decisions and {discards} discards",
        pol.calls,
        out.decisions
    );
    // And forced positions really were elided, or the identity above is vacuous.
    assert!(out.decisions < out.actions);
}
