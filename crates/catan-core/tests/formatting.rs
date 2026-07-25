//! The `Debug` impls, and `Board::default`.
//!
//! These were all zero-covered, and for one reason: every `{a:?}` in the crate is
//! inside an assertion message, and Rust evaluates those lazily. So the only code
//! that formatted an `Action` was code that ran when a test was already failing —
//! which meant the diagnostics the whole suite reads its failures through had
//! themselves never been executed. A `Debug` impl that panics or misformats is
//! only discovered at the exact moment you least want a second bug.
//!
//! `Action`'s impl is hand-written and has three branches plus two out-of-range
//! fallbacks, so it is the one that actually needed testing.

use catan_core::action::*;
use catan_core::board::Board;
use catan_core::cards::{N_RESOURCES, RESOURCE_NAMES};
use catan_core::legal::LegalActions;
use catan_core::state::{N_PHASES, PHASE_NAMES, Phase};

/// Arity-one kinds print their name alone.
#[test]
fn a_nullary_action_prints_just_its_name() {
    assert_eq!(format!("{:?}", Action::new(K_ROLL, 0)), "roll");
    assert_eq!(format!("{:?}", Action::new(K_END_TURN, 0)), "end_turn");
    // The argument is not shown, because for these kinds it carries nothing.
    assert_eq!(format!("{:?}", Action::new(K_ROLL, 7)), "roll");
}

/// Kinds with an argument print it.
#[test]
fn a_placement_prints_its_target() {
    assert_eq!(
        format!("{:?}", Action::new(K_BUILD_SETTLEMENT, 20)),
        "settlement(20)"
    );
    assert_eq!(format!("{:?}", Action::new(K_BUILD_ROAD, 71)), "road(71)");
    assert_eq!(format!("{:?}", Action::new(K_MOVE_ROBBER, 9)), "robber(9)");
}

/// A maritime trade prints both sides by name, which is its own branch.
#[test]
fn a_trade_prints_both_resources() {
    for give in 0..N_RESOURCES as u8 {
        for get in 0..N_RESOURCES as u8 {
            if give == get {
                continue; // never legal, and never generated
            }
            let a = Action::trade(give, get);
            assert_eq!(
                format!("{a:?}"),
                format!(
                    "trade({}->{})",
                    RESOURCE_NAMES[give as usize], RESOURCE_NAMES[get as usize]
                )
            );
        }
    }
}

/// Every kind formats without panicking, and none of them formats as empty.
#[test]
fn every_kind_has_a_name() {
    for kind in 0..N_KINDS as u8 {
        let text = format!("{:?}", Action::new(kind, 3));
        assert!(!text.is_empty(), "kind {kind} formatted as nothing");
        assert!(
            !text.starts_with('?'),
            "kind {kind} is in the space but has no name: {text}"
        );
    }
}

/// A kind outside the space still formats, rather than panicking.
///
/// `Action::new` is public and will build whatever it is handed, so the two
/// `unwrap_or` fallbacks in the impl are reachable — and a `Debug` that indexes
/// out of bounds while a test is already failing is the worst possible time to
/// find out.
#[test]
fn a_kind_outside_the_space_formats_as_unknown() {
    let bogus = Action::new(N_KINDS as u8, 0);
    assert_eq!(format!("{bogus:?}"), "?");
    // The arity fallback is 1, so no argument is printed even though one is set.
    let bogus = Action::new(N_KINDS as u8 + 4, 9);
    assert_eq!(format!("{bogus:?}"), "?");
}

#[test]
fn actions_order_and_compare() {
    // The derived `Ord` is what puts actions in a `BTreeSet` in the reference
    // filter; `PartialOrd` comes with it and had no caller.
    let a = Action::new(K_BUILD_SETTLEMENT, 1);
    let b = Action::new(K_BUILD_SETTLEMENT, 2);
    assert!(a < b);
    assert!(b > a);
    assert!(a <= a);
    assert!(a >= a);
    assert_eq!(a.min(b), a);
    assert_eq!(a, Action::new(K_BUILD_SETTLEMENT, 1));
    assert_ne!(a, b);
}

#[test]
fn the_legal_set_and_the_phase_format() {
    let la = LegalActions::EMPTY;
    let text = format!("{la:?}");
    assert!(text.contains("LegalActions"), "{text}");
    assert!(text.contains("settlements"), "{text}");

    // `Phase`'s derived Debug is what every panic message in `apply` names the
    // phase with.
    assert_eq!(format!("{:?}", Phase::Main), "Main");
    for p in 0..N_PHASES {
        let phase = [
            Phase::SetupSettlement,
            Phase::SetupRoad,
            Phase::Roll,
            Phase::Discard,
            Phase::MoveRobber,
            Phase::Steal,
            Phase::Main,
            Phase::RoadBuilding1,
            Phase::RoadBuilding2,
            Phase::YearOfPlenty1,
            Phase::YearOfPlenty2,
            Phase::Monopoly,
            Phase::GameOver,
        ][p];
        assert_eq!(phase.index(), p);
        assert!(!format!("{phase:?}").is_empty());
        // The short names the CLI prints are indexed by the same number.
        assert!(!PHASE_NAMES[p].is_empty());
    }
}

#[test]
fn stats_and_outcome_clone_compare_and_format() {
    let board = Board::standard();
    let mut stats = catan_core::sim::Stats::default();
    let out = catan_core::sim::play_game(
        3,
        &board,
        &mut catan_core::policy::RandomPolicy::seats(3),
        &mut stats,
    );

    let copy = stats.clone();
    assert_eq!(copy, stats);
    assert!(format!("{stats:?}").contains("games"));

    let dup = out;
    assert_eq!(dup, out);
    assert!(format!("{out:?}").contains("winner"));
}

/// `Board::default` is `Board::standard`, and nothing called it.
#[test]
fn the_default_board_is_the_standard_one() {
    let d = Board::default();
    let s = Board::standard();
    assert_eq!(d.desert, s.desert);
    assert_eq!(d.hex_resource, s.hex_resource);
    assert_eq!(d.hex_number, s.hex_number);
    assert_eq!(d.port_kind, s.port_kind);
    assert_eq!(d.port_masks, s.port_masks);

    // And `Clone`, which also had no caller.
    let cloned = d.clone();
    assert_eq!(cloned.hex_resource, d.hex_resource);
}

#[test]
fn a_policy_can_be_cloned() {
    // Cloning a policy is how an A/B harness gives two arms the same starting
    // stream at M6; the impl existed with nothing exercising it.
    let mut a = catan_core::policy::RandomPolicy::new(5);
    let mut b = a.clone();
    let board = Board::standard();
    let s = catan_core::state::GameState::new(1, &board);
    let la = catan_core::rules::generate(&s);
    let n = la.count();
    use catan_core::policy::Policy;
    assert_eq!(
        a.choose(&s, &board, &la, n),
        b.choose(&s, &board, &la, n),
        "a clone must continue the same stream"
    );
}
