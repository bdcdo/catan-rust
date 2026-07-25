//! Property tests over reachable states.
//!
//! The generator drives real games rather than fabricating `GameState` values.
//! An `Arbitrary<GameState>` would spend all its time in states the rules can
//! never produce, and would say nothing about the ones they can.
//!
//! The centrepiece is `generate_equals_filter`. Everything about this engine's
//! speed rests on generating legal actions directly from bitmasks instead of
//! enumerating and filtering, and that is only safe if a slow, obvious,
//! independently written filter agrees with it at every action of every game. The
//! filter, the invariant battery and the driver live in `tests/common`, so the
//! other integration tests can use them too.
//!
//! **The randomness is pinned.** These used to run against a runner proptest
//! seeded from the operating system, so the same commit could be green on one run
//! and red on the next: a coverage feature and a merge-gate hazard at the same
//! time. `common::runner` pins it, and `PROPTEST_UNPINNED=1` in a nightly job is
//! what does the exploring. `PROPTEST_CASES` still scales the case counts on top
//! of either.

mod common;

use std::collections::BTreeSet;

use catan_core::action::*;
use catan_core::board::Board;
use catan_core::rules;
use catan_core::sim::MAX_ACTIONS;
use catan_core::state::{N_PLAYERS, Phase};
use catan_core::topology::*;
use common::*;
use proptest::prelude::*;

/// The three parameters every property here takes: a game seed, a board seed and
/// a choice tape.
fn case() -> impl Strategy<Value = (u64, u64, Vec<u16>)> {
    (seed_strategy(), seed_strategy(), choices_strategy())
}

/// P1. The single most valuable test here: it is what makes
/// "generate, never filter" safe to rely on.
#[test]
fn generate_equals_filter() {
    runner(64)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            let mut checked = 0u32;
            drive(seed, &choices, &board, |s, la| {
                let fast: BTreeSet<Action> = la.to_vec().into_iter().collect();
                let slow = reference_legal_actions(s, &board);
                assert_eq!(
                    fast, slow,
                    "generation disagreed with the reference filter in {:?}",
                    s.phase
                );
                checked += 1;
            });
            prop_assert!(checked > 50, "the game ended before exercising much");
            Ok(())
        })
        .unwrap();
}

/// P2 through P7 and P16 through P19, at every action of every game.
#[test]
fn invariants_hold_throughout() {
    runner(96)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            let (end, _) = drive(seed, &choices, &board, |s, _| check_invariants(s, &board));
            check_invariants(&end, &board);
            Ok(())
        })
        .unwrap();
}

/// P9 and P10: games terminate, and no reachable state is a dead end.
#[test]
fn games_terminate_without_deadlock() {
    runner(96)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            let (end, actions) = drive(seed, &choices, &board, |_, la| {
                assert!(la.count() > 0);
            });
            prop_assert!(
                actions < MAX_ACTIONS,
                "game did not finish in {actions} actions"
            );
            prop_assert_eq!(end.phase, Phase::GameOver);
            prop_assert!(rules::victory::winner(&end).is_some());
            prop_assert_eq!(
                rules::generate(&end).count(),
                0,
                "a finished game offers no actions"
            );
            Ok(())
        })
        .unwrap();
}

/// P13: every generated action is a kind the phase actually admits.
#[test]
fn generated_kinds_match_the_phase() {
    runner(96)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            drive(seed, &choices, &board, |s, la| {
                let allowed = PHASE_KINDS[s.phase.index()];
                for a in la.to_vec() {
                    assert!(
                        allowed & (1 << a.kind()) != 0,
                        "kind {} is not legal in {:?}",
                        a.kind(),
                        s.phase
                    );
                    assert!(la.contains(a), "{a:?} enumerated but not contained");
                }
            });
            Ok(())
        })
        .unwrap();
}

/// P8: same seed and same choices give the same game, every time.
#[test]
fn replay_is_deterministic() {
    runner(96)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            let (a, na) = drive(seed, &choices, &board, |_, _| {});
            let (b, nb) = drive(seed, &choices, &board, |_, _| {});
            prop_assert_eq!(na, nb);
            prop_assert_eq!(a.fingerprint(), b.fingerprint());
            prop_assert!(a == b);
            Ok(())
        })
        .unwrap();
}

/// P15: `select` is injective, so the enumeration never offers the same action
/// twice.
///
/// Note what is *not* asserted: distinct actions leading to distinct successors.
/// Monopoly on two resources that nobody holds is a genuine counterexample — both
/// name a different card and both change nothing. So successor-distinctness is
/// checked only for the placement phases, where a duplicate really would mean a
/// bug in the masks.
///
/// The successor check used to be gated on `2..=40` actions, which excluded the
/// opening `SetupSettlement` at 54 — the phase with the largest mask in the game,
/// and therefore the one where a mask bug is likeliest. The bound now covers it,
/// and the property asserts it was reached.
#[test]
fn select_is_injective() {
    runner(48)
        .run(&case(), |(seed, board_seed, choices)| {
            let board = Board::shuffled(board_seed);
            let mut saw_full_opening = false;
            drive(seed, &choices, &board, |s, la| {
                let n = la.count();
                let listed = la.to_vec();
                assert_eq!(listed.len(), n as usize);
                let unique: BTreeSet<Action> = listed.iter().copied().collect();
                assert_eq!(
                    unique.len(),
                    n as usize,
                    "duplicate action in {:?}",
                    s.phase
                );

                let placement = matches!(
                    s.phase,
                    Phase::SetupSettlement
                        | Phase::SetupRoad
                        | Phase::MoveRobber
                        | Phase::RoadBuilding1
                        | Phase::RoadBuilding2
                );
                if !placement || !(2..=N_INTERSECTIONS as u32).contains(&n) {
                    return;
                }
                if s.phase == Phase::SetupSettlement && n == N_INTERSECTIONS as u32 {
                    saw_full_opening = true;
                }
                let mut seen = BTreeSet::new();
                for k in 0..n {
                    let mut next = *s;
                    rules::apply(&mut next, &board, la.select(k));
                    assert!(
                        seen.insert(next.fingerprint()),
                        "two placements produced the same successor in {:?}",
                        s.phase
                    );
                }
            });
            // Every game opens on an empty board, so the widened bound must have
            // reached the 54-action case. Without this the widening could be
            // undone by a later edit to the range and nothing would notice.
            prop_assert!(saw_full_opening, "the 54-action opening was not exercised");
            Ok(())
        })
        .unwrap();
}

/// P12: the check-ratio bound, asserted inside `generate` itself.
///
/// The tape used to be six entries long, which `drive` cycles — so a ~960-action
/// game replayed the same six choices about 160 times, while the documentation of
/// `choices_strategy` says even 63 entries is too few. It is now a full-length
/// tape per board.
#[cfg(debug_assertions)]
#[test]
fn check_ratio_bound_holds_over_full_games() {
    // A board per seed: the worst case for the bound is a hand of five
    // resources against a player holding several 2:1 ports, and that is a
    // layout question. On one fixed board it may simply never come up.
    for seed in 0..25u64 {
        let board = Board::shuffled(seed);
        let tape = tape(seed, 256);
        catan_core::counters::reset();
        let (_end, actions) = drive(seed, &tape, &board, |_, _| {});
        assert_eq!(
            catan_core::counters::generate_calls(),
            actions as u64,
            "generate must be called exactly once per action"
        );
    }
}

/// Every seat wins roughly a quarter of the time under uniform random play. A
/// seat bias here would mean a turn-order bug, which is exactly the sort of thing
/// that makes an A/B result meaningless.
///
/// Across eight layouts rather than on `Board::standard`, whose desert is always
/// the centre hex — the easiest possible robber start. A bias that only showed on
/// an off-centre desert would have been invisible.
#[test]
fn no_seat_has_an_implausible_advantage() {
    let mut wins = [0u64; N_PLAYERS];
    let mut games = 0u64;
    for board_seed in 0..8u64 {
        let board = Board::shuffled(board_seed);
        let stats = catan_core::sim::play_many(
            board_seed * 1000 + 1,
            50,
            &board,
            catan_core::policy::RandomPolicy::seats,
        );
        assert_eq!(stats.stalemates, 0);
        games += stats.games;
        for (p, &w) in stats.winners.iter().enumerate() {
            wins[p] += w;
        }
    }
    assert_eq!(games, 400);
    for (p, &w) in wins.iter().enumerate() {
        let rate = w as f64 / games as f64;
        assert!(
            (0.15..0.35).contains(&rate),
            "seat {p} won {:.1}% of {games} games across 8 layouts",
            rate * 100.0
        );
    }
}
