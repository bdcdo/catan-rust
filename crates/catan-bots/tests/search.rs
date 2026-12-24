//! The chance enumeration against the engine, the evaluator's contract, and
//! reproducibility.

mod common;

use std::time::Duration;

use catan_bots::bot::Kind;
use catan_bots::chance::{candidates, outcomes, resolve_discards};
use catan_bots::search::{ExpectiAlphaBetaBot, SoIsmctsBot, ValueFunctionBot};
use catan_bots::{Evaluator, HeuristicEvaluator, Search, ValueWeights};
use catan_core::action::{K_BUY_DEV, K_ROLL, K_STEAL_FROM};
use catan_core::{Action, Board, GameState, Phase, rules};
use catan_obs::ObserverView;

/// Equal in everything but the generator, which has no accessor.
fn same_position(a: &GameState, b: &GameState) -> bool {
    a.players == b.players
        && a.bank == b.bank
        && a.dev_deck == b.dev_deck
        && a.bought_this_turn == b.bought_this_turn
        && a.phase == b.phase
        && a.current == b.current
        && a.turn == b.turn
        && a.turn_flags == b.turn_flags
        && a.discard_owed == b.discard_owed
        && a.robber == b.robber
        && a.largest_army == b.largest_army
        && a.longest_road_holder == b.longest_road_holder
}

/// Whatever the engine does when it rolls, draws or steals has to be one of the
/// enumerated outcomes, and the odds have to add up.
#[test]
fn enumerated_outcomes_cover_what_the_engine_does() {
    let mut checked = [0u32; 3];
    for (board, s) in common::positions(30, 3) {
        let la = rules::generate(&s);
        for a in candidates(&s, &la) {
            let slot = match a.kind() {
                K_ROLL => 0,
                K_BUY_DEV => 1,
                K_STEAL_FROM => 2,
                _ => continue,
            };
            // As the victim's own seat the steal odds are the victim's hand,
            // which is what the engine uses.
            let observer = if slot == 2 { a.arg() } else { s.current };
            let all = outcomes(&s, &board, a, observer);
            let total: f64 = all.iter().map(|(p, _)| p).sum();
            assert!((total - 1.0).abs() < 1e-9, "{a:?} odds sum to {total}");

            let mut real = s;
            rules::apply(&mut real, &board, a);
            resolve_discards(&mut real, &board);
            // A buy may move a card between a rival and the deck to deal a kind
            // the world had put out of reach; compare what the buyer sees.
            let found = all.iter().any(|(_, o)| {
                if slot == 1 {
                    o.players[s.current as usize] == real.players[s.current as usize]
                        && o.bank == real.bank
                        && o.phase == real.phase
                } else {
                    same_position(o, &real)
                }
            });
            assert!(found, "{a:?} led somewhere not enumerated");
            checked[slot] += 1;
        }
    }
    assert!(
        checked.iter().all(|&n| n > 20),
        "too few cases: {checked:?}"
    );
}

/// The thief's own cards are not among those it can take.
#[test]
fn a_steal_between_rivals_draws_only_from_the_others() {
    let board = Board::shuffled(1);
    let mut s = GameState::new(1, &board);
    (s.current, s.phase) = (1, Phase::Steal);
    s.players[1].hand = [0, 0, 0, 0, 2];
    s.players[2].hand = [0, 0, 0, 1, 0];
    s.bank = [19, 19, 19, 18, 17];
    let all = outcomes(&s, &board, Action::new(K_STEAL_FROM, 2), 0);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].1.players[1].hand, [0, 0, 0, 1, 2]);
}

#[test]
fn evaluations_are_distributions() {
    let mut eval = HeuristicEvaluator::default();
    for (board, s) in common::positions(5, 5) {
        let la = rules::generate(&s);
        let e = eval.evaluate(&ObserverView::of(&s, s.current), &board, &la);
        assert_eq!(e.priors.len(), la.count() as usize);
        assert!((e.priors.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((e.value.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(e.value.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}

#[test]
fn every_bot_is_deterministic_under_a_seed() {
    for (i, (board, s)) in common::positions(3, 29).into_iter().enumerate() {
        let la = rules::generate(&s);
        let view = ObserverView::of(&s, s.current);
        for kind in Kind::ALL {
            let first = kind.build(i as u64).decide(&view, &board, &la);
            assert!(first < la.count());
            assert_eq!(
                first,
                kind.build(i as u64).decide(&view, &board, &la),
                "{} at position {i}",
                kind.name()
            );
        }
    }
    assert_eq!(common::positions(1, 1)[0].1.phase, Phase::SetupSettlement);
}

/// With no time at all, each search still finishes its smallest unit of work.
#[test]
fn a_spent_time_budget_leaves_depth_one_and_one_iteration() {
    for (board, s) in common::positions(2, 29) {
        let la = rules::generate(&s);
        let view = ObserverView::of(&s, s.current);

        let mut timed = ExpectiAlphaBetaBot::new(5);
        timed.time_budget = Some(Duration::ZERO);
        let mut shallow = ExpectiAlphaBetaBot::new(5);
        shallow.depth = 1;
        assert_eq!(
            timed.decide(&view, &board, &la),
            shallow.decide(&view, &board, &la)
        );

        let mut timed = SoIsmctsBot::new(5, HeuristicEvaluator::default());
        timed.config.time_budget = Some(Duration::ZERO);
        let mut single = SoIsmctsBot::new(5, HeuristicEvaluator::default());
        single.config.iterations = 1;
        assert_eq!(
            timed.decide(&view, &board, &la),
            single.decide(&view, &board, &la)
        );
    }
}

/// A network would be an `Evaluator`, so one has to fit every search.
#[test]
fn an_evaluator_drives_the_scalar_searches_too() {
    let (board, s) = common::positions(1, 1).swap_remove(40);
    let la = rules::generate(&s);
    let view = ObserverView::of(&s, s.current);
    let eval = HeuristicEvaluator::default;
    let one_ply = ValueFunctionBot::new(1, eval()).decide(&view, &board, &la);
    let two_ply = ExpectiAlphaBetaBot::with_scorer(1, eval()).decide(&view, &board, &la);
    assert!(one_ply < la.count() && two_ply < la.count());
}

#[test]
fn weights_round_trip_through_a_vector() {
    let w = ValueWeights::CATANATRON_CONTENDER;
    assert_eq!(ValueWeights::from_array(w.to_array()), w);
    assert_eq!(ValueWeights::NAMES.len(), w.to_array().len());
}
