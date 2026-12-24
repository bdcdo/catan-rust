//! `apply_observed` is `apply` plus a truthful description of it.

mod common;

use std::collections::HashSet;
use std::mem::{Discriminant, discriminant};

use catan_core::action::K_ROLL;
use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::event::{Event, apply_observed};
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::rules;
use catan_core::state::{GameState, Phase};
use catan_core::topology::{HEX_INTERSECTIONS, N_HEXES};
use catan_core::view::PlayerView;

#[test]
fn observing_a_game_does_not_change_it_and_the_log_is_true() {
    let mut kinds: HashSet<Discriminant<Event>> = HashSet::new();
    let mut rolls_that_paid = 0;
    for seed in 0..40 {
        let board = Board::shuffled(seed);
        let mut plain = GameState::new(seed, &board);
        let mut observed = plain;
        let mut policy = RandomPolicy::new(seed);
        let mut log = Vec::new();
        while plain.phase != Phase::GameOver {
            let legal = rules::generate(&plain);
            let view = PlayerView::new(&plain, plain.current);
            let a = legal.select(policy.choose(view, &board, &legal, legal.count()));
            let before = plain;
            log.clear();
            rules::apply(&mut plain, &board, a);
            apply_observed(&mut observed, &board, a, &mut |e| log.push(e));
            assert_eq!(plain.fingerprint(), observed.fingerprint(), "after {a:?}");

            let mut roll = None;
            assert!(log.len() <= 5);
            for &e in &log {
                kinds.insert(discriminant(&e));
                match e {
                    Event::DiceRolled { roll: n, .. } => roll = Some(n),
                    // The dice are read ahead of `apply`; production is the
                    // evidence that the reading was the roll it then made.
                    Event::Produced { cards, seat } if before.phase == Phase::Roll => {
                        let n = roll.expect("production without a roll");
                        rolls_that_paid += 1;
                        let p = &before.players[seat as usize];
                        for (r, &got) in cards.iter().enumerate() {
                            let owed: u32 = (0..N_HEXES)
                                .filter(|&h| {
                                    board.hex_number[h] == n
                                        && board.hex_resource[h] == r as u8
                                        && before.robber != h as u8
                                })
                                .map(|h| {
                                    (HEX_INTERSECTIONS[h] & p.settlements).count_ones()
                                        + 2 * (HEX_INTERSECTIONS[h] & p.cities).count_ones()
                                })
                                .sum();
                            assert!(u32::from(got) <= owed, "roll {n} paid {got} of {owed}");
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                before.phase == Phase::Roll && a.kind() == K_ROLL,
                roll.is_some()
            );
            if roll == Some(7) {
                assert!(matches!(plain.phase, Phase::Discard | Phase::MoveRobber));
            }
        }
    }
    assert!(rolls_that_paid > 1_000);
    assert_eq!(kinds.len(), 12, "some event kind never happened");
}

#[test]
fn only_the_two_parties_learn_a_stolen_card_and_only_the_buyer_a_bought_one() {
    let stolen = Event::Stole {
        thief: 1,
        victim: 3,
        resource: Some(ORE),
    };
    let bought = Event::DevBought {
        seat: 2,
        kind: Some(VICTORY_POINT),
    };
    for viewer in 0..4 {
        let shown = matches!(viewer, 1 | 3);
        assert_eq!(
            stolen.redacted_for(viewer),
            Event::Stole {
                thief: 1,
                victim: 3,
                resource: shown.then_some(ORE),
            }
        );
        assert_eq!(
            bought.redacted_for(viewer),
            Event::DevBought {
                seat: 2,
                kind: (viewer == 2).then_some(VICTORY_POINT),
            }
        );
    }
}
