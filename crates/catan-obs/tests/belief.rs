//! What the tracker claims must be true of the real hands.

// Indices name a resource, card kind or seat across parallel arrays.
#![allow(clippy::needless_range_loop)]

mod common;

use catan_core::cards::*;
use catan_core::event::Event;
use catan_obs::BeliefTracker;
use common::Game;

#[test]
fn every_claim_holds_at_every_ply() {
    let (mut uncertain, mut exact) = (0u64, 0u64);
    let mut worst_column = 0f32;
    for seed in 0..40 {
        let mut g = Game::new(seed);
        while g.step().is_some() {
            let s = &g.state;
            for tracker in &g.trackers {
                let me = tracker.seat() as usize;
                assert_eq!(tracker.turn(), s.turn);
                let mut column = [0f32; N_RESOURCES];
                for (p, player) in s.players.iter().enumerate() {
                    let h = tracker.hand(p as u8);
                    assert_eq!(u32::from(h.size), player.hand_size(), "size of {p}");
                    for (r, &truth) in player.hand.iter().enumerate() {
                        assert!(
                            h.min[r] <= truth && truth <= h.max[r],
                            "seed {seed} seat {me} on {p}: {truth} not in {}..={}",
                            h.min[r],
                            h.max[r]
                        );
                        assert!(h.expected[r] >= f32::from(h.min[r]) - 1e-3);
                        assert!(h.expected[r] <= f32::from(h.max[r]) + 1e-3);
                        if p == me {
                            assert_eq!((h.min[r], h.max[r]), (truth, truth));
                        } else {
                            column[r] += h.expected[r];
                            if h.min[r] < h.max[r] {
                                uncertain += 1;
                            } else {
                                exact += 1;
                            }
                        }
                    }
                    let sum: f32 = h.expected.iter().sum();
                    assert!(
                        (sum - f32::from(h.size)).abs() < 1e-2,
                        "{sum} != {}",
                        h.size
                    );

                    assert_eq!(u32::from(tracker.dev_count(p as u8)), player.dev_count());
                    let fresh: u8 = if s.owner() as usize == p {
                        s.bought_this_turn.iter().sum()
                    } else {
                        0
                    };
                    assert_eq!(tracker.bought_this_turn(p as u8), fresh);
                }
                for r in 0..N_RESOURCES {
                    let truth: u8 = (0..4)
                        .filter(|&p| p != me)
                        .map(|p| s.players[p].hand[r])
                        .sum();
                    worst_column = worst_column.max((column[r] - f32::from(truth)).abs());
                }
            }
        }
    }
    // Neither vacuous: card counting is neither omniscient nor useless.
    assert!(
        uncertain > 10_000 && exact > uncertain / 10,
        "{uncertain} {exact}"
    );
    assert!(
        worst_column < 0.5,
        "expected totals drifted by {worst_column}"
    );
}

const WOODS_AND_A_BRICK: Event = Event::Produced {
    seat: 0,
    cards: [2, 1, 0, 0, 0],
};

fn close(a: &[f32; N_RESOURCES], b: [f32; N_RESOURCES]) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-3, "{a:?} != {b:?}");
    }
}

#[test]
fn a_hidden_steal_splits_the_expectation_and_later_play_resolves_it() {
    let mut t = BeliefTracker::new(2);
    t.observe(&WOODS_AND_A_BRICK);
    t.observe(&Event::Stole {
        thief: 1,
        victim: 0,
        resource: Some(BRICK),
    });
    close(&t.hand(0).expected, [4.0 / 3.0, 2.0 / 3.0, 0.0, 0.0, 0.0]);
    close(&t.hand(1).expected, [2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0]);
    assert_eq!(t.hand(0).min, [1, 0, 0, 0, 0]);
    assert_eq!(t.hand(0).max, [2, 1, 0, 0, 0]);
    assert_eq!(t.hand(1).max, [1, 1, 0, 0, 0]);

    // The thief throws away a brick: it was the brick, so both hands are known.
    t.observe(&Event::Discarded {
        seat: 1,
        resource: BRICK,
    });
    assert_eq!(t.hand(0).min, [2, 0, 0, 0, 0]);
    assert_eq!(t.hand(0).max, [2, 0, 0, 0, 0]);
    assert_eq!(t.hand(1).max, [0; 5]);
}

#[test]
fn a_victim_holding_one_kind_hides_nothing() {
    let mut t = BeliefTracker::new(2);
    t.observe(&Event::Produced {
        seat: 0,
        cards: [0, 0, 0, 0, 3],
    });
    t.observe(&Event::Stole {
        thief: 1,
        victim: 0,
        resource: Some(ORE),
    });
    assert_eq!(t.hand(1).min, [0, 0, 0, 0, 1]);
    assert_eq!(t.hand(0).min, [0, 0, 0, 0, 2]);
}

#[test]
fn a_monopoly_reveals_every_holding_of_that_resource() {
    let mut t = BeliefTracker::new(2);
    t.observe(&WOODS_AND_A_BRICK);
    t.observe(&Event::Stole {
        thief: 1,
        victim: 0,
        resource: Some(BRICK),
    });
    t.observe(&Event::Monopolized {
        seat: 3,
        resource: WOOD,
        taken: [2, 0, 0, 0],
    });
    assert_eq!(t.hand(3).min, [2, 0, 0, 0, 0]);
    assert_eq!((t.hand(0).max[0], t.hand(1).max[0]), (0, 0));
    // Seat 0 gave up two woods and has nothing left, so the thief got the brick.
    assert_eq!(t.hand(0).size, 0);
    assert_eq!(t.hand(1).min, [0, 1, 0, 0, 0]);
}

/// Misuse is loud in debug builds and must at least terminate in release.
#[test]
#[cfg_attr(debug_assertions, should_panic)]
fn a_log_with_holes_does_not_hang_the_tracker() {
    let mut t = BeliefTracker::new(0);
    t.observe(&Event::Discarded {
        seat: 1,
        resource: WOOD,
    });
}

#[test]
fn development_cards_age_by_the_turn() {
    let mut t = BeliefTracker::new(0);
    let rich = Event::Produced {
        seat: 1,
        cards: [0, 0, 3, 3, 3],
    };
    let buy = Event::DevBought {
        seat: 1,
        kind: None,
    };
    let end = Event::TurnEnded { seat: 0 };
    t.observe(&rich);
    t.observe(&buy);
    t.observe(&end);
    t.observe(&end);
    t.observe(&buy);
    assert_eq!(t.dev_ages(1).collect::<Vec<_>>(), [2, 0]);
    assert_eq!(t.bought_this_turn(1), 1);
    t.observe(&Event::DevPlayed {
        seat: 1,
        kind: KNIGHT,
    });
    assert_eq!(t.dev_ages(1).collect::<Vec<_>>(), [0]);
    assert_eq!(t.hand(1).size, 3);
}
