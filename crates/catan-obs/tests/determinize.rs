//! Sampled worlds must be legal Catan and look exactly like the real one.

mod common;

use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::event::Event;
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::rng;
use catan_core::rules;
use catan_core::sim::MAX_ACTIONS;
use catan_core::state::{GameState, Phase};
use catan_core::view::PlayerView;
use catan_obs::{BeliefTracker, ObserverView};
use common::{Game, assert_valid};

fn play_out(mut s: GameState, board: &Board, seed: u64) {
    let mut policy = RandomPolicy::new(seed);
    for _ in 0..MAX_ACTIONS {
        if s.phase == Phase::GameOver {
            return;
        }
        let legal = rules::generate(&s);
        assert!(
            legal.count() > 0,
            "a sampled world stalled in {:?}",
            s.phase
        );
        let view = PlayerView::new(&s, s.current);
        let k = policy.choose(view, board, &legal, legal.count());
        rules::apply(&mut s, board, legal.select(k));
        assert_valid(&s, board);
    }
    panic!("a sampled world did not finish");
}

#[test]
fn samples_agree_with_the_view_and_stay_within_the_beliefs() {
    let mut random = rng::seed_state(1);
    let mut checked = 0;
    let mut differed = 0;
    for seed in 0..30 {
        let mut g = Game::new(seed);
        let mut ply = 0u32;
        loop {
            // Every position of a game is too many; every phase is not, and a
            // stride coprime to the turn structure reaches them all.
            if ply.is_multiple_of(13) || g.over() || g.state.phase != Phase::Main {
                for tracker in &g.trackers {
                    let seat = tracker.seat();
                    let view = ObserverView::of(&g.state, seat);
                    // With history, and with none at all.
                    for belief in [*tracker, BeliefTracker::from_view(&view)] {
                        let s = belief.determinize(&view, &g.board, &mut random);
                        assert_eq!(ObserverView::of(&s, seat), view);
                        assert_valid(&s, &g.board);
                        for p in (0..4u8).filter(|&p| p != seat) {
                            let h = belief.hand(p);
                            for r in 0..N_RESOURCES {
                                let n = s.players[p as usize].hand[r];
                                assert!(h.min[r] <= n && n <= h.max[r]);
                            }
                        }
                        if g.state.current == seat && !g.over() {
                            assert_eq!(rules::generate(&s), rules::generate(&g.state));
                        }
                        checked += 1;
                        differed +=
                            u32::from((0..4).any(|p| s.players[p].hand != g.state.players[p].hand));
                    }
                }
            }
            if g.step().is_none() {
                break;
            }
            ply += 1;
        }
    }
    assert!(checked > 10_000, "{checked}");
    assert!(
        differed > checked / 10,
        "{differed}/{checked}: samples are not sampling"
    );
}

#[test]
fn sampled_worlds_can_be_played_to_the_end() {
    let mut random = rng::seed_state(2);
    for seed in 0..60 {
        let g = Game::at(seed, (seed as u32 * 67) % 1_500);
        let seat = (seed % 4) as u8;
        let view = ObserverView::of(&g.state, seat);
        let s = g.trackers[seat as usize].determinize(&view, &g.board, &mut random);
        play_out(s, &g.board, seed);
    }
}

/// Seat 0 held two woods and a brick, and seat 1 took one unseen. The sampler
/// must hand seat 1 the wood two times in three.
#[test]
fn a_hidden_steal_is_sampled_at_its_odds() {
    let board = Board::standard();
    let mut s = GameState::new(1, &board);
    s.phase = Phase::Main;
    s.turn = 10;
    s.current = 2;
    s.players[0].hand = [1, 1, 0, 0, 0];
    s.players[1].hand = [1, 0, 0, 0, 0];
    s.bank = [17, 18, 19, 19, 19];

    let mut t = BeliefTracker::new(2);
    t.observe(&Event::Produced {
        seat: 0,
        cards: [2, 1, 0, 0, 0],
    });
    t.observe(&Event::Stole {
        thief: 1,
        victim: 0,
        resource: Some(WOOD),
    });

    let view = ObserverView::of(&s, 2);
    let mut random = rng::seed_state(3);
    const N: u32 = 6_000;
    let wood = (0..N)
        .filter(|_| t.determinize(&view, &board, &mut random).players[1].hand[WOOD as usize] == 1)
        .count();
    let share = wood as f32 / N as f32;
    assert!((share - 2.0 / 3.0).abs() < 0.03, "{share}");
}

/// The unseen development pool is dealt in proportion, and the turn owner is
/// never given enough victory points to have already won.
#[test]
fn development_cards_come_from_the_unseen_pool() {
    let board = Board::standard();
    let mut s = GameState::new(1, &board);
    s.phase = Phase::Main;
    s.turn = 9; // seat 1's turn
    s.current = 1;
    s.players[1].devs = [3, 0, 0, 0, 0];
    s.players[2].devs = [3, 0, 0, 0, 0];
    s.dev_deck = [8, 5, 2, 2, 2];
    // Nine points on the board for seat 1: any victory card would have ended it.
    s.players[1].settlements = 0b1;
    s.players[1].cities = 0b1111 << 10;
    s.players[1].vps = 9;
    let (occupied, blocked) = s.recompute_occupancy();
    s.occupied = occupied;
    s.blocked = blocked;

    let view = ObserverView::of(&s, 0);
    let t = BeliefTracker::from_view(&view);
    let mut random = rng::seed_state(4);
    let mut knights = 0u32;
    const N: u32 = 2_000;
    for _ in 0..N {
        let w = t.determinize(&view, &board, &mut random);
        assert_eq!(w.players[1].devs[VICTORY_POINT as usize], 0);
        knights += u32::from(w.players[2].devs[KNIGHT as usize]);
    }
    let share = knights as f32 / (3 * N) as f32;
    // 14 of 25 are knights; denying seat 1 the victory cards shifts it a little.
    assert!((0.45..0.65).contains(&share), "{share}");
}

/// Two opponents one point short of winning, and a third who took the longest
/// road off-turn. The unseen pool has exactly the knights the first two need.
#[test]
fn nobody_is_dealt_a_win_they_would_have_claimed() {
    let board = Board::standard();
    let mut s = GameState::new(1, &board);
    s.phase = Phase::Main;
    s.turn = 8; // seat 0's turn, the observer
    s.current = 0;
    // Seat 1 holds 3 cards at no points; seats 2 and 3 are on 9 and 10 public.
    for p in [2usize, 3] {
        s.players[p].cities = 0b1111 << (10 * p);
        s.players[p].settlements = 1 << p;
    }
    s.players[3].settlements = 0;
    s.longest_road_holder = 3;
    s.players[1].devs = [0, 3, 0, 0, 0];
    s.players[2].devs = [3, 0, 0, 0, 0];
    s.players[3].devs = [0, 1, 0, 0, 0];
    s.players[0].devs_played = [11, 0, 2, 2, 2];
    s.dev_deck = [0, 1, 0, 0, 0];
    for p in 0..4 {
        s.players[p].vps = s.recompute_vps(p);
    }

    let view = ObserverView::of(&s, 0);
    assert_eq!(
        (view.seats[2].public_vps, view.seats[3].public_vps),
        (9, 10)
    );
    let t = BeliefTracker::from_view(&view);
    let mut random = rng::seed_state(5);
    let mut holder_had_one = 0u32;
    for _ in 0..500 {
        let w = t.determinize(&view, &board, &mut random);
        // Seat 2 takes three knights, so seat 1, dealt first, may not.
        assert_eq!(w.players[2].devs, [3, 0, 0, 0, 0]);
        let vp = VICTORY_POINT as usize;
        assert!(w.players[3].devs[vp] <= 1);
        holder_had_one += u32::from(w.players[3].devs[vp]);
    }
    assert!(holder_had_one > 0, "the road holder's allowance is unused");
}
