//! The gate of issue #20: rearrange everything a seat is not allowed to see,
//! and nothing that seat is given may change by a single bit.

mod common;

use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::legal::LegalActions;
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::rng;
use catan_core::rules;
use catan_core::state::GameState;
use catan_obs::{
    BeliefTracker, EncodeOptions, GraphObs, Hygienic, ObservedPolicy, ObserverView, encode,
};
use common::Game;
use proptest::prelude::*;

/// A state that `seat` cannot tell from `s`: opponents' cards are reshuffled
/// among themselves (hand sizes and totals kept), their development cards are
/// reshuffled with the deck (counts kept), and the dice get a new generator.
fn shuffle_hidden(s: &GameState, board: &Board, seat: u8, random: &mut u64) -> GameState {
    // `rng` is private, so a different one means building a new state and
    // copying every other field across.
    let mut t = GameState::new(rng::next_u32(random) as u64, board);
    t.players = s.players;
    t.occupied = s.occupied;
    t.blocked = s.blocked;
    t.turn = s.turn;
    t.bank = s.bank;
    t.dev_deck = s.dev_deck;
    t.bought_this_turn = s.bought_this_turn;
    t.robber = s.robber;
    t.current = s.current;
    t.discard_owed = s.discard_owed;
    t.phase = s.phase;
    t.largest_army = s.largest_army;
    t.longest_road_holder = s.longest_road_holder;
    t.turn_flags = s.turn_flags;

    let opponents: Vec<usize> = (0..4).filter(|&p| p != seat as usize).collect();

    let mut cards = [0u8; N_RESOURCES];
    for &p in &opponents {
        for (pooled, &n) in cards.iter_mut().zip(&s.players[p].hand) {
            *pooled += n;
        }
    }
    for &p in &opponents {
        let mut hand = [0u8; N_RESOURCES];
        for _ in 0..s.players[p].hand_size() {
            hand[rng::draw_weighted(random, &mut cards).unwrap() as usize] += 1;
        }
        t.players[p].hand = hand;
    }

    let mut deck = s.dev_deck;
    for &p in &opponents {
        for (pooled, &n) in deck.iter_mut().zip(&s.players[p].devs) {
            *pooled += n;
        }
    }
    for &p in &opponents {
        let mut devs = [0u8; N_DEV_KINDS];
        for _ in 0..s.players[p].dev_count() {
            devs[rng::draw_weighted(random, &mut deck).unwrap() as usize] += 1;
        }
        t.players[p].devs = devs;
    }
    t.dev_deck = deck;

    let owner = s.owner();
    if owner != seat {
        let mut held = t.players[owner as usize].devs;
        let mut bought = [0u8; N_DEV_KINDS];
        for _ in 0..s.bought_this_turn.iter().sum::<u8>() {
            bought[rng::draw_weighted(random, &mut held).unwrap() as usize] += 1;
        }
        t.bought_this_turn = bought;
    }

    for p in 0..4 {
        t.players[p].vps = t.recompute_vps(p);
    }
    t
}

fn observe(
    s: &GameState,
    board: &Board,
    tracker: &BeliefTracker,
    best_rate_only: bool,
) -> (ObserverView, GraphObs) {
    let view = ObserverView::of(s, tracker.seat());
    let mut obs = GraphObs::new();
    let options = EncodeOptions { best_rate_only };
    encode(&view, board, tracker, options, obs.as_mut());
    (view, obs)
}

fn bits(obs: &GraphObs) -> Vec<u32> {
    [
        &obs.hex[..],
        &obs.vertex[..],
        &obs.edge[..],
        &obs.global[..],
        &obs.action_mask[..],
    ]
    .concat()
    .iter()
    .map(|x| x.to_bits())
    .collect()
}

/// A policy whose choice depends on everything it is shown.
struct ReadsEverything;

impl ObservedPolicy for ReadsEverything {
    fn choose(&mut self, view: &ObserverView, _: &Board, legal: &LegalActions, n: u32) -> u32 {
        let seen = format!("{view:?}{legal:?}");
        let hash = seen.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x1000_0000_01b3)
        });
        (hash % n as u64) as u32
    }
}

/// Assert the property at one position, from one seat.
fn check(g: &Game, seat: u8, random: &mut u64) -> GameState {
    let tracker = &g.trackers[seat as usize];
    let other = shuffle_hidden(&g.state, &g.board, seat, random);

    for best_rate_only in [false, true] {
        let (view, obs) = observe(&g.state, &g.board, tracker, best_rate_only);
        let (view2, obs2) = observe(&other, &g.board, tracker, best_rate_only);
        assert_eq!(view, view2);
        assert!(bits(&obs) == bits(&obs2), "a tensor saw hidden information");
    }

    // Search gets the same sampled worlds from either.
    let seed = rng::next_u32(random) as u64;
    let sample = |s: &GameState| {
        let view = ObserverView::of(s, seat);
        tracker
            .determinize(&view, &g.board, &mut seed.clone())
            .fingerprint()
    };
    assert_eq!(sample(&g.state), sample(&other));

    // Every policy in the repository makes the same choice, when it is this
    // seat's to make.
    if g.state.current == seat && !g.over() {
        let legal = rules::generate(&g.state);
        assert_eq!(legal, rules::generate(&other));
        let n = legal.count();
        let choose = |s: &GameState| {
            (
                RandomPolicy::new(seed).choose(s, &g.board, &legal, n),
                Hygienic(ReadsEverything).choose(s, &g.board, &legal, n),
            )
        };
        assert_eq!(choose(&g.state), choose(&other));
    }
    other
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 192, ..ProptestConfig::default() })]

    #[test]
    fn hidden_information_cannot_be_observed(
        seed in 0u64..1_000_000,
        plies in 0u32..2_500,
        seat in 0u8..4,
    ) {
        let g = Game::at(seed, plies);
        check(&g, seat, &mut rng::seed_state(seed ^ u64::from(plies)));
    }
}

/// The property above would hold trivially if the shuffle never moved anything.
/// Walk whole games and count.
#[test]
fn the_shuffle_really_does_move_hidden_cards() {
    let (mut positions, mut hands, mut devs, mut vps) = (0, 0, 0, 0);
    let mut random = rng::seed_state(20);
    for seed in 0..12 {
        let mut g = Game::new(seed);
        let mut ply = 0u32;
        while g.step().is_some() {
            ply += 1;
            if !ply.is_multiple_of(23) {
                continue;
            }
            let seat = (ply % 4) as u8;
            let other = check(&g, seat, &mut random);
            positions += 1;
            let differs = |f: &dyn Fn(&GameState, usize) -> bool| (0..4).any(|p| f(&other, p));
            hands += u32::from(differs(&|o, p| {
                o.players[p].hand != g.state.players[p].hand
            }));
            devs += u32::from(differs(&|o, p| {
                o.players[p].devs != g.state.players[p].devs
            }));
            vps += u32::from(differs(&|o, p| o.players[p].vps != g.state.players[p].vps));
        }
    }
    assert!(positions > 200, "only {positions} positions");
    assert!(hands * 2 > positions, "{hands}/{positions} hands moved");
    assert!(devs * 4 > positions, "{devs}/{positions} dev hands moved");
    assert!(
        vps > 20,
        "{vps}/{positions} positions moved a hidden victory point"
    );
}

/// Feeding the tracker the referee's log or a log with the hidden fields
/// scrambled must give the same beliefs.
#[test]
fn the_tracker_redacts_what_it_is_fed() {
    use catan_core::event::Event;

    for seat in 0..4u8 {
        let mut honest = BeliefTracker::new(seat);
        let mut scrambled = BeliefTracker::new(seat);
        let mut altered = 0;
        for seed in [3u64, 11] {
            let mut g = Game::new(seed);
            honest = BeliefTracker::new(seat);
            scrambled = BeliefTracker::new(seat);
            while g.step().is_some() {
                for &event in g.events.as_slice() {
                    honest.observe(&event);
                    let lie = match event {
                        Event::Stole {
                            thief,
                            victim,
                            resource: Some(r),
                        } if seat != thief && seat != victim => {
                            altered += 1;
                            Event::Stole {
                                thief,
                                victim,
                                resource: Some((r + 1) % N_RESOURCES as u8),
                            }
                        }
                        Event::DevBought {
                            seat: buyer,
                            kind: Some(k),
                        } if seat != buyer => {
                            altered += 1;
                            Event::DevBought {
                                seat: buyer,
                                kind: Some((k + 1) % N_DEV_KINDS as u8),
                            }
                        }
                        e => e,
                    };
                    scrambled.observe(&lie);
                }
                assert_eq!(honest, scrambled);
            }
        }
        assert!(altered > 0, "seat {seat}: nothing hidden ever happened");
        assert_eq!(honest, scrambled);
    }
}
