//! Nothing a bot or evaluator returns may depend on what its seat cannot see.

mod common;

use catan_bots::bot::Kind;
use catan_bots::{
    Determinizer, Evaluator, HeuristicEvaluator, Hidden, PlayerView, Search, UniformDeterminizer,
};
use catan_core::cards::*;
use catan_core::rng::{below_unbiased, seed_state};
use catan_core::{Board, GameState, N_PLAYERS, Phase, rules};

fn shuffle(rng: &mut u64, cards: &mut [usize]) {
    for i in (1..cards.len()).rev() {
        cards.swap(i, below_unbiased(rng, i as u32 + 1) as usize);
    }
}

/// The same public position with the rivals' cards and the deck dealt again,
/// written independently of the determinizer under test. The dice differ too.
fn reshuffled(board: &Board, real: &GameState, seat: u8, seed: u64) -> GameState {
    let mut rng = seed_state(seed);
    let mut s = *real;
    let rivals: Vec<usize> = (0..N_PLAYERS).filter(|&p| p != seat as usize).collect();

    let mut cards = Vec::new();
    for &p in &rivals {
        for r in 0..N_RESOURCES {
            cards.extend(std::iter::repeat_n(r, real.players[p].hand[r] as usize));
            s.players[p].hand[r] = 0;
        }
    }
    shuffle(&mut rng, &mut cards);
    for &p in &rivals {
        for _ in 0..real.players[p].hand_size() {
            s.players[p].hand[cards.pop().unwrap()] += 1;
        }
    }

    let mut devs = Vec::new();
    for k in 0..N_DEV_KINDS {
        let held: u8 = rivals.iter().map(|&p| real.players[p].devs[k]).sum();
        devs.extend(std::iter::repeat_n(k, usize::from(real.dev_deck[k] + held)));
    }
    shuffle(&mut rng, &mut devs);
    for &p in &rivals {
        s.players[p].devs = [0; N_DEV_KINDS];
        for _ in 0..real.players[p].dev_count() {
            s.players[p].devs[devs.pop().unwrap()] += 1;
        }
    }
    s.dev_deck = [0; N_DEV_KINDS];
    for k in devs {
        s.dev_deck[k] += 1;
    }
    // A rival owner's purchases must be among their cards.
    let owner = s.owner() as usize;
    if owner != seat as usize {
        let mut left: u8 = real.bought_this_turn.iter().sum();
        for k in 0..N_DEV_KINDS {
            let n = left.min(s.players[owner].devs[k]);
            s.bought_this_turn[k] = n;
            left -= n;
        }
    }
    for p in 0..N_PLAYERS {
        s.players[p].vps = s.recompute_vps(p);
    }
    // Rebuild on another generator, so the next roll differs as well.
    let view = PlayerView::new(&s, seat);
    let hidden = Hidden {
        hands: s.players.map(|p| p.hand),
        devs: s.players.map(|p| p.devs),
        dev_deck: s.dev_deck,
        bought_this_turn: s.bought_this_turn,
    };
    view.world(board, &hidden, seed ^ 0x5555)
}

#[test]
fn decisions_ignore_hidden_cards_and_future_dice() {
    let positions = common::positions(8, 17);
    let mut changed = 0;
    for (i, (board, s)) in positions.iter().enumerate() {
        let seat = s.current;
        let other = reshuffled(board, s, seat, 1000 + i as u64);
        changed += usize::from(other.players.map(|p| p.hand) != s.players.map(|p| p.hand));

        let la = rules::generate(s);
        assert_eq!(la, rules::generate(&other), "own legal actions are public");
        let (mine, theirs) = (PlayerView::new(s, seat), PlayerView::new(&other, seat));

        let mut eval = HeuristicEvaluator::default();
        assert_eq!(
            eval.evaluate(&mine, board, &la),
            eval.evaluate(&theirs, board, &la)
        );
        for kind in Kind::ALL {
            assert_eq!(
                kind.build(7).decide(&mine, board, &la),
                kind.build(7).decide(&theirs, board, &la),
                "{} saw something hidden at position {i} ({:?})",
                kind.name(),
                s.phase
            );
        }
    }
    assert!(
        changed > positions.len() / 3,
        "only {changed} of {} positions were actually reshuffled",
        positions.len()
    );
}

#[test]
fn sampled_worlds_agree_with_everything_public() {
    let mut rng = seed_state(3);
    for (board, s) in common::positions(10, 7) {
        for seat in 0..N_PLAYERS as u8 {
            let view = PlayerView::new(&s, seat);
            let hidden = UniformDeterminizer.sample(&view, &mut rng);
            let world = view.world(&board, &hidden, 9);
            let seen = PlayerView::new(&world, seat);
            for p in 0..N_PLAYERS {
                assert_eq!(seen.player(p), view.player(p));
            }
            assert_eq!(seen.hand(), view.hand());
            assert_eq!(seen.devs(), view.devs());
            assert_eq!(seen.bank(), view.bank());
            assert_eq!(seen.unseen_resources(), view.unseen_resources());
            assert_eq!(seen.unseen_devs(), view.unseen_devs());
            for (r, &start) in BANK_START.iter().enumerate() {
                let held: u8 = world.players.iter().map(|p| p.hand[r]).sum();
                assert_eq!(held + world.bank[r], start);
            }
            for (k, &start) in DEV_DECK_START.iter().enumerate() {
                let held: u8 = world
                    .players
                    .iter()
                    .map(|p| p.devs[k] + p.devs_played[k])
                    .sum();
                assert_eq!(held + world.dev_deck[k], start);
            }
            assert_ne!(world.phase, Phase::GameOver);
            assert!(world.players[world.owner() as usize].vps < WINNING_VPS);
            if seat == s.current {
                assert_eq!(rules::generate(&world), rules::generate(&s));
            }
        }
    }
}
