//! Walking the engine the way a search needs to: chance outcomes enumerated
//! instead of sampled, and the ply convention of `docs/M3-adapter.md` §9.
//!
//! These operate on a determinized world (see [`crate::search::Determinizer`]), never on the
//! real state. `observer` is the seat whose belief the probabilities express.

use catan_core::action::*;
use catan_core::cards::*;
use catan_core::rules::{self, production, victory};
use catan_core::state::flags;
use catan_core::{Action, Board, GameState, LegalActions, N_PLAYERS, Phase};

/// The actions a search branches over: every legal one, except that maritime
/// trades are limited to the best rate for each resource (`M3-adapter` §6).
pub fn candidates(s: &GameState, la: &LegalActions) -> Vec<Action> {
    let me = &s.players[s.current as usize];
    (0..la.count())
        .map(|k| la.select(k))
        .filter(|a| {
            a.kind() != K_MARITIME_TRADE || {
                let (rate, give, _) = a.trade_triple();
                rate == me.trade_rate(give)
            }
        })
        .collect()
}

/// The index of `a` in `la`, which is what a policy returns.
pub fn index_of(la: &LegalActions, a: Action) -> u32 {
    (0..la.count())
        .find(|&k| la.select(k) == a)
        .expect("a search returned an action that is not legal")
}

/// Whether the position is the second half of a play already begun, which the
/// ply convention counts as part of the same edge: the victim after moving the
/// robber, and the resource picks of Monopoly and Year of Plenty.
pub fn is_continuation(phase: Phase) -> bool {
    matches!(
        phase,
        Phase::Steal | Phase::YearOfPlenty1 | Phase::YearOfPlenty2 | Phase::Monopoly
    )
}

/// Finish any pending discard by dropping from the largest stack.
///
/// A discard is one action per card, so a search that branched on each would
/// spend all its depth there (`M3-adapter` §9, last section). Inside a search
/// the whole debt is part of the edge that led to it.
pub fn resolve_discards(s: &mut GameState, board: &Board) {
    resolve_discards_with(s, |s, a| rules::apply(s, board, a));
}

/// [`resolve_discards`] with the caller applying each discard, to watch it.
pub(crate) fn resolve_discards_with(
    s: &mut GameState,
    mut apply: impl FnMut(&mut GameState, Action),
) {
    while s.phase == Phase::Discard {
        let hand = s.players[s.current as usize].hand;
        // `max_by_key` keeps the last maximum, so reverse to take the first.
        let r = (0..N_RESOURCES as u8)
            .rev()
            .max_by_key(|&r| hand[r as usize])
            .expect("five resources");
        apply(s, Action::new(K_DISCARD, r));
    }
}

/// Every state `a` can lead to from `s`, with its probability. Deterministic
/// actions give one outcome.
pub fn outcomes(s: &GameState, board: &Board, a: Action, observer: u8) -> Vec<(f64, GameState)> {
    match a.kind() {
        K_ROLL => roll_outcomes(s, board),
        K_BUY_DEV => buy_outcomes(s, observer),
        K_STEAL_FROM => steal_outcomes(s, a.arg() as usize, observer),
        _ => {
            let mut next = *s;
            rules::apply(&mut next, board, a);
            vec![(1.0, next)]
        }
    }
}

/// Ways to throw `sum` with two dice, out of 36. Zero for the desert's 0.
pub(crate) fn dice_ways(sum: u8) -> u8 {
    6u8.saturating_sub(sum.abs_diff(7))
}

fn roll_outcomes(s: &GameState, board: &Board) -> Vec<(f64, GameState)> {
    (2u8..=12)
        .map(|roll| {
            let mut next = *s;
            next.turn_flags |= flags::ROLLED;
            if roll == 7 {
                rules::begin_seven(&mut next);
                resolve_discards(&mut next, board);
            } else {
                production::distribute(&mut next, board, roll);
                next.phase = Phase::Main;
            }
            (f64::from(dice_ways(roll)) / 36.0, next)
        })
        .collect()
}

/// The card drawn may be any the observer has not seen: in the deck or in a
/// rival's hand.
fn buy_outcomes(s: &GameState, observer: u8) -> Vec<(f64, GameState)> {
    let buyer = s.current as usize;
    let mut unseen = s.dev_deck.map(u32::from);
    let rivals = (0..N_PLAYERS).filter(|&p| p != observer as usize);
    for p in rivals.clone() {
        for (slot, &n) in unseen.iter_mut().zip(&s.players[p].devs) {
            *slot += u32::from(n);
        }
    }
    let total: u32 = unseen.iter().sum();

    let mut out = Vec::with_capacity(N_DEV_KINDS);
    for (k, &n) in unseen.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let mut next = *s;
        if next.dev_deck[k] == 0 {
            // In this world every copy is in a rival's hand. Trade one for a
            // card from the deck, so that the deck can deal it.
            let holder = rivals
                .clone()
                .find(|&p| next.players[p].devs[k] > 0)
                .expect("an unseen card is in the deck or in a hand");
            let other = (0..N_DEV_KINDS)
                .find(|&j| next.dev_deck[j] > 0)
                .expect("a buy needs a card in the deck");
            next.players[holder].devs[k] -= 1;
            next.players[holder].devs[other] += 1;
            next.dev_deck[other] -= 1;
            next.dev_deck[k] += 1;
        }
        next.players[buyer].pay(COST_DEV);
        for (stock, back) in next.bank.iter_mut().zip(COST_DEV) {
            *stock += back;
        }
        next.dev_deck[k] -= 1;
        next.players[buyer].devs[k] += 1;
        next.bought_this_turn[k] += 1;
        victory::refresh(&mut next);
        out.push((f64::from(n) / f64::from(total), next));
    }
    out
}

/// The card taken. From the observer's own hand the odds are that hand; from a
/// rival's they are the mix of everything held by the rivals other than the
/// thief, which is all the observer can know.
fn steal_outcomes(s: &GameState, victim: usize, observer: u8) -> Vec<(f64, GameState)> {
    let thief = s.current as usize;
    let mut pool = [0u32; N_RESOURCES];
    for p in 0..N_PLAYERS {
        let counts = if victim == observer as usize {
            p == victim
        } else {
            p != observer as usize && p != thief
        };
        if counts {
            for (slot, &n) in pool.iter_mut().zip(&s.players[p].hand) {
                *slot += u32::from(n);
            }
        }
    }
    let total: u32 = pool.iter().sum();

    let mut out = Vec::with_capacity(N_RESOURCES);
    for (r, &n) in pool.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let mut next = *s;
        if next.players[victim].hand[r] == 0 {
            // This world dealt that card to another rival; swap it over so the
            // victim can lose it and every hand keeps its size.
            let holder = (0..N_PLAYERS)
                .find(|&p| {
                    p != victim
                        && p != thief
                        && p != observer as usize
                        && next.players[p].hand[r] > 0
                })
                .expect("a card in the pool is in some rival's hand");
            let other = (0..N_RESOURCES)
                .find(|&j| next.players[victim].hand[j] > 0)
                .expect("a steal target holds a card");
            next.players[holder].hand[r] -= 1;
            next.players[holder].hand[other] += 1;
            next.players[victim].hand[other] -= 1;
            next.players[victim].hand[r] += 1;
        }
        next.players[victim].hand[r] -= 1;
        next.players[thief].hand[r] += 1;
        next.current = next.owner();
        next.phase = if next.turn_flags & flags::ROLLED != 0 {
            Phase::Main
        } else {
            Phase::Roll
        };
        out.push((f64::from(n) / f64::from(total), next));
    }
    out
}
