//! The seven: discarding, moving the robber, and stealing.

use crate::cards::{HAND_LIMIT, N_RESOURCES};
use crate::state::{GameState, N_PLAYERS};
use crate::topology::HEX_INTERSECTIONS;

/// Which cards a player gives up when forced to discard.
///
/// Discarding `floor(n/2)` from a hand of up to twenty is a multiset choice with
/// hundreds of options. It cannot be expressed in a fixed-width `LegalActions`
/// and enumerating it would wreck the generate-never-filter invariant, so the
/// engine picks — as Catanatron's own `DISCARD` action does, which carries no
/// payload either.
///
/// The rule: repeatedly take from the largest stack, ties broken by the lowest
/// resource index. Isolated here so it can be swapped to match Catanatron
/// card-for-card at M3 without touching anything else.
pub fn choose_discard(hand: &[u8; N_RESOURCES]) -> [u8; N_RESOURCES] {
    let total: u32 = hand.iter().map(|&c| c as u32).sum();
    let mut n = total / 2;
    let mut left = *hand;
    let mut out = [0u8; N_RESOURCES];
    while n > 0 {
        let mut best = 0usize;
        for r in 1..N_RESOURCES {
            if left[r] > left[best] {
                best = r;
            }
        }
        debug_assert!(left[best] > 0);
        left[best] -= 1;
        out[best] += 1;
        n -= 1;
    }
    out
}

/// Whether `p` must discard.
#[inline]
pub fn owes_discard(s: &GameState, p: usize) -> bool {
    s.players[p].hand_size() > HAND_LIMIT
}

/// The first player who owes a discard, scanning from the turn owner.
///
/// Only for *entering* the seven. Once discarding has begun, use
/// [`next_discarder_after`] — see its note for why the difference matters.
pub fn next_discarder(s: &GameState) -> Option<u8> {
    seating_order(s).find(|&p| owes_discard(s, p as usize))
}

/// The next player after `p` who owes a discard, in seating order from the turn
/// owner.
///
/// The scan has to start after `p`, not at the owner, because **a discard does
/// not always drop a hand below the limit**. `choose_discard` takes
/// `floor(n / 2)`, which is the rule, so a hand of fifteen keeps eight — still
/// over the limit. An owner-anchored scan picks that player again and takes half
/// of what is left a second time, leaving four where the rules leave eight.
///
/// Still no extra state: the discard order is the fixed cycle owner, owner+1,
/// owner+2, owner+3, so "who comes next" is `p`'s position in that cycle plus
/// one, and running off the end is what ends the phase. Each player is therefore
/// asked exactly once per seven.
pub fn next_discarder_after(s: &GameState, p: u8) -> Option<u8> {
    let pos = (p + N_PLAYERS as u8 - s.owner()) % N_PLAYERS as u8;
    seating_order(s)
        .skip(pos as usize + 1)
        .find(|&q| owes_discard(s, q as usize))
}

/// Seats in discard order: the turn owner, then clockwise.
#[inline]
fn seating_order(s: &GameState) -> impl Iterator<Item = u8> {
    let owner = s.owner();
    (0..N_PLAYERS as u8).map(move |i| (owner + i) % N_PLAYERS as u8)
}

/// Players the current player may steal from after moving the robber: anyone
/// else with a building on the robber's hex and at least one card.
pub fn steal_targets(s: &GameState) -> u32 {
    let corners = HEX_INTERSECTIONS[s.robber as usize];
    let mut mask = 0u32;
    for p in 0..N_PLAYERS {
        if p as u8 == s.current {
            continue;
        }
        let ps = &s.players[p];
        if corners & ps.buildings() != 0 && ps.hand_size() > 0 {
            mask |= 1 << p;
        }
    }
    mask
}

/// Take one card uniformly at random from `victim` and give it to `thief`.
pub fn steal(s: &mut GameState, thief: usize, victim: usize) {
    let mut hand = s.players[victim].hand;
    match crate::rng::draw_weighted(s.rng_mut(), &mut hand) {
        Some(r) => {
            s.players[victim].hand = hand;
            s.players[thief].hand[r as usize] += 1;
        }
        // `steal_targets` gates `Phase::Steal` on the victim holding a card, so
        // an empty hand here means generation and application disagree.
        // Diverging in both profiles rather than only in debug: silently
        // stealing nothing is the failure that would be hardest to notice.
        None => empty_hand(),
    }
}

#[cold]
#[inline(never)]
fn empty_hand() -> ! {
    panic!("stole from a player with no cards")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::cards::*;

    #[test]
    fn discard_takes_half_rounded_down() {
        // Seven cards: safe.
        assert_eq!(choose_discard(&[7, 0, 0, 0, 0]).iter().sum::<u8>(), 3);
        // The engine only asks for a discard above the limit; the count itself
        // is floor(n/2) regardless.
        assert_eq!(choose_discard(&[8, 0, 0, 0, 0]), [4, 0, 0, 0, 0]);
        assert_eq!(choose_discard(&[9, 0, 0, 0, 0]).iter().sum::<u8>(), 4);
        assert_eq!(choose_discard(&[0; 5]), [0; 5]);
    }

    #[test]
    fn discard_drains_the_largest_stacks_first() {
        // 6 wood, 2 ore: discard 4, all from wood.
        assert_eq!(choose_discard(&[6, 0, 0, 0, 2]), [4, 0, 0, 0, 0]);
        // 4 and 4: alternate, ties to the lower index.
        assert_eq!(choose_discard(&[4, 4, 0, 0, 0]), [2, 2, 0, 0, 0]);
        // Never discards more of a resource than is held.
        let hand = [1, 2, 3, 4, 5];
        let out = choose_discard(&hand);
        assert_eq!(out.iter().sum::<u8>(), 7);
        for r in 0..N_RESOURCES {
            assert!(out[r] <= hand[r], "discarded more {r} than held");
        }
    }

    #[test]
    fn only_hands_over_seven_owe_a_discard() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.players[0].hand = [7, 0, 0, 0, 0];
        assert!(!owes_discard(&s, 0), "exactly seven is safe");
        s.players[0].hand = [8, 0, 0, 0, 0];
        assert!(owes_discard(&s, 0));
        assert_eq!(next_discarder(&s), Some(0));
        s.players[0].hand = [0; 5];
        assert_eq!(next_discarder(&s), None);
    }

    #[test]
    fn discarders_are_found_in_turn_order_from_the_owner() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 10; // owner is seat 2
        assert_eq!(s.owner(), 2);
        s.players[1].hand = [9, 0, 0, 0, 0];
        s.players[3].hand = [9, 0, 0, 0, 0];
        assert_eq!(
            next_discarder(&s),
            Some(3),
            "seat 3 comes before seat 1 from 2"
        );
        s.players[3].hand = [0; 5];
        assert_eq!(next_discarder(&s), Some(1));
    }

    #[test]
    fn a_player_is_asked_once_even_when_still_over_the_limit() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 8; // owner is seat 0
        assert_eq!(s.owner(), 0);
        // Sixteen cards: the rules take eight and leave eight, which is still
        // over the limit. Scanning from the owner would return seat 0 again.
        s.players[0].hand = [16, 0, 0, 0, 0];
        s.players[2].hand = [9, 0, 0, 0, 0];
        assert_eq!(next_discarder(&s), Some(0), "seat 0 opens the discard");

        let kept = choose_discard(&s.players[0].hand);
        assert_eq!(kept.iter().sum::<u8>(), 8);
        s.players[0].hand[0] -= 8;
        assert!(owes_discard(&s, 0), "eight cards is still over the limit");

        assert_eq!(
            next_discarder_after(&s, 0),
            Some(2),
            "the scan must pass seat 0 by, not re-select it"
        );
        assert_eq!(next_discarder_after(&s, 2), None, "seat 2 closes the phase");
    }

    #[test]
    fn the_scan_after_a_discarder_wraps_with_the_owner_not_with_seat_zero() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 10; // owner is seat 2
        assert_eq!(s.owner(), 2);
        for p in 0..N_PLAYERS {
            s.players[p].hand = [9, 0, 0, 0, 0];
        }
        // Order is 2, 3, 0, 1 — and it ends at 1, not at 3.
        assert_eq!(next_discarder(&s), Some(2));
        assert_eq!(next_discarder_after(&s, 2), Some(3));
        assert_eq!(next_discarder_after(&s, 3), Some(0));
        assert_eq!(next_discarder_after(&s, 0), Some(1));
        assert_eq!(next_discarder_after(&s, 1), None);
    }

    #[test]
    fn steal_targets_need_a_building_and_a_card() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.robber = 0;
        s.current = 0;
        let corners = HEX_INTERSECTIONS[0];
        let v = corners.trailing_zeros();

        // A player on the hex but with no cards is not a target.
        s.players[1].settlements = 1u64 << v;
        assert_eq!(steal_targets(&s), 0);
        s.players[1].hand[WOOD as usize] = 1;
        assert_eq!(steal_targets(&s), 1 << 1);

        // Cards but no building on the hex: not a target.
        s.players[2].hand[ORE as usize] = 5;
        assert_eq!(steal_targets(&s), 1 << 1);

        // Never yourself.
        s.players[0].settlements = 1u64 << (corners & !(1u64 << v)).trailing_zeros();
        s.players[0].hand[WOOD as usize] = 3;
        assert_eq!(steal_targets(&s), 1 << 1);
    }

    #[test]
    fn stealing_moves_exactly_one_card() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.players[1].hand = [2, 0, 1, 0, 0];
        steal(&mut s, 0, 1);
        assert_eq!(s.players[0].hand.iter().sum::<u8>(), 1);
        assert_eq!(s.players[1].hand.iter().sum::<u8>(), 2);
        // And it came from a resource the victim actually had.
        for r in 0..N_RESOURCES {
            if s.players[0].hand[r] > 0 {
                assert!([WOOD as usize, SHEEP as usize].contains(&r));
            }
        }
    }
}
