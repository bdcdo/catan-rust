//! The seven: discarding, moving the robber, and stealing.

use crate::cards::HAND_LIMIT;
use crate::state::{GameState, N_PLAYERS};
use crate::topology::HEX_INTERSECTIONS;

/// How many cards `p` gives up: half the hand, rounded down.
///
/// A snapshot, taken when `p` becomes the discarder and then counted down in
/// `GameState::discard_owed`. It cannot be re-derived from the hand as cards
/// leave: a hand of nine owes four, and after one card `floor(8 / 2)` is still
/// four, so re-deriving would take five.
///
/// **Which** cards go is not decided here. The rules give that choice to the
/// player, so it is one action per card and the policy picks — an engine-side
/// `choose_discard` used to make it, which left legal plays out of the set.
#[inline]
pub fn discard_count(s: &GameState, p: usize) -> u8 {
    debug_assert!(owes_discard(s, p), "seat {p} owes no discard");
    (s.players[p].hand_size() / 2) as u8
}

/// Whether `p` must discard.
#[inline]
pub fn owes_discard(s: &GameState, p: usize) -> bool {
    s.players[p].hand_size() > HAND_LIMIT
}

/// The first player who owes a discard, from the lowest seat.
///
/// Seat order, whoever is on turn: the order of Catanatron (`apply_roll` and
/// `apply_discard`) and of the Open Seat Protocol (`discard_limit` in its
/// ruleset). The rulebook has everyone discard at once, so it names none.
///
/// Only for *entering* the seven. Once discarding has begun, use
/// [`next_discarder_after`] — see its note for why the difference matters.
pub fn next_discarder(s: &GameState) -> Option<u8> {
    discarder_from(s, 0)
}

/// The next seat after `p` that owes a discard.
///
/// The scan has to start after `p`, not at seat 0, because **a discard does not
/// always drop a hand below the limit**. [`discard_count`] is `floor(n / 2)`,
/// which is the rule, so a hand of sixteen keeps eight — still over the limit. A
/// scan from the start picks that player again and takes half of what is left a
/// second time, leaving four where the rules leave eight.
///
/// Still no extra state: seats are asked in increasing order, so "who comes
/// next" is the first one past `p`, and running off the end is what ends the
/// phase. Each player is therefore asked exactly once per seven.
pub fn next_discarder_after(s: &GameState, p: u8) -> Option<u8> {
    discarder_from(s, p + 1)
}

#[inline]
fn discarder_from(s: &GameState, first: u8) -> Option<u8> {
    (first..N_PLAYERS as u8).find(|&p| owes_discard(s, p as usize))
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

    fn with_hand(hand: [u8; N_RESOURCES]) -> (Board, GameState) {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.players[0].hand = hand;
        (b, s)
    }

    #[test]
    fn discard_count_is_half_the_hand_rounded_down() {
        let (_b, s) = with_hand([8, 0, 0, 0, 0]);
        assert_eq!(discard_count(&s, 0), 4);
        let (_b, s) = with_hand([9, 0, 0, 0, 0]);
        assert_eq!(discard_count(&s, 0), 4, "nine owes four, not five");
        let (_b, s) = with_hand([1, 2, 3, 4, 5]);
        assert_eq!(discard_count(&s, 0), 7);
        // The maximum hand a player can hold and still be asked.
        let (_b, s) = with_hand([19, 1, 0, 0, 0]);
        assert_eq!(discard_count(&s, 0), 10);
    }

    #[test]
    fn the_count_cannot_be_re_derived_from_the_hand_as_cards_leave() {
        // The reason `discard_owed` exists at all. Nine cards owe four; after
        // one card is gone the hand is eight, and re-deriving would say four
        // again — five cards for a debt of four.
        let (_b, mut s) = with_hand([9, 0, 0, 0, 0]);
        let owed = discard_count(&s, 0);
        s.players[0].hand[0] -= 1;
        assert_eq!(owed, 4);
        assert_eq!(
            discard_count(&s, 0),
            4,
            "the naive re-derivation overshoots"
        );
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
    fn discarders_are_found_from_the_lowest_seat_whoever_is_on_turn() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 10; // owner is seat 2
        assert_eq!(s.owner(), 2);
        s.players[1].hand = [9, 0, 0, 0, 0];
        s.players[3].hand = [9, 0, 0, 0, 0];
        assert_eq!(next_discarder(&s), Some(1));
        s.players[1].hand = [0; 5];
        assert_eq!(next_discarder(&s), Some(3));
    }

    #[test]
    fn a_player_is_asked_once_even_when_still_over_the_limit() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 8; // owner is seat 0
        assert_eq!(s.owner(), 0);
        // Sixteen cards: the rules take eight and leave eight, which is still
        // over the limit. Scanning from the start would return seat 0 again.
        s.players[0].hand = [16, 0, 0, 0, 0];
        s.players[2].hand = [9, 0, 0, 0, 0];
        assert_eq!(next_discarder(&s), Some(0), "seat 0 opens the discard");

        assert_eq!(discard_count(&s, 0), 8);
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
    fn the_scan_after_a_discarder_ends_at_the_last_seat() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = 10; // owner is seat 2
        for p in 0..N_PLAYERS {
            s.players[p].hand = [9, 0, 0, 0, 0];
        }
        // Order is 0, 1, 2, 3: it does not wrap back to the seats before the
        // owner.
        assert_eq!(next_discarder(&s), Some(0));
        assert_eq!(next_discarder_after(&s, 0), Some(1));
        assert_eq!(next_discarder_after(&s, 1), Some(2));
        assert_eq!(next_discarder_after(&s, 2), Some(3));
        assert_eq!(next_discarder_after(&s, 3), None);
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
