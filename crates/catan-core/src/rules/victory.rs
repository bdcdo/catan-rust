//! Victory points, largest army, and when the game ends.

use crate::cards::{MIN_LARGEST_ARMY, WINNING_VPS};
use crate::state::{GameState, N_PLAYERS, NO_HOLDER, Phase};

/// Re-award largest army after a knight is played.
///
/// Same arbitration as longest road: the holder keeps it on a tie, and it takes
/// three knights before anyone holds it at all. Unlike longest road, an army
/// can never shrink, so there is no broken-tie case.
pub fn reaward_largest_army(s: &mut GameState, p: usize) {
    let n = s.players[p].knights;
    if n < MIN_LARGEST_ARMY {
        return;
    }
    let beat = match s.largest_army {
        NO_HOLDER => true,
        h => n > s.players[h as usize].knights,
    };
    if beat {
        s.largest_army = p as u8;
    }
}

/// Refresh every player's cached victory-point total, then end the game if the
/// turn owner has won.
///
/// Recomputing from components is five adds per player and much harder to get
/// wrong than six separate deltas scattered across `apply`. Twenty operations
/// against a per-decision budget of roughly 1400 cycles is not worth splitting
/// into a change-tracking scheme.
///
/// Only the turn owner can win. Largest army or longest road can transfer to
/// somebody else in the middle of your turn and put them on ten points; they do
/// not win until their own turn comes round.
pub fn refresh(s: &mut GameState) {
    for p in 0..N_PLAYERS {
        s.players[p].vps = s.recompute_vps(p);
    }
    let owner = s.owner() as usize;
    if s.players[owner].vps >= WINNING_VPS {
        s.phase = Phase::GameOver;
    }
}

/// The winner, if the game is over.
pub fn winner(s: &GameState) -> Option<u8> {
    if s.phase != Phase::GameOver {
        return None;
    }
    (0..N_PLAYERS as u8).find(|&p| s.players[p as usize].vps >= WINNING_VPS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::cards::VICTORY_POINT;

    fn fresh() -> (Board, GameState) {
        let b = Board::standard();
        let s = GameState::new(1, &b);
        (b, s)
    }

    #[test]
    fn largest_army_needs_three_and_ties_go_to_the_incumbent() {
        let (_b, mut s) = fresh();
        s.players[0].knights = 2;
        reaward_largest_army(&mut s, 0);
        assert_eq!(s.largest_army, NO_HOLDER, "two knights is not an army");

        s.players[0].knights = 3;
        reaward_largest_army(&mut s, 0);
        assert_eq!(s.largest_army, 0);

        s.players[1].knights = 3;
        reaward_largest_army(&mut s, 1);
        assert_eq!(s.largest_army, 0, "drawing level does not take the card");

        s.players[1].knights = 4;
        reaward_largest_army(&mut s, 1);
        assert_eq!(s.largest_army, 1);
    }

    #[test]
    fn victory_points_add_up_from_their_components() {
        let (_b, mut s) = fresh();
        s.players[0].settlements = 0b111; // 3
        s.players[0].cities = 0b11 << 10; // 4
        s.players[0].devs[VICTORY_POINT as usize] = 1; // 1
        refresh(&mut s);
        assert_eq!(s.players[0].vps, 8);

        s.largest_army = 0;
        refresh(&mut s);
        assert_eq!(s.players[0].vps, 10);
    }

    #[test]
    fn a_victory_point_card_can_win_on_the_turn_it_is_bought() {
        let (_b, mut s) = fresh();
        s.turn = 8; // owner is seat 0
        s.players[0].settlements = 0b1_1111; // 5
        s.players[0].cities = 0b11 << 20; // 4
        refresh(&mut s);
        assert_eq!(s.players[0].vps, 9);
        assert_ne!(s.phase, Phase::GameOver);

        s.players[0].devs[VICTORY_POINT as usize] = 1;
        refresh(&mut s);
        assert_eq!(s.players[0].vps, 10);
        assert_eq!(s.phase, Phase::GameOver);
        assert_eq!(winner(&s), Some(0));
    }

    #[test]
    fn nobody_wins_on_someone_elses_turn() {
        let (_b, mut s) = fresh();
        s.turn = 8; // owner is seat 0
        // Seat 1 is handed ten points while seat 0 is playing.
        s.players[1].settlements = 0b1_1111;
        s.players[1].cities = 0b11 << 20;
        s.players[1].devs[VICTORY_POINT as usize] = 1;
        refresh(&mut s);
        assert_eq!(s.players[1].vps, 10);
        assert_ne!(s.phase, Phase::GameOver, "seat 1 must wait for their turn");

        s.turn = 9; // now it is seat 1's turn
        refresh(&mut s);
        assert_eq!(s.phase, Phase::GameOver);
        assert_eq!(winner(&s), Some(1));
    }
}
