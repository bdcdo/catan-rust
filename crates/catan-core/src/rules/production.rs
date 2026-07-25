//! Dice production, including the bank-depletion rule.

use crate::board::Board;
use crate::cards::N_RESOURCES;
use crate::state::{GameState, N_PLAYERS};
use crate::topology::HEX_INTERSECTIONS;

/// Pay out for `roll`. One or two hexes on a standard board, so this is a loop
/// of one or two iterations.
pub fn distribute(s: &mut GameState, board: &Board, roll: u8) {
    debug_assert!((2..=12).contains(&roll));
    debug_assert!(roll != 7, "seven does not produce");

    // Indexed `[resource][player]`, not the other way round, so the payout pass
    // reads four adjacent bytes per resource instead of striding across the
    // array.
    let mut owed = [[0u8; N_PLAYERS]; N_RESOURCES];
    // Resources anyone is owed at all. One bit per producing hex at most, so at
    // most two on a standard board — which is the point: the payout pass runs
    // over the resources that actually came out, not over all five.
    let mut produced = 0u32;

    let len = board.roll_len[roll as usize] as usize;
    for slot in 0..len {
        let (hex, res) = board.roll_hexes[roll as usize][slot];
        // The robber blocks a hex, not an intersection.
        if hex == s.robber {
            continue;
        }
        let corners = HEX_INTERSECTIONS[hex as usize];
        // Gating this on `corners & s.occupied == 0` — skip a hex nobody has
        // built on, rather than running four players through it — was tried and
        // measured at no difference: 11 184 against 11 191 games/s over five
        // interleaved 50 000-game runs, ranges fully overlapping. A roll turns
        // at most two hexes, so the gate can save at most two four-player passes
        // and costs a branch on every one that does produce. Not worth the extra
        // dependency on `occupied` being current.
        let row = &mut owed[res as usize];
        let mut any = 0u32;
        for (p, ps) in s.players.iter().enumerate() {
            let n =
                (corners & ps.settlements).count_ones() + 2 * (corners & ps.cities).count_ones();
            row[p] += n as u8;
            any |= n;
        }
        if any != 0 {
            produced |= 1 << res;
        }
    }

    let mut rest = produced;
    while rest != 0 {
        let r = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let row = owed[r];

        let total: u32 = row.iter().map(|&n| n as u32).sum();
        let stock = s.bank[r] as u32;
        if total <= stock {
            for (p, &n) in row.iter().enumerate() {
                s.players[p].hand[r] += n;
            }
            s.bank[r] -= total as u8;
            continue;
        }
        // The bank cannot cover every claim. The official rule: if more than one
        // player is owed this resource, nobody gets any; if exactly one is, they
        // take whatever is left. This is a top-three differential-test failure
        // mode, so it gets its own golden test.
        let claimants = row.iter().filter(|&&n| n > 0).count();
        if claimants == 1 {
            let p = row.iter().position(|&n| n > 0).unwrap();
            s.players[p].hand[r] += stock as u8;
            s.bank[r] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::cards::WOOD;
    use crate::topology::N_HEXES;

    /// Every hex produces wood, on the standard number layout, so production is
    /// easy to reason about while the roll table stays realistic.
    fn wood_board() -> Board {
        let std = Board::standard();
        let mut res = [WOOD; N_HEXES];
        res[std.desert as usize] = crate::cards::DESERT;
        Board::new(res, std.hex_number, crate::board::STANDARD_PORT_KINDS)
    }

    /// A producing hex, and the roll that pays it out.
    fn a_hex(b: &Board) -> (u8, u8) {
        let h = (0..N_HEXES as u8).find(|&h| h != b.desert).unwrap();
        (h, b.hex_number[h as usize])
    }

    /// Re-derive `occupied` and `blocked` after a test has planted buildings by
    /// writing the bitboards directly.
    ///
    /// The engine maintains these in `place_settlement`, and a property test
    /// asserts they never drift, so a fixture that sets `settlements` and
    /// `cities` and stops is describing a state the engine cannot reach. Nothing
    /// in `distribute` reads them today, but a fixture is cheaper to keep honest
    /// than to debug later.
    fn settle(s: &mut GameState) {
        let (occ, blk) = s.recompute_occupancy();
        s.occupied = occ;
        s.blocked = blk;
    }

    #[test]
    fn cities_pay_double_and_the_robber_blocks() {
        let b = wood_board();
        let mut s = GameState::new(1, &b);
        let (hex, roll) = a_hex(&b);
        let corners = HEX_INTERSECTIONS[hex as usize];
        let v0 = corners.trailing_zeros();
        let v1 = 63 - (corners & !(1u64 << v0)).leading_zeros();
        s.players[0].settlements = 1u64 << v0;
        s.players[0].cities = 1u64 << v1;
        s.robber = b.desert;
        settle(&mut s);

        distribute(&mut s, &b, roll);
        // Settlement 1 + city 2 from this hex, plus nothing else since no other
        // hex has any building on it.
        assert_eq!(s.players[0].hand[WOOD as usize], 3);

        // Now block it.
        let before = s.players[0].hand[WOOD as usize];
        s.robber = hex;
        distribute(&mut s, &b, roll);
        assert_eq!(
            s.players[0].hand[WOOD as usize], before,
            "robber blocks the hex"
        );
    }

    #[test]
    fn a_sole_claimant_takes_what_is_left() {
        let b = wood_board();
        let mut s = GameState::new(1, &b);
        let (hex, roll) = a_hex(&b);
        let corners = HEX_INTERSECTIONS[hex as usize];
        s.players[0].settlements = corners; // 6 corners, so 6 wood owed
        s.robber = b.desert;
        settle(&mut s);
        s.bank[WOOD as usize] = 4;

        distribute(&mut s, &b, roll);
        assert_eq!(
            s.players[0].hand[WOOD as usize], 4,
            "takes the remaining stock"
        );
        assert_eq!(s.bank[WOOD as usize], 0);
    }

    #[test]
    fn nobody_gets_anything_when_two_players_would_share_a_short_bank() {
        let b = wood_board();
        let mut s = GameState::new(1, &b);
        let (hex, roll) = a_hex(&b);
        let corners = HEX_INTERSECTIONS[hex as usize];
        let bits: Vec<u32> = (0..64).filter(|i| corners & (1u64 << i) != 0).collect();
        // Three corners each, so six wood owed in total between two players.
        s.players[0].settlements = bits[0..3].iter().fold(0, |a, &i| a | (1u64 << i));
        s.players[1].settlements = bits[3..6].iter().fold(0, |a, &i| a | (1u64 << i));
        s.robber = b.desert;
        settle(&mut s);
        s.bank[WOOD as usize] = 5;

        distribute(&mut s, &b, roll);
        assert_eq!(s.players[0].hand[WOOD as usize], 0);
        assert_eq!(s.players[1].hand[WOOD as usize], 0);
        assert_eq!(s.bank[WOOD as usize], 5, "the bank is untouched");
    }

    #[test]
    fn resources_are_conserved() {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        // Scatter some buildings around.
        s.players[0].settlements = 0b1010_1010_1010;
        s.players[1].cities = 0b0101_0101_0000 << 12;
        settle(&mut s);
        for roll in [2u8, 3, 4, 5, 6, 8, 9, 10, 11, 12] {
            distribute(&mut s, &b, roll);
            for r in 0..N_RESOURCES {
                let held: u32 = s.players.iter().map(|p| p.hand[r] as u32).sum();
                assert_eq!(
                    held + s.bank[r] as u32,
                    19,
                    "resource {r} after roll {roll}"
                );
            }
        }
    }
}
