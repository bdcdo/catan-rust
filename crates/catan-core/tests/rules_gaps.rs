//! The rules paths issue #18 found with no test at all.
//!
//! Each of these was reachable only through random playout, which means a
//! regression in one would show up as a changed aggregate somewhere else — a
//! win-rate drift, an `actions/game` that moved — rather than as a failure naming
//! the rule.

mod common;

use catan_core::action::*;
use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::legal::flag;
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, Phase, SETUP_TURNS, flags};
use catan_core::topology::*;
use common::*;

/// A seat about to roll, with the dice untouched.
fn at_the_roll(seed: u64) -> (Board, GameState) {
    let b = Board::standard();
    let mut s = GameState::new(seed, &b);
    s.turn = SETUP_TURNS;
    s.current = 0;
    s.phase = Phase::Roll;
    (b, s)
}

/// The smallest seed whose first roll is `want`.
///
/// `rng` is private with no accessor, so no test can force a roll — but the
/// generator is seeded purely from `GameState::new(seed, board)` and setup
/// consumes no randomness, so the first roll is a pure function of the seed and
/// can be predicted with the public `rng` helpers. The tests below still assert
/// the observed outcome rather than trusting the prediction: if setup ever starts
/// drawing, they fail loudly instead of quietly exercising a different path.
fn seed_rolling(want: u8) -> u64 {
    (0..10_000u64)
        .find(|&seed| {
            let mut state = catan_core::rng::seed_state(seed);
            catan_core::rng::roll_2d6(&mut state) == want
        })
        .expect("some seed in the first ten thousand rolls this")
}

// ---------------------------------------------------------------------------
// Largest army, end to end
// ---------------------------------------------------------------------------

/// The card moving from one player to another through `apply`, with the swing.
///
/// `victory.rs` sets `knights` by hand and calls `reaward_largest_army` directly.
/// Nothing drove `K_PLAY_KNIGHT` through `apply` to watch the card change hands —
/// which is the path that has to move four victory points and set up the robber.
#[test]
fn playing_knights_takes_the_largest_army_from_its_holder() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.turn_flags = flags::ROLLED;
    s.phase = Phase::Main;

    // Seat 1 already holds it with three.
    s.players[1].knights = MIN_LARGEST_ARMY;
    s.players[1].devs_played[KNIGHT as usize] = MIN_LARGEST_ARMY;
    s.dev_deck[KNIGHT as usize] -= MIN_LARGEST_ARMY;
    s.largest_army = 1;
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[1].vps, 2, "largest army is worth two points");

    // Seat 0 holds four knights, none bought this turn.
    let mine = MIN_LARGEST_ARMY + 1;
    s.players[0].devs[KNIGHT as usize] = mine;
    s.dev_deck[KNIGHT as usize] -= mine;
    s.current = 0;
    rules::victory::refresh(&mut s);

    // Three knights draw level, which is not enough: the holder keeps it.
    for i in 0..MIN_LARGEST_ARMY {
        s.turn_flags = flags::ROLLED; // one card per turn, so clear the budget
        rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
        assert_eq!(s.phase, Phase::MoveRobber, "a knight moves the robber");
        // Resolve the robber so the turn can continue.
        let target = (0..N_HEXES as u8).find(|&h| h != s.robber).unwrap();
        rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, target));
        assert_eq!(s.phase, Phase::Main, "post-roll, control returns to Main");
        assert_eq!(s.players[0].knights, i + 1);
        if i + 1 < MIN_LARGEST_ARMY {
            assert_eq!(s.largest_army, 1);
        }
    }
    assert_eq!(
        s.largest_army, 1,
        "three against three goes to the incumbent"
    );
    assert_eq!(s.players[0].vps, 0);
    assert_eq!(s.players[1].vps, 2);

    // The fourth takes it, and four points change hands.
    s.turn_flags = flags::ROLLED;
    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.players[0].knights, MIN_LARGEST_ARMY + 1);
    assert_eq!(s.largest_army, 0, "four knights beats three");
    assert_eq!(s.players[0].vps, 2, "the new holder gains two");
    assert_eq!(s.players[1].vps, 0, "the old holder loses two");
    // And the cards are conserved: played, not vanished.
    assert_eq!(s.players[0].devs[KNIGHT as usize], 0);
    assert_eq!(
        s.players[0].devs_played[KNIGHT as usize],
        MIN_LARGEST_ARMY + 1
    );
}

// ---------------------------------------------------------------------------
// The pre-roll window
// ---------------------------------------------------------------------------

/// `K_SKIP` in `RoadBuilding`, played before the dice.
///
/// The existing goldens set `ROLLED`, so only the `→ Main` direction of
/// `after_dev_card` was exercised. Played before the roll, the same skip has to
/// come back to `Roll` — otherwise the owner loses a whole turn of production,
/// which is the bug the pre-roll fixtures exist to catch.
#[test]
fn road_building_skipped_before_the_dice_returns_to_the_roll() {
    let (b, mut s) = about_to_roll_holding(ROAD_BUILDING);
    // No settlements, so no road is placeable anywhere.
    rules::apply(&mut s, &b, Action::new(K_PLAY_ROAD_BUILDING, 0));
    assert_eq!(s.phase, Phase::RoadBuilding1);

    let la = legal(&s);
    assert_eq!(la.roads, 0, "nothing to attach a road to");
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0).kind(), K_SKIP);

    rules::apply(&mut s, &b, Action::new(K_SKIP, 0));
    assert_eq!(
        s.phase,
        Phase::Roll,
        "a card played before the dice must hand control back to Roll"
    );
    // And the dice are still there to be thrown.
    assert!(legal(&s).flags & (1 << flag::ROLL) != 0);
}

/// The same for `YearOfPlenty` with an empty bank.
#[test]
fn year_of_plenty_skipped_before_the_dice_returns_to_the_roll() {
    let (b, mut s) = about_to_roll_holding(YEAR_OF_PLENTY);
    // Empty the bank into a player, so nothing can be chosen.
    for r in 0..N_RESOURCES {
        s.players[3].hand[r] = s.bank[r];
        s.bank[r] = 0;
    }
    rules::apply(&mut s, &b, Action::new(K_PLAY_YEAR_OF_PLENTY, 0));
    assert_eq!(s.phase, Phase::YearOfPlenty1);

    let la = legal(&s);
    assert_eq!(la.count(), 1, "an empty bank offers only the skip");
    assert_eq!(la.select(0).kind(), K_SKIP);

    rules::apply(&mut s, &b, Action::new(K_SKIP, 0));
    assert_eq!(s.phase, Phase::Roll);
}

/// A completely empty bank in `YearOfPlenty1`, which is the only way the
/// generator's `la.flags == 0` guard is reached on the *first* pick.
///
/// The existing golden empties the bank between the two picks, so it only ever
/// took that branch in `YearOfPlenty2`.
#[test]
fn an_empty_bank_offers_the_skip_on_the_first_pick_too() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.turn_flags = flags::ROLLED;
    s.current = 0;
    s.phase = Phase::YearOfPlenty1;
    for r in 0..N_RESOURCES {
        s.players[2].hand[r] = s.bank[r];
        s.bank[r] = 0;
    }
    let la = legal(&s);
    assert_eq!(la.flags, 1 << flag::SKIP);
    rules::apply(&mut s, &b, Action::new(K_SKIP, 0));
    assert_eq!(s.phase, Phase::Main, "ROLLED is set, so back to Main");
}

/// A knight before the roll that finds a victim, steals, and returns to `Roll`.
///
/// The existing pre-roll knight test moves the robber to a hex with nobody on it,
/// so only the no-steal branch was covered before the dice.
#[test]
fn a_knight_before_the_dice_can_steal_and_still_return_to_the_roll() {
    let (b, mut s) = about_to_roll_holding(KNIGHT);

    // Seat 1 settles on a hex with a card in hand.
    let hex = 9u8; // the centre hex
    let corner = HEX_INTERSECTIONS[hex as usize].trailing_zeros() as u8;
    settle(&mut s, &b, 1, corner);
    give(&mut s, 1, [1, 0, 0, 0, 0]);

    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.phase, Phase::MoveRobber);
    rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, hex));
    assert_eq!(s.phase, Phase::Steal, "a carded victim must be offered");

    let la = legal(&s);
    assert_eq!(la.count(), 1);
    let steal = la.select(0);
    assert_eq!(steal.kind(), K_STEAL_FROM);
    assert_eq!(steal.arg(), 1);

    rules::apply(&mut s, &b, steal);
    assert_eq!(s.players[0].hand_size(), 1, "the card moved");
    assert_eq!(s.players[1].hand_size(), 0);
    assert_eq!(
        s.phase,
        Phase::Roll,
        "the dice have still not been thrown, so control returns to Roll"
    );
    assert_eq!(s.current, 0);
}

/// A card played before the dice that ends the game, with the roll never made.
#[test]
fn a_knight_before_the_dice_can_win_the_game() {
    let (b, mut s) = about_to_roll_holding(KNIGHT);
    // Two knights already played, so the third is the one that awards the card.
    s.players[0].knights = MIN_LARGEST_ARMY - 1;
    s.players[0].devs_played[KNIGHT as usize] = MIN_LARGEST_ARMY - 1;
    s.dev_deck[KNIGHT as usize] -= MIN_LARGEST_ARMY - 1;

    // Eight points from four cities. The deck holds only five victory-point
    // cards, so buildings are the only way to reach eight.
    let mut placed = Vec::new();
    for v in 0..N_INTERSECTIONS as u8 {
        if placed.len() == 4 {
            break;
        }
        if s.blocked & (1u64 << v) == 0 {
            settle(&mut s, &b, 0, v);
            placed.push(v);
        }
    }
    assert_eq!(placed.len(), 4);
    // Upgrading returns the settlement piece to the supply, so the buildings —
    // and therefore `occupied` and `blocked` — do not move.
    s.players[0].cities = s.players[0].settlements;
    s.players[0].settlements = 0;
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 8, "four cities are eight points");
    assert_eq!(
        s.turn_flags & flags::ROLLED,
        0,
        "the dice are still unthrown"
    );

    // The third knight is the tenth point.
    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.largest_army, 0);
    assert_eq!(s.players[0].vps, WINNING_VPS);
    assert_eq!(
        s.phase,
        Phase::GameOver,
        "ten points ends the game even before the dice"
    );
    assert_eq!(rules::victory::winner(&s), Some(0));
    assert_eq!(legal(&s).count(), 0);
}

// ---------------------------------------------------------------------------
// The seven
// ---------------------------------------------------------------------------

/// Rolling an actual seven, rather than setting the phase by hand.
///
/// Every existing fixture reaches `Discard` by assignment or by calling
/// `next_discarder` directly, so `K_ROLL → begin_seven` was only ever reached
/// through random playout.
#[test]
fn rolling_a_seven_opens_the_discard_phase() {
    let seed = seed_rolling(7);
    let (b, mut s) = at_the_roll(seed);
    give(&mut s, 2, [8, 0, 0, 0, 0]);

    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));

    assert_ne!(s.turn_flags & flags::ROLLED, 0, "the dice were thrown");
    assert_eq!(
        s.phase,
        Phase::Discard,
        "seed {seed} was chosen because it rolls a seven"
    );
    assert_eq!(s.current, 2, "the only over-full hand is asked");
    assert_eq!(s.discard_owed, 4);
    assert_eq!(legal(&s).flags, 1 << (flag::DISCARD_RESOURCE + WOOD as u32));

    for _ in 0..4 {
        rules::apply(&mut s, &b, Action::new(K_DISCARD, WOOD));
    }
    assert_eq!(s.players[2].hand_size(), 4, "eight cards lose four");
    assert_eq!(s.phase, Phase::MoveRobber);
    assert_eq!(s.current, 0, "control returns to the turn owner");
}

/// A seven that does *not* open the discard phase, through the same path.
#[test]
fn rolling_a_seven_with_small_hands_goes_straight_to_the_robber() {
    let seed = seed_rolling(7);
    let (b, mut s) = at_the_roll(seed);
    give(&mut s, 2, [7, 0, 0, 0, 0]); // exactly at the limit
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
    assert_eq!(s.phase, Phase::MoveRobber);
    assert_eq!(s.players[2].hand_size(), 7, "seven cards are safe");
}

/// A referee with its own dice resolves the sum it threw, and the state's
/// generator, which `==` compares, does not move.
#[test]
fn a_roll_given_from_outside_leaves_the_generator_alone() {
    let (b, s) = at_the_roll(1);
    let mut after = s;
    rules::resolve_roll(&mut after, &b, 7);
    assert_eq!(after.phase, Phase::MoveRobber);
    after.phase = Phase::Roll;
    after.turn_flags &= !flags::ROLLED;
    assert!(after == s, "something besides the phase and the flag moved");
}

/// A second roll in one turn would pay production twice.
#[test]
#[should_panic(expected = "rolled outside the roll phase")]
fn a_roll_given_from_outside_is_refused_after_the_roll() {
    let (b, mut s) = at_the_roll(1);
    rules::resolve_roll(&mut s, &b, 8);
    rules::resolve_roll(&mut s, &b, 8);
}

#[test]
#[should_panic(expected = "two dice cannot show 1")]
fn a_roll_given_from_outside_has_to_be_a_sum_of_two_dice() {
    let (b, mut s) = at_the_roll(1);
    rules::resolve_roll(&mut s, &b, 1);
}

/// A roll that is not seven pays out and moves to `Main`, through `apply`.
#[test]
fn rolling_anything_else_pays_out_and_opens_the_main_phase() {
    let seed = seed_rolling(8);
    let (b, mut s) = at_the_roll(seed);
    let before: u32 = s.bank.iter().map(|&c| c as u32).sum();
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
    assert_eq!(s.phase, Phase::Main);
    // Nobody has built anything, so nothing is produced — but the phase moved.
    let after: u32 = s.bank.iter().map(|&c| c as u32).sum();
    assert_eq!(before, after);
}

/// Three and four seats over the limit at once.
///
/// The turn owner is seat 1, so an order anchored at the owner would ask seat 0
/// last instead of first.
#[test]
fn every_over_full_hand_discards_once_from_the_lowest_seat() {
    for over in [3usize, 4] {
        let b = Board::standard();
        let mut s = GameState::new(1, &b);
        s.turn = SETUP_TURNS + 1; // owner is seat 1, not the first to be asked
        s.current = s.owner();
        assert_eq!(s.current, 1);

        // A different resource each, so the bank can fund all of them.
        for (p, r) in (0..over).zip(0..N_RESOURCES) {
            let mut hand = [0u8; N_RESOURCES];
            hand[r] = 9;
            give(&mut s, p, hand);
        }
        let owed: Vec<usize> = (0..N_PLAYERS)
            .filter(|&p| rules::robber::owes_discard(&s, p))
            .collect();
        assert_eq!(owed.len(), over);

        s.turn_flags = flags::ROLLED;
        rules::begin_seven(&mut s);
        assert_eq!(s.phase, Phase::Discard);
        assert_eq!(s.current, 0, "the scan starts at the lowest seat");

        let mut asked = Vec::new();
        while s.phase == Phase::Discard {
            if asked.last().copied() != Some(s.current) {
                asked.push(s.current);
            }
            let a = legal(&s).select(0);
            rules::apply(&mut s, &b, a);
        }
        assert_eq!(s.phase, Phase::MoveRobber);
        assert_eq!(
            asked.len(),
            over,
            "each over-full hand is asked exactly once"
        );
        // Seat order, whoever is on turn.
        let expect: Vec<u8> = owed.iter().map(|&p| p as u8).collect();
        assert_eq!(asked, expect);
        for p in 0..over {
            assert_eq!(s.players[p].hand_size(), 5, "nine cards lose four");
        }
        check_invariants(&s, &b);
    }
}

/// The largest hand the rules allow to accumulate, discarded in one go.
#[test]
fn a_maximum_hand_discards_half_of_twenty() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.current = 0;
    give(&mut s, 0, [4, 4, 4, 4, 4]);
    assert_eq!(s.players[0].hand_size(), 20);

    s.turn_flags = flags::ROLLED;
    rules::begin_seven(&mut s);
    assert_eq!(s.phase, Phase::Discard);
    assert_eq!(s.discard_owed, 10);
    while s.phase == Phase::Discard {
        let a = legal(&s).select(0);
        rules::apply(&mut s, &b, a);
    }

    assert_eq!(s.players[0].hand_size(), 10, "twenty cards lose ten");
    // Ten is still over the seven-card limit, and that is correct: the rule is
    // "give up half", not "get under the limit". What must not happen is being
    // asked a second time — which is exactly the bug #17 fixed, where fifteen
    // cards lost eleven instead of seven.
    assert!(rules::robber::owes_discard(&s, 0));
    assert_eq!(
        s.phase,
        Phase::MoveRobber,
        "the discard phase must not reopen on the same player"
    );
    check_invariants(&s, &b);
}

// ---------------------------------------------------------------------------
// Bank depletion
// ---------------------------------------------------------------------------

/// Two corners of `hex` that are not adjacent, so both can be settled.
///
/// A hex's six corners form a cycle, and index order is not walk order, so
/// "corner 0 and corner 2" is not reliably a legal pair — the distance rule
/// rejects it about as often as not.
fn two_corners_apart(hex: u8) -> (u8, u8) {
    let corners: Vec<u8> = (0..N_INTERSECTIONS as u8)
        .filter(|&v| HEX_INTERSECTIONS[hex as usize] & (1u64 << v) != 0)
        .collect();
    for &a in &corners {
        for &b in &corners {
            if a != b && NEIGHBOR_MASK[a as usize] & (1u64 << b) == 0 {
                return (a, b);
            }
        }
    }
    panic!("a hex has six corners; two of them are not adjacent");
}

/// A board where every producing hex yields `resource`, so a single roll's payout
/// is easy to reason about against one bank stock.
///
/// The numbers still have to be a legal layout — at most three hexes per token —
/// so they are dealt round the ten valid tokens and the caller is told which token
/// landed on the hex it cares about.
fn single_resource_board(resource: u8) -> (Board, [u8; N_HEXES]) {
    const TOKENS: [u8; 10] = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12];
    let standard = Board::standard();
    let mut hex_resource = [resource; N_HEXES];
    let mut hex_number = [0u8; N_HEXES];
    let mut next = 0usize;
    for h in 0..N_HEXES {
        if h as u8 == standard.desert {
            hex_resource[h] = DESERT;
            continue;
        }
        hex_number[h] = TOKENS[next % TOKENS.len()];
        next += 1;
    }
    (
        Board::new(hex_resource, hex_number, standard.port_kind),
        hex_number,
    )
}

/// The `total == stock` boundary.
///
/// Both existing production tests use `total > stock`, so the `<=` that decides
/// whether anybody is paid was only ever evaluated strictly. One off-by-one in
/// that comparison would take the whole payout away at exactly full demand.
#[test]
fn a_payout_that_exactly_empties_the_bank_is_paid() {
    let (b, numbers) = single_resource_board(WOOD);
    let mut s = GameState::new(1, &b);

    // Two seats on the same hex, so two cards are owed for one roll.
    let hex = (0..N_HEXES as u8).find(|&h| h != b.desert).unwrap();
    let roll = numbers[hex as usize];
    let (first, second) = two_corners_apart(hex);
    settle(&mut s, &b, 0, first);
    settle(&mut s, &b, 1, second);

    // Leave exactly two wood in the bank by moving the rest into a third hand.
    let owed = 2u8;
    let surplus = s.bank[WOOD as usize] - owed;
    give(&mut s, 3, [surplus, 0, 0, 0, 0]);
    assert_eq!(s.bank[WOOD as usize], owed);

    rules::production::distribute(&mut s, &b, roll);

    assert_eq!(s.bank[WOOD as usize], 0, "the bank is exactly emptied");
    assert_eq!(s.players[0].hand[WOOD as usize], 1);
    assert_eq!(s.players[1].hand[WOOD as usize], 1);
    check_invariants(&s, &b);
}

/// One card short of the same demand pays nobody.
#[test]
fn a_payout_one_short_of_the_bank_pays_nobody() {
    let (b, numbers) = single_resource_board(WOOD);
    let mut s = GameState::new(1, &b);
    let hex = (0..N_HEXES as u8).find(|&h| h != b.desert).unwrap();
    let roll = numbers[hex as usize];
    let (first, second) = two_corners_apart(hex);
    settle(&mut s, &b, 0, first);
    settle(&mut s, &b, 1, second);

    let surplus = s.bank[WOOD as usize] - 1;
    give(&mut s, 3, [surplus, 0, 0, 0, 0]);
    assert_eq!(s.bank[WOOD as usize], 1);

    rules::production::distribute(&mut s, &b, roll);
    assert_eq!(s.bank[WOOD as usize], 1, "two claimants, one card: nobody");
    assert_eq!(s.players[0].hand[WOOD as usize], 0);
    assert_eq!(s.players[1].hand[WOOD as usize], 0);
}

/// A sole claimant owed from two hexes of the same resource, against a short
/// bank, takes what there is.
#[test]
fn a_sole_claimant_owed_twice_takes_what_the_bank_has() {
    // A vertex on two producing hexes, with both of those hexes carrying the same
    // token, so one roll owes the same player twice.
    let standard = Board::standard();
    let v = (0..N_INTERSECTIONS as u8)
        .find(|&v| {
            INTERSECTION_HEXES[v as usize]
                .iter()
                .filter(|&&h| h != NONE && h != standard.desert)
                .count()
                >= 2
        })
        .expect("some intersection touches two producing hexes");
    let pair: Vec<u8> = INTERSECTION_HEXES[v as usize]
        .iter()
        .copied()
        .filter(|&h| h != NONE && h != standard.desert)
        .take(2)
        .collect();

    const TOKENS: [u8; 10] = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12];
    let roll = 8u8;
    let mut hex_resource = [WOOD; N_HEXES];
    let mut hex_number = [0u8; N_HEXES];
    let mut next = 0usize;
    for h in 0..N_HEXES {
        if h as u8 == standard.desert {
            hex_resource[h] = DESERT;
            continue;
        }
        if pair.contains(&(h as u8)) {
            hex_number[h] = roll;
        } else {
            // Anything but `roll`, so exactly the two hexes above produce.
            while TOKENS[next % TOKENS.len()] == roll {
                next += 1;
            }
            hex_number[h] = TOKENS[next % TOKENS.len()];
            next += 1;
        }
    }
    let b = Board::new(hex_resource, hex_number, standard.port_kind);
    let mut s = GameState::new(1, &b);
    settle(&mut s, &b, 0, v);

    // One card in the bank against two owed.
    let surplus = s.bank[WOOD as usize] - 1;
    give(&mut s, 3, [surplus, 0, 0, 0, 0]);

    rules::production::distribute(&mut s, &b, roll);
    assert_eq!(
        s.players[0].hand[WOOD as usize], 1,
        "a sole claimant is paid what is left, even short"
    );
    assert_eq!(s.bank[WOOD as usize], 0);
    check_invariants(&s, &b);
}

/// The setup payout's bank gate, which pays nothing when the bank is empty.
///
/// Unreachable in a real game — the bank is full during setup — and a divergence
/// risk against Catanatron at M3, so it gets a test that says what this engine
/// does.
#[test]
fn the_setup_payout_pays_nothing_from_an_empty_bank() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS / 2; // the paying round
    s.current = s.owner();
    let p = s.current as usize;

    // A vertex touching three producing hexes, so three cards would be owed.
    let v = (0..N_INTERSECTIONS as u8)
        .find(|&v| {
            INTERSECTION_HEXES[v as usize]
                .iter()
                .filter(|&&h| h != NONE && b.hex_resource[h as usize] != DESERT)
                .count()
                == 3
        })
        .expect("some intersection touches three producing hexes");

    // Empty the bank into another seat first.
    let hand = s.bank;
    let other = (p + 1) % N_PLAYERS;
    give(&mut s, other, hand);
    assert_eq!(s.bank, [0; N_RESOURCES]);

    s.phase = Phase::SetupSettlement;
    rules::apply(&mut s, &b, Action::new(K_BUILD_SETTLEMENT, v));

    assert_eq!(
        s.players[p].hand_size(),
        0,
        "an empty bank pays nothing, rather than going negative"
    );
    assert_eq!(s.phase, Phase::SetupRoad);
    check_invariants(&s, &b);
}

/// And the same placement against a full bank pays one per producing hex, which
/// is the branch the gate normally takes.
#[test]
fn the_setup_payout_pays_one_per_producing_hex() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS / 2;
    s.current = s.owner();
    let p = s.current as usize;

    for want in [1usize, 3] {
        let mut fresh = s;
        let v = (0..N_INTERSECTIONS as u8)
            .find(|&v| {
                fresh.blocked & (1u64 << v) == 0
                    && INTERSECTION_HEXES[v as usize]
                        .iter()
                        .filter(|&&h| h != NONE && b.hex_resource[h as usize] != DESERT)
                        .count()
                        == want
            })
            .expect("such an intersection exists");
        fresh.phase = Phase::SetupSettlement;
        rules::apply(&mut fresh, &b, Action::new(K_BUILD_SETTLEMENT, v));
        assert_eq!(
            fresh.players[p].hand_size() as usize,
            want,
            "a vertex on {want} producing hexes pays {want}"
        );
        check_invariants(&fresh, &b);
    }
}
