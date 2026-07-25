//! Hand-built positions for the rules that are easy to get subtly wrong.
//!
//! These are written against the public API only, and they construct states
//! directly rather than replaying into them, so a failure points at one rule
//! rather than at a long history.

use catan_core::action::*;
use catan_core::board::{Board, GENERIC_PORT};
use catan_core::cards::*;
use catan_core::legal::{LegalActions, flag};
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, NO_HOLDER, Phase, flags};
use catan_core::topology::*;

fn fresh() -> (Board, GameState) {
    let b = Board::standard();
    let s = GameState::new(1, &b);
    (b, s)
}

/// A state where the turn owner has just thrown the dice on turn 8 — what
/// [`rules::begin_seven`] is entitled to assume.
///
/// `fresh()` leaves the phase in setup with the dice unthrown, and a seven
/// resolved from there is as unreachable as a `Phase::Discard` whose
/// `discard_owed` was set by hand. Going through `begin_seven` is only honest if
/// the state handed to it is reachable too.
fn after_the_roll() -> (Board, GameState) {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.phase = Phase::Roll;
    s.turn_flags = flags::ROLLED;
    s.current = s.owner();
    (b, s)
}

/// Put a settlement down the way `apply` would, so derived fields stay honest.
fn settle(s: &mut GameState, board: &Board, p: usize, v: u8) {
    s.current = p as u8;
    s.phase = Phase::SetupSettlement;
    let before = s.turn;
    s.turn = 0; // first round, so no starting resources are handed out
    rules::apply(s, board, Action::new(K_BUILD_SETTLEMENT, v));
    s.turn = before;
}

/// Give `p` a hand and take it out of the bank, so conservation still holds.
/// Writing `players[p].hand` directly builds a state the engine cannot reach.
fn deal(s: &mut GameState, p: usize, hand: [u8; N_RESOURCES]) {
    for (r, &n) in hand.iter().enumerate() {
        assert!(s.bank[r] >= n, "the bank cannot cover this fixture");
        s.bank[r] -= n;
        s.players[p].hand[r] += n;
    }
}

/// Give up `n` cards, always taking the lowest-indexed resource still held.
///
/// Deliberately not the "drain the largest stack" rule the engine used to
/// apply: which cards go is a policy question now, and the fixtures should not
/// re-enshrine the old heuristic as if it were one.
fn discard_n(s: &mut GameState, board: &Board, n: u32) {
    for i in 0..n {
        assert_eq!(s.phase, Phase::Discard, "the phase ended after {i} cards");
        let la = legal(s);
        assert!(la.count() > 0, "an over-full hand with nothing to give");
        rules::apply(s, board, la.select(0));
    }
}

fn road(s: &mut GameState, p: usize, e: u8) {
    s.players[p].roads |= 1u128 << e;
    s.players[p].road_ends |= EDGE_END_MASK[e as usize];
}

fn legal(s: &GameState) -> LegalActions {
    rules::generate(s)
}

// ---------------------------------------------------------------------------
// G1, G2: placement and the distance rule
// ---------------------------------------------------------------------------

#[test]
fn g1_a_fresh_board_offers_every_intersection() {
    let (_b, s) = fresh();
    let la = legal(&s);
    assert_eq!(la.settlements, MASK_54);
    assert_eq!(la.count(), N_INTERSECTIONS as u32);
    assert_eq!(la.roads, 0);
    assert_eq!(la.flags, 0, "no other action is legal during placement");
}

#[test]
fn g2_a_settlement_blocks_itself_and_its_neighbours() {
    let b = Board::standard();

    // An interior intersection has three neighbours, a coastal corner two.
    let interior = (0..N_INTERSECTIONS as u8)
        .find(|&v| INTERSECTION_DEGREE[v as usize] == 3)
        .unwrap();
    let corner = (0..N_INTERSECTIONS as u8)
        .find(|&v| INTERSECTION_DEGREE[v as usize] == 2)
        .unwrap();

    for (v, blocked) in [(interior, 4u32), (corner, 3u32)] {
        let mut s = GameState::new(1, &b);
        settle(&mut s, &b, 0, v);
        s.phase = Phase::SetupSettlement;
        s.current = 1;
        let la = legal(&s);
        assert_eq!(
            la.settlements.count_ones(),
            N_INTERSECTIONS as u32 - blocked,
            "settling on {v} (degree {}) must block {blocked} spots",
            INTERSECTION_DEGREE[v as usize]
        );
        assert_eq!(la.settlements & block_mask(v), 0);
    }

    // Two settlements far enough apart, and the incremental `blocked` still
    // agrees with a from-scratch recompute.
    let mut s = GameState::new(1, &b);
    settle(&mut s, &b, 0, interior);
    let far = (0..N_INTERSECTIONS as u8)
        .find(|&v| s.blocked & (1u64 << v) == 0)
        .unwrap();
    settle(&mut s, &b, 1, far);
    let (occ, blk) = s.recompute_occupancy();
    assert_eq!(s.occupied, occ);
    assert_eq!(s.blocked, blk);
    assert_eq!(s.occupied.count_ones(), 2);
}

// ---------------------------------------------------------------------------
// G8: the second setup settlement pays out
// ---------------------------------------------------------------------------

#[test]
fn g8_the_second_settlement_pays_one_card_per_adjacent_hex() {
    let b = Board::standard();

    // A one-hex corner pays exactly one card. There are 18 such intersections,
    // and the design document's claim that every intersection touches 2-3 hexes
    // would have made this case impossible to reach.
    let one_hex = (0..N_INTERSECTIONS as u8)
        .find(|&v| INTERSECTION_HEX_COUNT[v as usize] == 1)
        .unwrap();
    let three_hex = (0..N_INTERSECTIONS as u8)
        .find(|&v| INTERSECTION_HEX_COUNT[v as usize] == 3)
        .unwrap();

    for (v, expect_max) in [(one_hex, 1u8), (three_hex, 3u8)] {
        let mut s = GameState::new(1, &b);
        s.turn = 4; // second placement round
        s.current = s.owner();
        s.phase = Phase::SetupSettlement;
        let p = s.current as usize;
        rules::apply(&mut s, &b, Action::new(K_BUILD_SETTLEMENT, v));

        // One card per adjacent hex that is not the desert.
        let producing = INTERSECTION_HEXES[v as usize]
            .iter()
            .filter(|&&h| h != NONE && b.hex_resource[h as usize] != DESERT)
            .count() as u8;
        assert_eq!(s.players[p].hand_size(), producing as u32);
        assert!(producing <= expect_max);

        // And the bank paid for it.
        let held: u32 = s.players.iter().map(|q| q.hand_size()).sum();
        let banked: u32 = s.bank.iter().map(|&c| c as u32).sum();
        assert_eq!(held + banked, 19 * N_RESOURCES as u32);
    }
}

#[test]
fn the_first_setup_settlement_pays_nothing() {
    let (b, mut s) = fresh();
    rules::apply(&mut s, &b, Action::new(K_BUILD_SETTLEMENT, 0));
    assert_eq!(s.players[0].hand_size(), 0);
    assert_eq!(s.phase, Phase::SetupRoad);
}

#[test]
fn the_setup_road_must_touch_the_settlement_just_placed() {
    let (b, mut s) = fresh();
    let v = 20u8;
    rules::apply(&mut s, &b, Action::new(K_BUILD_SETTLEMENT, v));
    let la = legal(&s);
    assert_eq!(la.roads, INTERSECTION_EDGE_MASK[v as usize]);
    assert_eq!(la.count(), INTERSECTION_DEGREE[v as usize] as u32);

    // Placing it advances the turn and hands over to the next seat.
    let e = la.select(0).arg();
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e));
    assert_eq!(s.turn, 1);
    assert_eq!(s.current, 1);
    assert_eq!(s.phase, Phase::SetupSettlement);
}

#[test]
fn setup_runs_a_snake_and_ends_in_the_roll_phase() {
    let b = Board::standard();
    let mut s = GameState::new(5, &b);
    let mut seats = Vec::new();
    while s.is_setup() {
        seats.push(s.current);
        let la = legal(&s);
        rules::apply(&mut s, &b, la.select(la.count() / 2));
        let la = legal(&s);
        rules::apply(&mut s, &b, la.select(0));
    }
    assert_eq!(seats, vec![0, 1, 2, 3, 3, 2, 1, 0]);
    assert_eq!(s.phase, Phase::Roll);
    assert_eq!(s.current, 0);
    for p in 0..N_PLAYERS {
        assert_eq!(s.players[p].settlements.count_ones(), 2);
        assert_eq!(s.players[p].roads.count_ones(), 2);
        assert_eq!(s.players[p].vps, 2);
    }
}

// ---------------------------------------------------------------------------
// G6: ports
// ---------------------------------------------------------------------------

#[test]
fn g6_settling_on_a_port_sets_the_bit_and_changes_the_rate() {
    let b = Board::standard();

    // Find the 2:1 wood port and one of its corners.
    let idx = b.port_kind.iter().position(|&k| k == WOOD).unwrap();
    let v = PORT_INTERSECTIONS[idx].trailing_zeros() as u8;

    let mut s = GameState::new(1, &b);
    settle(&mut s, &b, 0, v);
    assert_eq!(s.players[0].ports & (1 << WOOD), 1 << WOOD);
    assert_eq!(s.players[0].trade_rate(WOOD), 2);
    assert_eq!(s.players[0].trade_rate(ORE), 4, "only wood is discounted");

    // Two wood is now enough to trade.
    s.phase = Phase::Main;
    s.current = 0;
    s.turn = 8;
    s.turn_flags = flags::ROLLED;
    s.players[0].hand = [2, 0, 0, 0, 0];
    let la = legal(&s);
    assert!(la.contains(Action::trade(2, WOOD, ORE)));
    assert!(!la.contains(Action::trade(4, ORE, WOOD)), "no ore to give");
    assert!(
        !la.contains(Action::trade(4, WOOD, ORE)),
        "the 4:1 is held but unaffordable on two cards"
    );

    rules::apply(&mut s, &b, Action::trade(2, WOOD, ORE));
    assert_eq!(s.players[0].hand, [0, 0, 0, 0, 1]);
    assert_eq!(s.bank[WOOD as usize], 19 + 2);
    assert_eq!(s.bank[ORE as usize], 19 - 1);
}

#[test]
fn every_rate_the_player_holds_is_legal_at_once() {
    // The 2:1 port does not make the 4:1 illegal, and the two are different
    // actions: one sheds two cards, the other four.
    let b = Board::standard();
    let idx = b.port_kind.iter().position(|&k| k == WOOD).unwrap();
    let v = PORT_INTERSECTIONS[idx].trailing_zeros() as u8;

    let mut s = GameState::new(1, &b);
    settle(&mut s, &b, 0, v);
    s.phase = Phase::Main;
    s.current = 0;
    s.turn = 8;
    s.turn_flags = flags::ROLLED;
    deal(&mut s, 0, [4, 0, 0, 0, 0]);

    let la = legal(&s);
    assert!(la.contains(Action::trade(2, WOOD, ORE)));
    assert!(la.contains(Action::trade(4, WOOD, ORE)));
    assert!(
        !la.contains(Action::trade(3, WOOD, ORE)),
        "a 2:1 port is not a generic port: the rates held are not an interval"
    );
    // Two rates x four receives.
    assert_eq!(la.bank_trades.count_ones(), 8);
}

#[test]
fn the_worse_rate_is_not_dominated() {
    // The reason all rates are generated, and the whole of it: there has to be
    // a position where the *worse* rate is the better play.
    //
    // A trade moves the hand by -(rate - 1), so the worse rate is the one that
    // sheds more cards, and the hand limit is the only thing that ever rewards
    // shedding. Nine cards with a 2:1 wood port is the smallest such position:
    // trading at 2:1 leaves eight, which still owes four on the next seven;
    // trading at 4:1 leaves six, which owes nothing.
    //
    // Nine and not eight. From eight, 2:1 leaves seven and 4:1 leaves five, and
    // seven is at the limit rather than over it -- both branches survive, and
    // the position proves nothing.
    let b = Board::standard();
    let idx = b.port_kind.iter().position(|&k| k == WOOD).unwrap();
    let v = PORT_INTERSECTIONS[idx].trailing_zeros() as u8;

    let mut base = GameState::new(1, &b);
    settle(&mut base, &b, 0, v);
    base.phase = Phase::Main;
    base.current = 0;
    base.turn = 8;
    base.turn_flags = flags::ROLLED;
    deal(&mut base, 0, [9, 0, 0, 0, 0]);

    // The best rate: the better exchange, and the one that pays a discard.
    let mut cheap = base;
    rules::apply(&mut cheap, &b, Action::trade(2, WOOD, ORE));
    assert_eq!(cheap.players[0].hand_size(), 8);
    assert!(
        rules::robber::owes_discard(&cheap, 0),
        "eight is over the limit"
    );
    rules::begin_seven(&mut cheap);
    assert_eq!(cheap.discard_owed, 4, "and the debt is four cards");

    // The worse rate: two cards worse on the exchange, and it walks away.
    let mut dear = base;
    rules::apply(&mut dear, &b, Action::trade(4, WOOD, ORE));
    assert_eq!(dear.players[0].hand_size(), 6);
    assert!(
        !rules::robber::owes_discard(&dear, 0),
        "six is under the limit, so the seven costs nothing"
    );

    // Both are legal from the same position, and they are not the same action.
    let la = legal(&base);
    assert!(la.contains(Action::trade(2, WOOD, ORE)));
    assert!(la.contains(Action::trade(4, WOOD, ORE)));
    assert_ne!(Action::trade(2, WOOD, ORE), Action::trade(4, WOOD, ORE));
}

#[test]
fn a_generic_port_gives_three_to_one_on_everything() {
    let b = Board::standard();
    let idx = b.port_kind.iter().position(|&k| k == GENERIC_PORT).unwrap();
    let v = PORT_INTERSECTIONS[idx].trailing_zeros() as u8;

    let mut s = GameState::new(1, &b);
    settle(&mut s, &b, 0, v);
    for r in 0..N_RESOURCES as u8 {
        assert_eq!(s.players[0].trade_rate(r), 3);
    }

    s.phase = Phase::Main;
    s.current = 0;
    s.turn = 8;
    s.players[0].hand = [3, 0, 0, 0, 0];
    let la = legal(&s);
    // Four possible receives, and no trade the other way.
    assert_eq!(la.bank_trades.count_ones(), 4);
}

#[test]
fn a_trade_needs_the_bank_to_hold_the_resource() {
    let (_b, mut s) = fresh();
    s.phase = Phase::Main;
    s.turn = 8;
    s.current = 0;
    s.players[0].hand = [4, 0, 0, 0, 0];
    s.bank = [19, 0, 0, 0, 1];
    let la = legal(&s);
    assert!(la.contains(Action::trade(4, WOOD, ORE)));
    assert!(
        !la.contains(Action::trade(4, WOOD, BRICK)),
        "bank has no brick"
    );
    assert_eq!(la.bank_trades.count_ones(), 1);
}

// ---------------------------------------------------------------------------
// G4, G11: the seven
// ---------------------------------------------------------------------------

#[test]
fn g11_a_seven_with_no_large_hands_goes_straight_to_the_robber() {
    let (_b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::Roll;
    for p in 0..N_PLAYERS {
        s.players[p].hand = [7, 0, 0, 0, 0]; // exactly at the limit
    }
    // Rather than hoping the dice come up seven, check the scan that `apply`
    // consults when they do.
    s.turn_flags |= flags::ROLLED;
    assert_eq!(
        catan_core::rules::robber::next_discarder(&s),
        None,
        "seven cards is not over the limit"
    );

    s.players[1].hand = [8, 0, 0, 0, 0];
    assert_eq!(catan_core::rules::robber::next_discarder(&s), Some(1));
}

#[test]
fn g4_discarding_cycles_through_every_over_full_hand() {
    let (b, mut s) = after_the_roll();
    deal(&mut s, 0, [9, 0, 0, 0, 0]);
    deal(&mut s, 2, [0, 0, 8, 0, 0]);

    rules::begin_seven(&mut s);
    assert_eq!(s.phase, Phase::Discard);
    assert_eq!(s.current, 0);
    assert_eq!(s.discard_owed, 4, "nine cards means giving up four");

    // One card at a time, and with a single resource in hand it is forced.
    let la = legal(&s);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_DISCARD, WOOD));

    discard_n(&mut s, &b, 4);
    assert_eq!(s.players[0].hand_size(), 5);
    assert_eq!(s.phase, Phase::Discard);
    assert_eq!(s.current, 2, "seat 2 still owes a discard");
    assert_eq!(s.discard_owed, 4);

    discard_n(&mut s, &b, 4);
    assert_eq!(s.players[2].hand_size(), 4);
    assert_eq!(s.phase, Phase::MoveRobber);
    assert_eq!(s.current, 0, "control returns to the turn owner");
    assert_eq!(s.discard_owed, 0);

    // Everything discarded went back to the bank.
    for r in 0..N_RESOURCES {
        let held: u32 = s.players.iter().map(|p| p.hand[r] as u32).sum();
        assert_eq!(held + s.bank[r] as u32, 19, "resource {r}");
    }
}

#[test]
fn a_discard_is_a_real_choice_when_more_than_one_resource_is_held() {
    // The whole point of the per-card model: the player picks, and the picks
    // are independent. Two seats, same hand, different cards given up.
    let (b, mut s) = after_the_roll();
    deal(&mut s, 0, [4, 4, 0, 0, 0]);

    rules::begin_seven(&mut s);
    assert_eq!(s.discard_owed, 4);
    let la = legal(&s);
    assert_eq!(la.count(), 2, "wood or brick, and it is the player's call");
    assert!(la.contains(Action::new(K_DISCARD, WOOD)));
    assert!(la.contains(Action::new(K_DISCARD, BRICK)));

    // Give up all four from brick, which no engine-side heuristic would pick:
    // draining the largest stack would have alternated.
    for _ in 0..4 {
        rules::apply(&mut s, &b, Action::new(K_DISCARD, BRICK));
    }
    assert_eq!(s.players[0].hand, [4, 0, 0, 0, 0]);
    assert_eq!(s.phase, Phase::MoveRobber);
}

#[test]
fn a_discard_offers_only_resources_actually_held() {
    let (_b, mut s) = after_the_roll();
    deal(&mut s, 0, [8, 0, 0, 0, 2]);

    rules::begin_seven(&mut s);
    assert_eq!(s.discard_owed, 5, "ten cards means giving up five");
    let la = legal(&s);
    assert_eq!(la.count(), 2);
    assert!(la.contains(Action::new(K_DISCARD, WOOD)));
    assert!(la.contains(Action::new(K_DISCARD, ORE)));
    for r in [BRICK, SHEEP, WHEAT] {
        assert!(
            !la.contains(Action::new(K_DISCARD, r)),
            "resource {r} is not in hand"
        );
    }
}

#[test]
fn g27_a_hand_of_fifteen_discards_seven_once_and_is_not_asked_again() {
    // The rule is floor(n / 2), taken once. Fifteen cards therefore leave
    // eight, legitimately still over the limit. Asking again — which is what a
    // scan anchored on the turn owner does — would take four more and leave
    // four, giving up eleven of fifteen.
    let (b, mut s) = after_the_roll();
    deal(&mut s, 0, [3, 3, 3, 3, 3]);
    deal(&mut s, 2, [0, 0, 9, 0, 0]);

    rules::begin_seven(&mut s);
    assert_eq!(s.current, 0);
    assert_eq!(s.discard_owed, 7, "fifteen cards means giving up seven");
    assert_eq!(legal(&s).count(), 5, "every resource is a candidate");

    discard_n(&mut s, &b, 7);
    assert_eq!(
        s.players[0].hand_size(),
        8,
        "fifteen cards means discarding seven, and keeping eight is legal"
    );
    assert_eq!(
        s.current, 2,
        "the phase moves on to seat 2 rather than re-selecting seat 0"
    );
    assert_eq!(s.phase, Phase::Discard);
    assert_eq!(s.discard_owed, 4);

    discard_n(&mut s, &b, 4);
    assert_eq!(s.players[2].hand_size(), 5);
    assert_eq!(
        s.phase,
        Phase::MoveRobber,
        "seat 0 is still over the limit, and that does not reopen the phase"
    );
    assert_eq!(s.current, 0);
    assert!(catan_core::rules::robber::owes_discard(&s, 0));

    for r in 0..N_RESOURCES {
        let held: u32 = s.players.iter().map(|p| p.hand[r] as u32).sum();
        assert_eq!(held + s.bank[r] as u32, 19, "resource {r}");
    }
}

#[test]
fn the_robber_must_move_and_a_cardless_victim_is_never_offered() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::MoveRobber;
    s.turn_flags = flags::ROLLED;

    let la = legal(&s);
    assert_eq!(la.robber_hex.count_ones(), N_HEXES as u32 - 1);
    assert_eq!(la.robber_hex & (1 << s.robber), 0, "it must actually move");

    // Put a cardless opponent on the target hex: no steal is offered, so the
    // Steal phase is skipped entirely rather than offering a no-op.
    let target = (0..N_HEXES as u8).find(|&h| h != s.robber).unwrap();
    let v = HEX_INTERSECTIONS[target as usize].trailing_zeros() as u8;
    s.players[1].settlements = 1u64 << v;
    rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, target));
    assert_eq!(s.robber, target);
    assert_eq!(s.phase, Phase::Main, "no victim, so no steal step");

    // Now give them a card and try again.
    let mut s2 = s;
    s2.phase = Phase::MoveRobber;
    s2.players[1].hand = [1, 0, 0, 0, 0];
    let next = (0..N_HEXES as u8).find(|&h| h != s2.robber).unwrap();
    let v2 = HEX_INTERSECTIONS[next as usize].trailing_zeros() as u8;
    s2.players[1].settlements = 1u64 << v2;
    rules::apply(&mut s2, &b, Action::new(K_MOVE_ROBBER, next));
    assert_eq!(s2.phase, Phase::Steal);
    let la = legal(&s2);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_STEAL_FROM, 1));
}

#[test]
fn a_knight_before_the_roll_returns_to_the_roll_phase() {
    // The robber is reached two ways, and `ROLLED` is what tells them apart.
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::Roll;
    s.players[0].devs[KNIGHT as usize] = 1;

    let la = legal(&s);
    assert!(la.contains(Action::new(K_PLAY_KNIGHT, 0)));
    assert!(la.contains(Action::new(K_ROLL, 0)));
    assert_eq!(la.count(), 2);

    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.phase, Phase::MoveRobber);
    assert_eq!(s.players[0].knights, 1);

    let target = (0..N_HEXES as u8).find(|&h| h != s.robber).unwrap();
    rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, target));
    assert_eq!(s.phase, Phase::Roll, "the dice still have to be rolled");

    // And only one dev card per turn.
    let la = legal(&s);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_ROLL, 0));
}

// ---------------------------------------------------------------------------
// G9, G10: the awkward development cards
// ---------------------------------------------------------------------------

#[test]
fn g9_road_building_offers_skip_when_nothing_can_be_placed() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::RoadBuilding1;
    // Played after the roll, which is what sends the card back to `Main`.
    s.turn_flags = flags::ROLLED;
    // No roads, no buildings: nowhere to build.
    let la = legal(&s);
    assert_eq!(la.roads, 0);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_SKIP, 0));

    rules::apply(&mut s, &b, Action::new(K_SKIP, 0));
    assert_eq!(s.phase, Phase::Main);
}

#[test]
fn road_building_places_two_free_roads() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    settle(&mut s, &b, 0, 20);
    s.current = 0;
    s.phase = Phase::RoadBuilding1;
    s.turn_flags = flags::ROLLED;
    s.players[0].hand = [0; N_RESOURCES];

    let la = legal(&s);
    assert_eq!(la.roads, INTERSECTION_EDGE_MASK[20]);
    let e1 = la.select(0).arg();
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e1));
    assert_eq!(s.phase, Phase::RoadBuilding2);
    assert_eq!(
        s.players[0].hand, [0; N_RESOURCES],
        "free roads cost nothing"
    );

    let la = legal(&s);
    assert!(la.roads.count_ones() > 0);
    let e2 = la.select(0).arg();
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e2));
    assert_eq!(s.phase, Phase::Main);
    assert_eq!(s.players[0].roads.count_ones(), 2);
}

#[test]
fn road_building_with_one_road_piece_left_skips_the_second() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    settle(&mut s, &b, 0, 20);
    s.current = 0;

    // Fill the supply to 14 roads with edges far from the settlement, so the
    // frontier is nonempty but only one piece remains.
    let near = INTERSECTION_EDGE_MASK[20];
    let mut placed = 0;
    for e in 0..N_EDGES as u8 {
        if placed == MAX_ROADS - 1 {
            break;
        }
        if near & (1u128 << e) == 0 {
            s.players[0].roads |= 1u128 << e;
            placed += 1;
        }
    }
    assert_eq!(s.players[0].roads_left(), 1);

    s.phase = Phase::RoadBuilding1;
    let la = legal(&s);
    assert!(la.roads.count_ones() > 0);
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, la.select(0).arg()));
    assert_eq!(s.phase, Phase::RoadBuilding2);
    assert_eq!(s.players[0].roads_left(), 0);

    let la = legal(&s);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_SKIP, 0), "no pieces, so skip");
}

#[test]
fn g10_year_of_plenty_respects_an_empty_bank() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::YearOfPlenty1;
    s.turn_flags = flags::ROLLED;
    s.bank = [0, 0, 0, 0, 1];

    let la = legal(&s);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_CHOOSE_RESOURCE, ORE));

    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, ORE));
    assert_eq!(s.players[0].hand[ORE as usize], 1);
    assert_eq!(s.phase, Phase::YearOfPlenty2);

    // Bank is now completely empty: the second pick has to be skippable.
    let la = legal(&s);
    assert_eq!(la.count(), 1);
    assert_eq!(la.select(0), Action::new(K_SKIP, 0));
    rules::apply(&mut s, &b, Action::new(K_SKIP, 0));
    assert_eq!(s.phase, Phase::Main);
}

#[test]
fn g10_monopoly_is_legal_even_when_it_steals_nothing() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::Monopoly;
    s.turn_flags = flags::ROLLED;

    let la = legal(&s);
    assert_eq!(la.count(), N_RESOURCES as u32, "all five picks, always");

    s.players[1].hand[SHEEP as usize] = 3;
    s.players[2].hand[SHEEP as usize] = 2;
    s.players[3].hand[WOOD as usize] = 4;
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, SHEEP));
    assert_eq!(s.players[0].hand[SHEEP as usize], 5);
    assert_eq!(s.players[1].hand[SHEEP as usize], 0);
    assert_eq!(s.players[2].hand[SHEEP as usize], 0);
    assert_eq!(
        s.players[3].hand[WOOD as usize], 4,
        "only the named resource"
    );
    assert_eq!(s.phase, Phase::Main);

    // And stealing nothing is fine.
    let mut s2 = s;
    s2.phase = Phase::Monopoly;
    rules::apply(&mut s2, &b, Action::new(K_CHOOSE_RESOURCE, ORE));
    assert_eq!(s2.players[0].hand[ORE as usize], 0);
    assert_eq!(s2.phase, Phase::Main);
}

#[test]
fn a_development_card_cannot_be_played_the_turn_it_is_bought() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;
    // One playable knight already in hand.
    s.players[0].devs[KNIGHT as usize] = 1;
    s.players[0].hand = COST_DEV;

    let la = legal(&s);
    assert!(la.contains(Action::new(K_PLAY_KNIGHT, 0)));
    assert!(la.contains(Action::new(K_BUY_DEV, 0)));

    // Force the purchase to be a knight by emptying the rest of the deck.
    s.dev_deck = [1, 0, 0, 0, 0];
    rules::apply(&mut s, &b, Action::new(K_BUY_DEV, 0));
    assert_eq!(s.players[0].devs[KNIGHT as usize], 2);
    assert_eq!(s.bought_this_turn[KNIGHT as usize], 1);

    // The old knight is still playable; the new one is not, and this is exactly
    // the case a simple "bought something this turn" flag would get wrong.
    let la = legal(&s);
    assert!(la.contains(Action::new(K_PLAY_KNIGHT, 0)));
    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.players[0].knights, 1);

    // End the turn and come back round: now it is playable.
    let mut s2 = s;
    s2.phase = Phase::Main;
    s2.turn_flags |= flags::DEV_PLAYED;
    rules::apply(&mut s2, &b, Action::new(K_END_TURN, 0));
    assert_eq!(s2.bought_this_turn, [0; N_DEV_KINDS]);
    assert_eq!(s2.turn_flags, 0);
    assert_eq!(s2.turn, 9);
    assert_eq!(s2.phase, Phase::Roll);
}

// ---------------------------------------------------------------------------
// G3, G7, G12: the award cards and winning
// ---------------------------------------------------------------------------

/// Walk `n` edges outward from vertex `start`, never revisiting a vertex.
fn straight_path(start: u8, n: usize) -> Vec<u8> {
    let mut used = 1u64 << start;
    let mut out = Vec::new();
    let mut v = start;
    'outer: for _ in 0..n {
        let mut incident = INTERSECTION_EDGE_MASK[v as usize];
        while incident != 0 {
            let e = incident.trailing_zeros() as u8;
            incident &= incident - 1;
            let (a, c) = EDGE_ENDS[e as usize];
            let w = if a == v { c } else { a };
            if used & (1u64 << w) == 0 {
                out.push(e);
                used |= 1u64 << w;
                v = w;
                continue 'outer;
            }
        }
        break;
    }
    out
}

#[test]
fn g3_an_enemy_settlement_takes_the_longest_road_card_away() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);

    // Seat 0 lays a six-road chain and takes the card.
    let path = straight_path(0, 6);
    assert_eq!(path.len(), 6);
    for &e in &path {
        road(&mut s, 0, e);
    }
    catan_core::rules::longest_road::on_road_built(&mut s, 0);
    assert_eq!(s.players[0].longest_road, 6);
    assert_eq!(s.longest_road_holder, 0);
    catan_core::rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 2, "longest road is worth two points");

    // A rival settles halfway along it, splitting six into three and three.
    let mut v = 0u8;
    for &e in path.iter().take(3) {
        let (a, c) = EDGE_ENDS[e as usize];
        v = if a == v { c } else { a };
    }
    settle(&mut s, &b, 1, v);
    assert_eq!(
        s.players[0].longest_road, 3,
        "the chain must be cut in half"
    );
    assert_eq!(
        s.longest_road_holder, NO_HOLDER,
        "below five, so nobody holds it"
    );
    catan_core::rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 0, "and the two points go with it");
}

#[test]
fn a_settlement_on_a_closed_loop_does_not_shorten_it() {
    // A route may end on a blocked vertex; it may only not pass through one.
    // On a closed loop that means the whole loop is still traversable, starting
    // and finishing at the settlement. VERIFY AT M3 against Catanatron: this is
    // the one longest-road case where implementations plausibly differ.
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    for &e in HEX_EDGES[9].iter() {
        road(&mut s, 0, e);
    }
    catan_core::rules::longest_road::on_road_built(&mut s, 0);
    assert_eq!(s.players[0].longest_road, 6);

    let v = (HEX_INTERSECTIONS[9]).trailing_zeros() as u8;
    settle(&mut s, &b, 1, v);
    assert_eq!(s.players[0].longest_road, 6);
    assert_eq!(s.longest_road_holder, 0);
}

#[test]
fn g12_reaching_ten_points_ends_the_game_on_your_own_turn() {
    let (b, mut s) = fresh();
    s.turn = 8; // seat 0 to play
    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;
    s.players[0].settlements = 0b1_0101_0101; // 5 settlements
    s.players[0].cities = 0b11 << 30; // 4 points
    catan_core::rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 9);
    assert_ne!(s.phase, Phase::GameOver);

    // A victory-point card takes them to ten, immediately.
    s.dev_deck = [0, 1, 0, 0, 0];
    s.players[0].hand = COST_DEV;
    s.phase = Phase::Main;
    rules::apply(&mut s, &b, Action::new(K_BUY_DEV, 0));
    assert_eq!(s.players[0].vps, 10);
    assert_eq!(s.phase, Phase::GameOver);
    assert_eq!(catan_core::rules::victory::winner(&s), Some(0));
    assert_eq!(legal(&s).count(), 0, "a finished game offers nothing");
}

// ---------------------------------------------------------------------------
// Cost gates: the thing that makes generation cheap
// ---------------------------------------------------------------------------

#[test]
fn an_unaffordable_category_is_never_generated() {
    let (b, mut s) = fresh();
    s.turn = 8;
    s.current = 0;
    settle(&mut s, &b, 0, 20);
    s.current = 0;
    road(&mut s, 0, INTERSECTION_EDGES[20][0]);
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;

    // Broke: only ending the turn is possible.
    s.players[0].hand = [0; N_RESOURCES];
    let la = legal(&s);
    assert_eq!(la.roads, 0);
    assert_eq!(la.settlements, 0);
    assert_eq!(la.cities, 0);
    assert_eq!(la.bank_trades, 0);
    assert_eq!(la.flags, 1 << flag::END_TURN);
    assert_eq!(la.count(), 1);

    // One wood and one brick unlocks roads and nothing else.
    s.players[0].hand = COST_ROAD;
    let la = legal(&s);
    assert!(la.roads.count_ones() > 0);
    assert_eq!(la.settlements, 0, "a road's cost does not buy a settlement");
    assert_eq!(la.cities, 0);
}

#[test]
fn a_city_can_only_replace_your_own_settlement() {
    let (b, mut s) = fresh();
    s.turn = 8;
    settle(&mut s, &b, 0, 20);
    settle(&mut s, &b, 1, 0);
    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;
    s.players[0].hand = COST_CITY;

    let la = legal(&s);
    assert_eq!(la.cities, 1u64 << 20);
    assert_eq!(la.cities & s.players[1].settlements, 0);

    rules::apply(&mut s, &b, Action::new(K_BUILD_CITY, 20));
    assert_eq!(
        s.players[0].settlements, 0,
        "the piece returns to the supply"
    );
    assert_eq!(s.players[0].cities, 1u64 << 20);
    assert_eq!(s.players[0].settlements_left(), MAX_SETTLEMENTS);
    assert_eq!(s.players[0].vps, 2);
    // Occupancy is unchanged: it was already occupied.
    let (occ, blk) = s.recompute_occupancy();
    assert_eq!(s.occupied, occ);
    assert_eq!(s.blocked, blk);
}

#[test]
fn a_road_may_not_be_built_through_an_enemy_settlement() {
    let (b, mut s) = fresh();
    s.turn = 8;
    settle(&mut s, &b, 0, 20);
    s.current = 0;

    // Two roads out from 20. The rival cannot settle on the first vertex --
    // the distance rule blocks it -- so the block has to happen two steps out.
    let path = straight_path(20, 2);
    assert_eq!(path.len(), 2);
    for &e in &path {
        road(&mut s, 0, e);
    }
    let mut far = 20u8;
    for &e in &path {
        let (a, c) = EDGE_ENDS[e as usize];
        far = if a == far { c } else { a };
    }
    assert_eq!(s.blocked & (1u64 << far), 0, "two steps out is settleable");
    settle(&mut s, &b, 1, far);

    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;
    s.players[0].hand = COST_ROAD;

    let la = legal(&s);
    let beyond = INTERSECTION_EDGE_MASK[far as usize] & !(1u128 << path[1]);
    assert_ne!(beyond, 0, "the blocked vertex must have somewhere to lead");
    assert_eq!(
        la.roads & beyond,
        0,
        "a rival settlement blocks every road beyond it"
    );
    // Our own side of the block is still open.
    assert!(la.roads.count_ones() > 0);
    assert_eq!(la.roads & s.all_roads(), 0, "never on an existing road");
}

// ---------------------------------------------------------------------------
// G26: development cards before the dice
// ---------------------------------------------------------------------------

/// A player holding one playable card of `kind`, on their own turn, yet to roll.
fn about_to_roll_holding(kind: u8) -> (Board, GameState) {
    let (b, mut s) = fresh();
    s.turn = 8; // seat 0, first real turn
    s.current = 0;
    s.phase = Phase::Roll;
    s.players[0].devs[kind as usize] = 1;
    // Bought on an earlier turn, so it is playable now.
    s.bought_this_turn = [0; N_DEV_KINDS];
    (b, s)
}

#[test]
fn g26_every_development_card_can_be_played_before_the_dice() {
    // The rules let you play a card at any point in your own turn. Only the
    // knight used to be generated here, so the other three were unreachable
    // before the roll.
    for (kind, action) in [
        (KNIGHT, flag::PLAY_KNIGHT),
        (ROAD_BUILDING, flag::PLAY_ROAD_BUILDING),
        (YEAR_OF_PLENTY, flag::PLAY_YEAR_OF_PLENTY),
        (MONOPOLY, flag::PLAY_MONOPOLY),
    ] {
        let (_b, s) = about_to_roll_holding(kind);
        let la = legal(&s);
        assert_eq!(la.count(), 2, "roll plus the card, for kind {kind}");
        assert!(
            la.flags & (1 << action) != 0,
            "dev kind {kind} is not offered before the roll"
        );
    }
}

#[test]
fn g26_a_card_played_before_the_dice_returns_to_roll_not_main() {
    // The trap: Road Building, Year of Plenty and Monopoly all used to end with
    // `Phase::Main` hardcoded. Played before the dice that would skip the roll
    // outright and cost the owner a whole turn of production.

    // Road Building: two free roads, then back to Roll.
    let (b, mut s) = about_to_roll_holding(ROAD_BUILDING);
    settle(&mut s, &b, 0, 20);
    s.current = 0;
    s.phase = Phase::Roll;
    rules::apply(&mut s, &b, Action::new(K_PLAY_ROAD_BUILDING, 0));
    assert_eq!(s.phase, Phase::RoadBuilding1);
    let e1 = legal(&s).select(0).arg();
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e1));
    assert_eq!(s.phase, Phase::RoadBuilding2);
    let e2 = legal(&s).select(0).arg();
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e2));
    assert_eq!(s.phase, Phase::Roll, "the owner still has a roll coming");
    assert!(legal(&s).flags & (1 << flag::ROLL) != 0);

    // Year of Plenty: two picks, then back to Roll.
    let (b, mut s) = about_to_roll_holding(YEAR_OF_PLENTY);
    rules::apply(&mut s, &b, Action::new(K_PLAY_YEAR_OF_PLENTY, 0));
    assert_eq!(s.phase, Phase::YearOfPlenty1);
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, ORE));
    assert_eq!(s.phase, Phase::YearOfPlenty2);
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, WHEAT));
    assert_eq!(s.phase, Phase::Roll);

    // Monopoly: one pick, then back to Roll.
    let (b, mut s) = about_to_roll_holding(MONOPOLY);
    rules::apply(&mut s, &b, Action::new(K_PLAY_MONOPOLY, 0));
    assert_eq!(s.phase, Phase::Monopoly);
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, SHEEP));
    assert_eq!(s.phase, Phase::Roll);

    // And a knight, which already worked, through the robber phases.
    let (b, mut s) = about_to_roll_holding(KNIGHT);
    rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
    assert_eq!(s.phase, Phase::MoveRobber);
    let elsewhere = (s.robber + 1) % 19;
    rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, elsewhere));
    assert_eq!(s.phase, Phase::Roll);
}

#[test]
fn g26_only_one_card_per_turn_still_holds_across_the_roll() {
    // Playing before the dice must still consume the one-card-per-turn budget,
    // or the pre-roll window would double it.
    let (b, mut s) = about_to_roll_holding(MONOPOLY);
    s.players[0].devs[KNIGHT as usize] = 1;
    rules::apply(&mut s, &b, Action::new(K_PLAY_MONOPOLY, 0));
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, SHEEP));
    assert_eq!(s.phase, Phase::Roll);

    let la = legal(&s);
    assert_eq!(la.count(), 1, "the knight must not be playable as well");
    assert_eq!(la.select(0), Action::new(K_ROLL, 0));

    // And still not after the roll, once the dice have been thrown.
    rules::apply(&mut s, &b, Action::new(K_ROLL, 0));
    if s.phase == Phase::Main {
        assert!(legal(&s).flags & (1 << flag::PLAY_KNIGHT) == 0);
    }
}
