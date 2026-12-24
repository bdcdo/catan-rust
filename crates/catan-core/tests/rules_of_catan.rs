//! The rules of Catan, as an audited checklist.
//!
//! 100% code coverage says every line ran. It says nothing about whether the lines
//! are *right*: an engine that paid two cards for a settlement instead of one would
//! be fully covered and completely wrong. This file is the other axis — one named
//! test per rule, so that "which rules are tested" is something you can read rather
//! than infer from a percentage.
//!
//! The table below is the whole rule set this engine models. Player-to-player
//! trading is an explicit non-goal (the offer space cannot fit a fixed-width
//! `LegalActions`), so it is absent by design rather than by omission.
//!
//! | # | Rule | Tested in |
//! |---|---|---|
//! | 1 | Two settlements and two roads each, in snake order | `golden_positions::setup_runs_a_snake_and_ends_in_the_roll_phase` |
//! | 2 | No two settlements adjacent (the distance rule) | `golden_positions::g2_a_settlement_blocks_itself_and_its_neighbours` |
//! | 3 | A setup road must touch the settlement just placed | `golden_positions::the_setup_road_must_touch_the_settlement_just_placed` |
//! | 4 | The second settlement pays one card per adjacent producing hex | `rules_gaps::the_setup_payout_pays_one_per_producing_hex` |
//! | 5 | The dice are thrown before anything else in a turn | `rules_gaps::rolling_anything_else_pays_out_and_opens_the_main_phase` |
//! | 6 | One development card per turn, at any point in your own turn | `golden_positions::g26_only_one_card_per_turn_still_holds_across_the_roll` |
//! | 7 | A card bought this turn cannot be played this turn | `golden_positions::a_development_card_cannot_be_played_the_turn_it_is_bought` |
//! | 8 | A settlement on a rolled hex pays 1, a city pays 2 | `production::cities_pay_double_and_the_robber_blocks` |
//! | 9 | The robber's hex produces nothing | `production::cities_pay_double_and_the_robber_blocks` |
//! | 10 | The desert produces nothing | `the_desert_never_pays` (here) |
//! | 11 | A short bank pays a sole claimant and nobody else | `rules_gaps::a_payout_that_exactly_empties_the_bank_is_paid` and neighbours |
//! | 12 | A seven produces nothing | `a_seven_produces_nothing` (here) |
//! | 13 | Over seven cards on a seven: discard half, rounded down | `robber::discard_takes_half_rounded_down` |
//! | 14 | Each over-full hand is asked exactly once | `rules_gaps::every_over_full_hand_discards_once_from_the_lowest_seat` |
//! | 15 | The robber must move to a different hex | `golden_positions::the_robber_must_move_and_a_cardless_victim_is_never_offered` |
//! | 16 | Steal one random card from a player built on that hex | `robber::stealing_moves_exactly_one_card` |
//! | 17 | A city counts as a building for stealing | `a_city_on_the_robber_hex_can_be_robbed` (here) |
//! | 18 | No carded victim means no steal | `golden_positions::the_robber_must_move_and_a_cardless_victim_is_never_offered` |
//! | 19 | Exact build costs, debited to the bank | `every_build_costs_exactly_what_the_rules_say` (here) |
//! | 20 | A road must join your own network | `a_road_must_join_your_own_network` (here) |
//! | 21 | A road may not pass through an enemy building | `golden_positions::a_road_may_not_be_built_through_an_enemy_settlement` |
//! | 22 | A settlement must touch your own road | `a_settlement_must_touch_your_own_road` (here) |
//! | 23 | A city may only replace your own settlement | `golden_positions::a_city_can_only_replace_your_own_settlement` |
//! | 24 | Piece limits: 15 roads, 5 settlements, 4 cities | `generation_stops_when_a_piece_supply_runs_out` (here) |
//! | 25 | The development deck is 14/5/2/2/2 | `the_development_deck_is_the_standard_twenty_five` (here) |
//! | 26 | An empty deck cannot be bought from | `no_card_is_offered_once_the_deck_is_empty` (here) |
//! | 27 | Knight: move the robber, army grows by one, never shrinks | `an_army_only_ever_grows` (here) |
//! | 28 | Largest army: three or more, strict majority, ties to the incumbent | `rules_gaps::playing_knights_takes_the_largest_army_from_its_holder` |
//! | 29 | Road building: two free roads, the rest forfeited | `golden_positions::road_building_places_two_free_roads` |
//! | 30 | Year of plenty: two cards from the bank, the same one twice if you like | `year_of_plenty_may_take_the_same_resource_twice` (here) |
//! | 31 | Monopoly: every opponent's cards of one kind | `monopoly_takes_from_every_opponent_and_never_from_yourself` (here) |
//! | 32 | Victory-point cards score at once and are never played | `victory::a_victory_point_card_can_win_on_the_turn_it_is_bought` |
//! | 33 | Maritime rates: 4:1, 3:1 with a generic port, 2:1 with a matching one | `golden_positions::g6_settling_on_a_port_sets_the_bit_and_changes_the_rate` |
//! | 34 | A trade needs the bank to hold what you are asking for | `golden_positions::a_trade_needs_the_bank_to_hold_the_resource` |
//! | 35 | A resource may not be traded for itself | `a_resource_may_not_be_traded_for_itself` (here) |
//! | 36 | Longest road: five or more, strict majority, ties to the incumbent | `longest_road::the_holder_keeps_the_card_on_a_tie` |
//! | 37 | An enemy building breaks a road; a path may end on one | `longest_road::the_dfs_agrees_with_brute_force_under_every_cut` |
//! | 38 | Ten points wins, and only on your own turn | `victory::nobody_wins_on_someone_elses_turn` |
//! | 39 | Scores: settlement 1, city 2, each award 2, each card 1 | `the_score_is_the_sum_of_its_parts` (here) |
//! | 40 | Every resource and every card is conserved | `common::check_invariants` P2, at every action of every game |

mod common;

use catan_core::action::*;
use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::legal::flag;
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, Phase, SETUP_TURNS, flags};
use catan_core::topology::*;
use common::*;

/// A seat in `Main` with the dice thrown, ready to build.
fn ready_to_build() -> (Board, GameState) {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    s.turn = SETUP_TURNS;
    s.current = 0;
    s.phase = Phase::Main;
    s.turn_flags = flags::ROLLED;
    (b, s)
}

// --- 10, 12: what does not produce ----------------------------------------

/// The desert pays nobody, on any roll.
#[test]
fn the_desert_never_pays() {
    let b = Board::standard();
    let desert = b.desert;
    assert_eq!(b.hex_number[desert as usize], 0, "the desert has no token");

    // Settle every corner of the desert that the distance rule allows, move the
    // robber elsewhere, and roll every number.
    let mut s = GameState::new(1, &b);
    let mut settled = 0;
    for v in 0..N_INTERSECTIONS as u8 {
        if HEX_INTERSECTIONS[desert as usize] & (1u64 << v) != 0 && s.blocked & (1u64 << v) == 0 {
            settle(&mut s, &b, 0, v);
            settled += 1;
        }
    }
    assert!(
        settled >= 2,
        "only {settled} desert corners were settleable"
    );
    s.robber = (0..N_HEXES as u8).find(|&h| h != desert).unwrap();

    // Any resource these corners receive must come from a *neighbouring* hex, so
    // count only what the desert could have paid: nothing.
    let desert_only: Vec<u8> = (0..N_INTERSECTIONS as u8)
        .filter(|&v| {
            s.players[0].buildings() & (1u64 << v) != 0
                && INTERSECTION_HEXES[v as usize]
                    .iter()
                    .all(|&h| h == NONE || h == desert)
        })
        .collect();
    let before = s.players[0].hand_size();
    for roll in [2u8, 3, 4, 5, 6, 8, 9, 10, 11, 12] {
        rules::production::distribute(&mut s, &b, roll);
    }
    if !desert_only.is_empty() {
        // A corner touching nothing but the desert must never be paid.
        assert_eq!(
            s.players[0].hand_size(),
            before,
            "a building whose only hex is the desert was paid"
        );
    }
    check_invariants(&s, &b);
}

/// A seven pays nobody, however much is on the board.
#[test]
fn a_seven_produces_nothing() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    for v in 0..N_INTERSECTIONS as u8 {
        if s.blocked & (1u64 << v) == 0 {
            settle(&mut s, &b, 0, v);
        }
    }
    assert!(s.players[0].settlements.count_ones() >= 5);
    let bank = s.bank;
    let hands: Vec<u32> = (0..N_PLAYERS).map(|p| s.players[p].hand_size()).collect();

    // `distribute` rejects seven outright — it is the robber, not a number token —
    // so the rule is enforced one level up, in `apply`'s roll dispatch.
    let seed = (0..10_000u64)
        .find(|&seed| {
            let mut st = catan_core::rng::seed_state(seed);
            catan_core::rng::roll_2d6(&mut st) == 7
        })
        .unwrap();
    let mut rolled = GameState::new(seed, &b);
    rolled.players = s.players;
    rolled.occupied = s.occupied;
    rolled.blocked = s.blocked;
    rolled.bank = s.bank;
    rolled.turn = SETUP_TURNS;
    rolled.current = 0;
    rolled.phase = Phase::Roll;
    rules::apply(&mut rolled, &b, Action::new(K_ROLL, 0));

    assert_eq!(rolled.bank, bank, "a seven moved cards out of the bank");
    for (p, &was) in hands.iter().enumerate() {
        assert_eq!(
            rolled.players[p].hand_size(),
            was,
            "a seven paid player {p}"
        );
    }
}

// --- 17: a city is a building --------------------------------------------

/// A player whose only building on the robber's hex is a city can still be robbed.
///
/// `steal_targets` gates on buildings, not on settlements, and the existing tests
/// all use settlements — so an engine that checked `settlements` alone would have
/// passed the whole suite.
#[test]
fn a_city_on_the_robber_hex_can_be_robbed() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);
    let hex = 9u8;
    let corner = HEX_INTERSECTIONS[hex as usize].trailing_zeros() as u8;

    settle(&mut s, &b, 1, corner);
    // Upgrade it: the settlement piece goes back to the supply.
    s.players[1].settlements &= !(1u64 << corner);
    s.players[1].cities |= 1u64 << corner;
    assert_eq!(s.players[1].settlements, 0);
    give(&mut s, 1, [1, 0, 0, 0, 0]);

    s.robber = hex;
    s.current = 0;
    assert_eq!(
        rules::robber::steal_targets(&s),
        1 << 1,
        "a city must count as a building for the robber"
    );

    s.phase = Phase::Steal;
    rules::apply(&mut s, &b, Action::new(K_STEAL_FROM, 1));
    assert_eq!(s.players[0].hand_size(), 1);
    assert_eq!(s.players[1].hand_size(), 0);
}

// --- 19: the costs --------------------------------------------------------

/// Every build debits exactly its cost, and the cards go back to the bank.
#[test]
fn every_build_costs_exactly_what_the_rules_say() {
    assert_eq!(COST_ROAD, [1, 1, 0, 0, 0], "a road is brick and wood");
    assert_eq!(
        COST_SETTLEMENT,
        [1, 1, 1, 1, 0],
        "a settlement is brick, wood, sheep and wheat"
    );
    assert_eq!(
        COST_CITY,
        [0, 0, 0, 2, 3],
        "a city is two wheat and three ore"
    );
    assert_eq!(COST_DEV, [0, 0, 1, 1, 1], "a card is sheep, wheat and ore");

    // And `apply` moves exactly that, in both directions.
    let (b, mut s) = ready_to_build();
    let v = 20u8;
    settle(&mut s, &b, 0, v);
    let e = INTERSECTION_EDGES[v as usize][0];

    for (kind, arg, cost) in [(K_BUILD_ROAD, e, COST_ROAD), (K_BUILD_CITY, v, COST_CITY)] {
        let mut t = s;
        give(&mut t, 0, cost);
        let bank_before = t.bank;
        let hand_before = t.players[0].hand;
        rules::apply(&mut t, &b, Action::new(kind, arg));
        for r in 0..N_RESOURCES {
            assert_eq!(
                t.players[0].hand[r],
                hand_before[r] - cost[r],
                "kind {kind} took the wrong amount of resource {r}"
            );
            assert_eq!(
                t.bank[r],
                bank_before[r] + cost[r],
                "kind {kind} did not return resource {r} to the bank"
            );
        }
        check_invariants(&t, &b);
    }
}

// --- 20, 22: what a build must touch --------------------------------------

/// A road must join something of yours.
///
/// The reference filter checks this at every action of every game, but only as an
/// aggregate: this names the rule, so a failure points at it directly.
#[test]
fn a_road_must_join_your_own_network() {
    let (b, mut s) = ready_to_build();
    let v = 20u8;
    settle(&mut s, &b, 0, v);
    give(&mut s, 0, COST_ROAD);

    let offered = legal(&s).roads;
    assert_eq!(
        offered, INTERSECTION_EDGE_MASK[v as usize],
        "only the edges at your own settlement are offered"
    );

    // Build one, and the frontier grows by exactly the edges at its far end.
    let e = INTERSECTION_EDGES[v as usize][0];
    rules::apply(&mut s, &b, Action::new(K_BUILD_ROAD, e));
    give(&mut s, 0, COST_ROAD);
    let far = other_end(e, v);
    let expect =
        (INTERSECTION_EDGE_MASK[v as usize] | INTERSECTION_EDGE_MASK[far as usize]) & !(1u128 << e);
    assert_eq!(
        legal(&s).roads,
        expect,
        "the frontier is the network's edges"
    );

    // Nothing anywhere else is ever offered.
    let unreachable = MASK_72 & !expect & !(1u128 << e);
    assert_eq!(legal(&s).roads & unreachable, 0);
}

/// A settlement must touch one of your own roads.
#[test]
fn a_settlement_must_touch_your_own_road() {
    let (_b, mut s) = ready_to_build();
    give(&mut s, 0, COST_SETTLEMENT);
    assert_eq!(
        legal(&s).settlements,
        0,
        "with no roads, nowhere is legal to settle"
    );

    // One road, and exactly its two ends become legal.
    let e = 0u8;
    road(&mut s, 0, e);
    let (a, c) = EDGE_ENDS[e as usize];
    assert_eq!(
        legal(&s).settlements,
        (1u64 << a) | (1u64 << c),
        "only the ends of your own roads"
    );

    // A rival's road grants nothing.
    let mut t = s;
    let other = (0..N_EDGES as u8)
        .find(|&x| {
            EDGE_END_MASK[x as usize] & !((1u64 << a) | (1u64 << c)) == EDGE_END_MASK[x as usize]
        })
        .unwrap();
    road(&mut t, 1, other);
    assert_eq!(
        legal(&t).settlements,
        (1u64 << a) | (1u64 << c),
        "a rival's road does not extend your reach"
    );
}

// --- 24: the piece supplies ----------------------------------------------

/// Generation stops offering a category once its supply is gone.
///
/// Every state here is built by placing real pieces, not by writing a bitboard:
/// a hand-written `settlements = 0b11111` puts five buildings on five adjacent
/// vertices, which the distance rule forbids and `blocked` would contradict — so
/// the test would be asserting something about a position no game can reach.
#[test]
fn generation_stops_when_a_piece_supply_runs_out() {
    assert_eq!((MAX_ROADS, MAX_SETTLEMENTS, MAX_CITIES), (15, 5, 4));

    // --- settlements: five is the supply ---
    let (b, mut s) = ready_to_build();
    // A long road first, so reach is never what limits the offer.
    let path = straight_path(0, MAX_ROADS as usize);
    assert_eq!(path.len(), MAX_ROADS as usize);
    for &e in &path {
        road(&mut s, 0, e);
    }
    let with_roads = s;

    let mut t = with_roads;
    let mut placed = 0u32;
    for v in 0..N_INTERSECTIONS as u8 {
        if placed == MAX_SETTLEMENTS {
            break;
        }
        if t.blocked & (1u64 << v) == 0 && t.players[0].road_ends & (1u64 << v) != 0 {
            settle(&mut t, &b, 0, v);
            placed += 1;
        }
    }
    assert_eq!(
        placed, MAX_SETTLEMENTS,
        "only {placed} settlements were placeable"
    );
    assert_eq!(t.players[0].settlements_left(), 0);
    give(&mut t, 0, COST_SETTLEMENT);
    assert_eq!(
        legal(&t).settlements,
        0,
        "with no settlement piece left, none is offered however affordable"
    );
    check_invariants(&t, &b);

    // --- cities: the supply is four, and the game ends before it runs out ---
    //
    // Worth stating, because it was not obvious until this test was written: a
    // player cannot legally hold five settlements and four cities. Five
    // settlements need eight roads' worth of reach, which is the longest-road
    // card, so the score passes ten part-way through the upgrades and the game is
    // over. `has_piece(me.cities_left())` in `generate` is therefore defensive
    // rather than load-bearing — and the rule it defends is checked here by
    // watching the win arrive instead of by fabricating a position no game can
    // hold.
    let mut c = t;
    c.phase = Phase::Main;
    assert_eq!(
        c.longest_road_holder, 0,
        "five settlements imply the road card"
    );
    let mut upgrades = 0u32;
    while c.phase != Phase::GameOver && c.players[0].cities_left() > 0 {
        give(&mut c, 0, COST_CITY);
        let v = c.players[0].settlements.trailing_zeros() as u8;
        rules::apply(&mut c, &b, Action::new(K_BUILD_CITY, v));
        upgrades += 1;
        // Each upgrade returns a settlement piece and takes a city piece.
        assert_eq!(
            c.players[0].settlements.count_ones(),
            MAX_SETTLEMENTS - upgrades,
            "upgrading must return the settlement piece to the supply"
        );
        assert_eq!(c.players[0].cities.count_ones(), upgrades);
    }
    assert_eq!(
        c.phase,
        Phase::GameOver,
        "the game must have ended before the city supply ran out"
    );
    assert!(
        c.players[0].cities_left() > 0,
        "the fourth city was never needed: {upgrades} upgrades won it"
    );
    assert_eq!(
        upgrades, 3,
        "two settlements plus three cities plus the road card is ten"
    );
    assert_eq!(c.players[0].vps, WINNING_VPS);
    check_invariants(&c, &b);

    // --- roads: fifteen ---
    let mut r = with_roads;
    assert_eq!(
        r.players[0].roads_left(),
        0,
        "the path used the whole supply"
    );
    give(&mut r, 0, COST_ROAD);
    assert_eq!(
        legal(&r).roads,
        0,
        "with no road piece left, none is offered"
    );
    // And one fewer road leaves the frontier non-empty, so the gate above is the
    // piece supply and not something else.
    let mut r = ready_to_build().1;
    for &e in path.iter().take(MAX_ROADS as usize - 1) {
        road(&mut r, 0, e);
    }
    assert_eq!(r.players[0].roads_left(), 1);
    give(&mut r, 0, COST_ROAD);
    assert_ne!(legal(&r).roads, 0, "one piece left still offers a road");
    check_invariants(&r, &b);
}

// --- 25, 26: the development deck ---------------------------------------

#[test]
fn the_development_deck_is_the_standard_twenty_five() {
    assert_eq!(DEV_DECK_START[KNIGHT as usize], 14, "fourteen knights");
    assert_eq!(
        DEV_DECK_START[VICTORY_POINT as usize], 5,
        "five victory points"
    );
    assert_eq!(DEV_DECK_START[ROAD_BUILDING as usize], 2);
    assert_eq!(DEV_DECK_START[YEAR_OF_PLENTY as usize], 2);
    assert_eq!(DEV_DECK_START[MONOPOLY as usize], 2);
    assert_eq!(
        DEV_DECK_START.iter().map(|&c| c as u32).sum::<u32>(),
        DEV_DECK_SIZE
    );
    assert_eq!(DEV_DECK_SIZE, 25);
}

#[test]
fn no_card_is_offered_once_the_deck_is_empty() {
    let (b, mut s) = ready_to_build();
    give(&mut s, 0, COST_DEV);
    assert!(
        legal(&s).flags & (1 << flag::BUY_DEV) != 0,
        "an affordable card from a full deck is offered"
    );

    // Empty the deck by moving every card into a hand, so conservation holds — and
    // refresh the scores, because five of those cards are victory points and a
    // fixture that leaves `vps` stale is a state the engine cannot produce.
    for k in 0..N_DEV_KINDS {
        s.players[1].devs[k] += s.dev_deck[k];
        s.dev_deck[k] = 0;
    }
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[1].vps, DEV_DECK_START[VICTORY_POINT as usize]);
    assert_eq!(
        legal(&s).flags & (1 << flag::BUY_DEV),
        0,
        "an empty deck must not be offered"
    );
    check_invariants(&s, &b);
}

// --- 27: the army --------------------------------------------------------

/// An army only ever grows, so the largest-army card never returns to nobody.
#[test]
fn an_army_only_ever_grows() {
    let (b, mut s) = ready_to_build();
    s.players[0].devs[KNIGHT as usize] = 5;
    s.dev_deck[KNIGHT as usize] -= 5;

    let mut army = 0u8;
    for _ in 0..5 {
        s.turn_flags = flags::ROLLED;
        s.phase = Phase::Main;
        s.current = 0;
        rules::apply(&mut s, &b, Action::new(K_PLAY_KNIGHT, 0));
        assert_eq!(s.players[0].knights, army + 1, "an army grows by one");
        army += 1;
        let target = (0..N_HEXES as u8).find(|&h| h != s.robber).unwrap();
        rules::apply(&mut s, &b, Action::new(K_MOVE_ROBBER, target));
        if army >= MIN_LARGEST_ARMY {
            assert_eq!(s.largest_army, 0, "once held with three, it is not lost");
        }
        check_invariants(&s, &b);
    }
    assert_eq!(s.players[0].devs_played[KNIGHT as usize], 5);
}

// --- 30: year of plenty --------------------------------------------------

/// Two cards, and nothing stops them being the same one.
#[test]
fn year_of_plenty_may_take_the_same_resource_twice() {
    let (b, mut s) = ready_to_build();
    s.phase = Phase::YearOfPlenty1;
    let before = s.bank[WOOD as usize];

    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, WOOD));
    assert_eq!(s.phase, Phase::YearOfPlenty2, "two picks, not one");
    // The same resource is still offered for the second pick.
    assert!(legal(&s).flags & (1 << (flag::CHOOSE_RESOURCE + WOOD as u32)) != 0);
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, WOOD));

    assert_eq!(s.players[0].hand[WOOD as usize], 2, "two of the same");
    assert_eq!(s.bank[WOOD as usize], before - 2);
    assert_eq!(s.phase, Phase::Main);
    check_invariants(&s, &b);
}

// --- 31: monopoly --------------------------------------------------------

/// Every opponent's cards of one kind, and only that kind.
///
/// The existing golden checks that a monopoly stealing nothing is still legal. This
/// checks the part that moves cards: all three opponents, not just the next one,
/// and the thief's own stack is not double-counted.
#[test]
fn monopoly_takes_from_every_opponent_and_never_from_yourself() {
    let (b, mut s) = ready_to_build();
    give(&mut s, 0, [2, 1, 0, 0, 0]);
    give(&mut s, 1, [3, 5, 0, 0, 0]);
    give(&mut s, 2, [4, 0, 0, 0, 0]);
    give(&mut s, 3, [1, 2, 0, 0, 0]);
    let mine_before = s.players[0].hand[WOOD as usize];
    let taken: u8 = (1..N_PLAYERS)
        .map(|p| s.players[p].hand[WOOD as usize])
        .sum();
    assert_eq!(taken, 8, "three opponents hold eight wood between them");
    let brick_before: Vec<u8> = (0..N_PLAYERS)
        .map(|p| s.players[p].hand[BRICK as usize])
        .collect();

    s.phase = Phase::Monopoly;
    rules::apply(&mut s, &b, Action::new(K_CHOOSE_RESOURCE, WOOD));

    assert_eq!(
        s.players[0].hand[WOOD as usize],
        mine_before + taken,
        "the thief keeps their own and gains everyone else's"
    );
    for p in 1..N_PLAYERS {
        assert_eq!(s.players[p].hand[WOOD as usize], 0, "player {p} kept wood");
    }
    for (p, &was) in brick_before.iter().enumerate() {
        assert_eq!(
            s.players[p].hand[BRICK as usize], was,
            "monopoly took brick from player {p}"
        );
    }
    assert_eq!(s.phase, Phase::Main);
    check_invariants(&s, &b);
}

// --- 35: trading a resource for itself -----------------------------------

#[test]
fn a_resource_may_not_be_traded_for_itself() {
    let (b, mut s) = ready_to_build();
    give(&mut s, 0, [4, 4, 4, 4, 4]);
    let trades = legal(&s).bank_trades;
    assert_ne!(trades, 0, "four of everything can trade at 4:1");
    for r in 0..N_RESOURCES {
        for &rate in TRADE_RATES.iter() {
            let self_trade = Action::trade(rate, r as u8, r as u8).arg();
            assert_eq!(
                trades & (1u128 << self_trade),
                0,
                "resource {r} was offered in exchange for itself at {rate}:1"
            );
        }
    }
    // And every other 4:1 pair is there, since the bank holds everything and
    // player 0 holds no ports.
    let mut expect = 0u128;
    for give_r in 0..N_RESOURCES {
        for get in 0..N_RESOURCES {
            if give_r != get {
                expect |= 1u128 << Action::trade(4, give_r as u8, get as u8).arg();
            }
        }
    }
    assert_eq!(trades, expect);
    check_invariants(&s, &b);
}

// --- 39: the scoring table ----------------------------------------------

/// Each component contributes exactly what the rules say, and they add up.
#[test]
fn the_score_is_the_sum_of_its_parts() {
    let b = Board::standard();
    let mut s = GameState::new(1, &b);

    // One settlement: one point.
    settle(&mut s, &b, 0, 20);
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 1, "a settlement is one point");

    // Upgrade it: two.
    s.players[0].settlements &= !(1u64 << 20);
    s.players[0].cities |= 1u64 << 20;
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 2, "a city is two points");

    // A victory-point card: three.
    s.players[0].devs[VICTORY_POINT as usize] = 1;
    s.dev_deck[VICTORY_POINT as usize] -= 1;
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 3, "a card is one point");

    // Longest road: five.
    for &e in straight_path(0, MIN_LONGEST_ROAD as usize).iter() {
        road(&mut s, 0, e);
    }
    assert_eq!(s.longest_road_holder, 0);
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 5, "longest road is two points");

    // Largest army: seven.
    s.players[0].knights = MIN_LARGEST_ARMY;
    s.players[0].devs_played[KNIGHT as usize] = MIN_LARGEST_ARMY;
    s.dev_deck[KNIGHT as usize] -= MIN_LARGEST_ARMY;
    rules::victory::reaward_largest_army(&mut s, 0);
    rules::victory::refresh(&mut s);
    assert_eq!(s.players[0].vps, 7, "largest army is two points");

    // And the total is what `recompute_vps` derives from the components.
    assert_eq!(s.players[0].vps, s.recompute_vps(0));
    assert_eq!(WINNING_VPS, 10, "ten points wins");
    check_invariants(&s, &b);
}
