//! The transition function and legal action generation.
//!
//! Generation follows one rule: **generate, never filter**. Cost gates run
//! before a category is produced at all, so an unaffordable road never
//! contributes a single wasted check. The bound is enforced, not merely
//! intended — see [`generate`].

pub mod frontier;
pub mod longest_road;
pub mod production;
pub mod robber;
pub mod victory;

use crate::action::*;
use crate::board::{Board, N_PORT_KINDS};
use crate::cards::*;
use crate::counters;
use crate::legal::{LegalActions, flag};
use crate::state::{GameState, N_PLAYERS, Phase, SETUP_TURNS, flags, turn_owner};
use crate::topology::*;

// ---------------------------------------------------------------------------
// Instrumented predicates. Every one of these is a "check" as the README
// defines the term, and each calls `counters::bump`.
// ---------------------------------------------------------------------------

#[inline]
fn bank_has(s: &GameState, r: usize) -> bool {
    counters::bump(1);
    s.bank[r] > 0
}

#[inline]
fn deck_has_cards(s: &GameState) -> bool {
    counters::bump(1);
    s.dev_deck.iter().any(|&c| c > 0)
}

/// A development card of kind `k` that was not bought this turn.
#[inline]
fn playable_dev(s: &GameState, k: u8) -> bool {
    counters::bump(1);
    s.players[s.current as usize].devs[k as usize] > s.bought_this_turn[k as usize]
}

#[inline]
fn has_piece(n: u32) -> bool {
    counters::bump(1);
    n > 0
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

/// Every legal action in the current position.
///
/// Called exactly once per *action*, forced positions included — there is no
/// way to discover a position is forced without generating it. If it were ever
/// called twice — once to count and once to select — then actions/s would
/// silently become a lie, which is why the debug build counts calls as well as
/// checks.
///
/// Note the absent `&Board`: generation never needs it. Every board-dependent
/// fact legality depends on is already cached in the state — port access as a
/// bitfield in `PlayerState::ports`, the robber as a hex index. Only `apply`
/// needs to know what the hexes actually produce.
pub fn generate(s: &GameState) -> LegalActions {
    #[cfg(debug_assertions)]
    let before = counters::checks();
    #[cfg(debug_assertions)]
    counters::bump_generate_calls();

    let la = generate_inner(s);

    #[cfg(debug_assertions)]
    {
        let used = counters::checks() - before;
        let n = la.count() as u64;
        debug_assert!(
            used <= 2 * n + counters::CHECK_SLACK,
            "check ratio: {used} checks for {n} actions in {:?}",
            s.phase
        );
    }
    la
}

fn generate_inner(s: &GameState) -> LegalActions {
    let mut la = LegalActions::EMPTY;
    let me = &s.players[s.current as usize];

    match s.phase {
        Phase::SetupSettlement => {
            la.settlements = !s.blocked & MASK_54;
        }

        Phase::SetupRoad => {
            la.roads = frontier::setup_road_spots(s, me);
        }

        Phase::Roll => {
            la.flags |= 1 << flag::ROLL;
            // A development card may be played at any point in your own turn,
            // including before the dice. The knight is the one that matters
            // tactically — moving the robber before production — but the rules
            // do not single it out, so neither does this.
            la.flags |= dev_card_flags(s);
        }

        Phase::Discard => {
            la.flags |= 1 << flag::DISCARD;
        }

        Phase::MoveRobber => {
            // The robber must move somewhere new.
            la.robber_hex = MASK_19 & !(1 << s.robber);
        }

        Phase::Steal => {
            la.flags |= robber::steal_targets(s) << flag::STEAL_FROM;
        }

        Phase::Main => {
            la.flags |= 1 << flag::END_TURN;

            // Cost gate first, every time: if the category is unaffordable it
            // is never generated, so it costs one check rather than 72.
            if me.can_afford(COST_ROAD) && has_piece(me.roads_left()) {
                la.roads = frontier::road_frontier(s, s.current as usize);
            }
            if me.can_afford(COST_SETTLEMENT) && has_piece(me.settlements_left()) {
                la.settlements = frontier::settlement_spots(s, me);
            }
            if me.can_afford(COST_CITY) && has_piece(me.cities_left()) {
                la.cities = me.settlements;
            }
            if me.can_afford(COST_DEV) && deck_has_cards(s) {
                la.flags |= 1 << flag::BUY_DEV;
            }

            la.bank_trades = maritime_trades(s, me);

            la.flags |= dev_card_flags(s);
        }

        Phase::RoadBuilding1 | Phase::RoadBuilding2 => {
            // Free roads, so no cost gate — but the piece supply still applies.
            if me.roads_left() > 0 {
                la.roads = frontier::road_frontier(s, s.current as usize);
            }
            if la.roads == 0 {
                // Without this the engine deadlocks with zero legal actions.
                la.flags |= 1 << flag::SKIP;
            }
        }

        Phase::YearOfPlenty1 | Phase::YearOfPlenty2 => {
            for r in 0..N_RESOURCES {
                if bank_has(s, r) {
                    la.flags |= 1 << (flag::CHOOSE_RESOURCE + r as u32);
                }
            }
            if la.flags == 0 {
                la.flags |= 1 << flag::SKIP;
            }
        }

        Phase::Monopoly => {
            // Always legal, even if it steals nothing.
            la.flags |= 0b1_1111 << flag::CHOOSE_RESOURCE;
        }

        Phase::GameOver => {}
    }

    la
}

/// The playable development cards, as [`LegalActions::flags`] bits.
///
/// Shared by `Roll` and `Main` because the rule is one rule: one card per turn,
/// not bought this turn, playable at any point in your own turn. Writing it
/// twice is how the two phases drift apart.
#[inline]
fn dev_card_flags(s: &GameState) -> u32 {
    if s.turn_flags & flags::DEV_PLAYED != 0 {
        return 0;
    }
    let mut f = 0;
    if playable_dev(s, KNIGHT) {
        f |= 1 << flag::PLAY_KNIGHT;
    }
    if playable_dev(s, ROAD_BUILDING) {
        f |= 1 << flag::PLAY_ROAD_BUILDING;
    }
    if playable_dev(s, YEAR_OF_PLENTY) {
        f |= 1 << flag::PLAY_YEAR_OF_PLENTY;
    }
    if playable_dev(s, MONOPOLY) {
        f |= 1 << flag::PLAY_MONOPOLY;
    }
    f
}

/// Maritime trades, always at the best rate the player's ports allow.
///
/// Emitting only the best rate is what keeps this to twenty bits. A player is
/// technically allowed to trade 4:1 while holding a 3:1 port, but that is
/// strictly dominated. If Catanatron turns out to enumerate every affordable
/// rate, M4 move-identity needs three variants per pair and `bank_trades`
/// widens to a `u64` — a one-line change, since `LegalActions` is not part of
/// `GameState`.
#[inline]
fn maritime_trades(s: &GameState, me: &crate::state::PlayerState) -> u32 {
    // Cost gate first, like every other category: find the resources the player
    // can actually give away before asking the bank anything. A player who
    // cannot trade at all — every early-game hand — pays zero bank checks
    // instead of five.
    let mut givers = 0u32;
    for give in 0..N_RESOURCES {
        // The `!= 0` is not redundant with the rate test: it short-circuits the
        // instrumented `trade_rate` call for an empty stack, which is most of
        // them for most of the game.
        if me.hand[give] != 0 && me.hand[give] >= me.trade_rate(give as u8) {
            givers |= 1 << give;
        }
    }
    if givers == 0 {
        return 0;
    }

    // Whether the bank can supply a resource does not depend on what is being
    // given away, so it is scanned once rather than once per (give, get) pair.
    // Checking it inside the inner loop cost 20 checks instead of 5, and the
    // check-ratio assertion is what caught it.
    let mut available = 0u32;
    for r in 0..N_RESOURCES {
        if bank_has(s, r) {
            available |= 1 << r;
        }
    }

    let mut out = 0u32;
    let mut rest = givers;
    while rest != 0 {
        let give = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        // Trading a resource for itself is never legal.
        out |= (available & !(1 << give)) << (give * N_RESOURCES);
    }
    out
}

// ---------------------------------------------------------------------------
// Transition
// ---------------------------------------------------------------------------

/// Action kinds after which some player's victory-point total can differ from
/// what it was before.
///
/// Everything else — rolling, trading, discarding, moving the robber, stealing,
/// monopoly, year of plenty, skipping — moves resources or the phase around and
/// cannot touch a single victory point. Roll alone is about a third of all
/// decisions (970 decisions over 316.5 turns), so gating on this is worth the
/// one branch it costs.
///
/// `K_END_TURN` is deliberately absent: see the dispatch at the end of
/// [`apply`].
///
/// A missing entry here does not produce a subtly wrong game: the property test
/// re-derives every player's total at every decision of every game
/// (`vps stale for {p}` in `tests/proptest_rules.rs`), so it fails loudly.
#[inline]
const fn changes_score(kind: u8) -> bool {
    matches!(
        kind,
        K_BUILD_SETTLEMENT      // settlements, and possibly cuts a rival's road
            | K_BUILD_CITY      // +1
            | K_BUILD_ROAD      // longest road
            | K_BUY_DEV         // the card drawn may be a victory point
            | K_PLAY_KNIGHT // largest army
    )
}

/// The diagnostic for an action the phase does not admit.
///
/// `apply` does not check legality: `generate` is the authority, and the playout
/// loop only ever hands back something `generate` produced. So these arms are
/// unreachable, and they used to say so with `debug_assert!(false, ..)` — which
/// meant a release build handed a malformed action silently did nothing and
/// returned, leaving the caller to find out several actions later.
///
/// Diverging in both profiles costs nothing on the legal path: the match already
/// dispatches on the kind, and this is the arm control reaches only after every
/// other one has failed to match. `#[cold]` and out of line keeps it out of the
/// instruction stream.
#[cold]
#[inline(never)]
fn illegal(kind: u8, phase: Phase) -> ! {
    panic!("action kind {kind} is not legal in {phase:?}")
}

/// The diagnostic for buying a development card the deck cannot supply.
#[cold]
#[inline(never)]
fn empty_deck() -> ! {
    panic!("bought a development card from an empty deck")
}

/// Apply `a`, which must be legal in the current position.
pub fn apply(s: &mut GameState, board: &Board, a: Action) {
    let p = s.current as usize;

    match s.phase {
        Phase::SetupSettlement => {
            debug_assert_eq!(a.kind(), K_BUILD_SETTLEMENT);
            let v = a.arg();
            place_settlement(s, board, p, v);
            // The second settlement pays one card per adjacent producing hex.
            // A corner intersection touches only one, so it pays only one.
            if s.turn >= SETUP_TURNS / 2 {
                for &h in INTERSECTION_HEXES[v as usize].iter() {
                    if h == NONE {
                        continue;
                    }
                    let r = board.hex_resource[h as usize];
                    if r != DESERT && s.bank[r as usize] > 0 {
                        s.bank[r as usize] -= 1;
                        s.players[p].hand[r as usize] += 1;
                    }
                }
            }
            s.phase = Phase::SetupRoad;
        }

        Phase::SetupRoad => {
            debug_assert_eq!(a.kind(), K_BUILD_ROAD);
            place_road(s, p, a.arg());
            s.turn += 1;
            s.current = turn_owner(s.turn);
            s.phase = if s.turn < SETUP_TURNS {
                Phase::SetupSettlement
            } else {
                Phase::Roll
            };
        }

        Phase::Roll => match a.kind() {
            K_ROLL => {
                s.turn_flags |= flags::ROLLED;
                let roll = s.roll_dice();
                if roll == 7 {
                    begin_seven(s);
                } else {
                    production::distribute(s, board, roll);
                    s.phase = Phase::Main;
                }
            }
            k if play_dev_card(s, p, k) => {}
            k => illegal(k, Phase::Roll),
        },

        Phase::Discard => {
            debug_assert_eq!(a.kind(), K_DISCARD);
            let discarded = robber::choose_discard(&s.players[p].hand);
            for ((held, stock), give) in s.players[p]
                .hand
                .iter_mut()
                .zip(s.bank.iter_mut())
                .zip(discarded)
            {
                *held -= give;
                *stock += give;
            }
            // After `p`, not from the owner: `p` may still be over the limit
            // having discarded exactly what the rules ask for, and asking again
            // would take half of the remainder a second time.
            match robber::next_discarder_after(s, p as u8) {
                Some(q) => s.current = q,
                None => {
                    s.phase = Phase::MoveRobber;
                    s.current = s.owner();
                }
            }
        }

        Phase::MoveRobber => {
            debug_assert_eq!(a.kind(), K_MOVE_ROBBER);
            s.robber = a.arg();
            if robber::steal_targets(s) == 0 {
                after_robber(s);
            } else {
                s.phase = Phase::Steal;
            }
        }

        Phase::Steal => {
            debug_assert_eq!(a.kind(), K_STEAL_FROM);
            robber::steal(s, p, a.arg() as usize);
            after_robber(s);
        }

        Phase::Main => match a.kind() {
            K_BUILD_ROAD => {
                pay(s, p, COST_ROAD);
                place_road(s, p, a.arg());
            }
            K_BUILD_SETTLEMENT => {
                pay(s, p, COST_SETTLEMENT);
                place_settlement(s, board, p, a.arg());
            }
            K_BUILD_CITY => {
                pay(s, p, COST_CITY);
                let v = a.arg();
                // The settlement piece goes back into the supply.
                s.players[p].settlements &= !(1u64 << v);
                s.players[p].cities |= 1u64 << v;
            }
            K_MARITIME_TRADE => {
                let (give, get) = a.trade_pair();
                let rate = s.players[p].trade_rate(give);
                s.players[p].hand[give as usize] -= rate;
                s.bank[give as usize] += rate;
                s.bank[get as usize] -= 1;
                s.players[p].hand[get as usize] += 1;
            }
            K_BUY_DEV => {
                pay(s, p, COST_DEV);
                match s.draw_dev() {
                    Some(k) => {
                        s.players[p].devs[k as usize] += 1;
                        s.bought_this_turn[k as usize] += 1;
                    }
                    // `generate` gates `BUY_DEV` on `deck_has_cards`, so an
                    // empty deck here means generation and application
                    // disagree — which is worth a panic, not a no-op.
                    None => empty_deck(),
                }
            }
            k if play_dev_card(s, p, k) => {}
            K_END_TURN => end_turn(s),
            k => illegal(k, Phase::Main),
        },

        Phase::RoadBuilding1 | Phase::RoadBuilding2 => {
            let phase = s.phase;
            let second = phase == Phase::RoadBuilding2;
            match a.kind() {
                K_BUILD_ROAD => {
                    place_road(s, p, a.arg());
                    s.phase = if second {
                        after_dev_card(s)
                    } else {
                        Phase::RoadBuilding2
                    };
                }
                // Nothing legal to place: the rest of the card is forfeited.
                K_SKIP => s.phase = after_dev_card(s),
                k => illegal(k, phase),
            }
        }

        Phase::YearOfPlenty1 | Phase::YearOfPlenty2 => {
            let phase = s.phase;
            let second = phase == Phase::YearOfPlenty2;
            match a.kind() {
                K_CHOOSE_RESOURCE => {
                    let r = a.arg() as usize;
                    s.bank[r] -= 1;
                    s.players[p].hand[r] += 1;
                    s.phase = if second {
                        after_dev_card(s)
                    } else {
                        Phase::YearOfPlenty2
                    };
                }
                K_SKIP => s.phase = after_dev_card(s),
                k => illegal(k, phase),
            }
        }

        Phase::Monopoly => {
            debug_assert_eq!(a.kind(), K_CHOOSE_RESOURCE);
            let r = a.arg() as usize;
            let mut taken = 0u8;
            for q in 0..N_PLAYERS {
                if q != p {
                    taken += s.players[q].hand[r];
                    s.players[q].hand[r] = 0;
                }
            }
            s.players[p].hand[r] += taken;
            s.phase = after_dev_card(s);
        }

        Phase::GameOver => illegal(a.kind(), Phase::GameOver),
    }

    match a.kind() {
        // `end_turn` is the one kind that changes who can win without changing
        // what anybody holds. Every cached `vps` is already current — every
        // path that moves a victory-point component is a `changes_score` kind
        // and refreshed on the spot — so recomputing four totals here would be
        // a proven no-op. Only the new owner has to be tested, and end_turn is
        // about a third of all decisions.
        K_END_TURN => victory::check_owner_won(s),
        k if changes_score(k) => victory::refresh(s),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Shared transitions
// ---------------------------------------------------------------------------

#[inline]
fn pay(s: &mut GameState, p: usize, cost: [u8; N_RESOURCES]) {
    s.players[p].pay(cost);
    for (stock, back) in s.bank.iter_mut().zip(cost) {
        *stock += back;
    }
}

fn place_settlement(s: &mut GameState, board: &Board, p: usize, v: u8) {
    debug_assert!(s.blocked & (1u64 << v) == 0, "settled on a blocked vertex");
    s.players[p].settlements |= 1u64 << v;
    s.occupied |= 1u64 << v;
    s.blocked |= block_mask(v);
    for k in 0..N_PORT_KINDS {
        if board.port_masks[k] & (1u64 << v) != 0 {
            s.players[p].ports |= 1 << k;
        }
    }
    longest_road::on_settlement_built(s, p, v);
}

fn place_road(s: &mut GameState, p: usize, e: u8) {
    debug_assert!(
        s.all_roads() & (1u128 << e) == 0,
        "built on an existing road"
    );
    s.players[p].roads |= 1u128 << e;
    s.players[p].road_ends |= EDGE_END_MASK[e as usize];
    longest_road::on_road_built(s, p);
}

fn consume_dev(s: &mut GameState, p: usize, k: u8) {
    debug_assert!(s.players[p].devs[k as usize] > s.bought_this_turn[k as usize]);
    s.players[p].devs[k as usize] -= 1;
    s.players[p].devs_played[k as usize] += 1;
    s.turn_flags |= flags::DEV_PLAYED;
}

/// Play development card `kind`, if that is what `kind` is. Returns whether it
/// was handled.
///
/// Shared by `Roll` and `Main` for the same reason [`dev_card_flags`] is: one
/// rule, one place. Every card here lands in a phase of its own, and those
/// phases return through [`after_dev_card`], so the same code is correct on
/// either side of the dice.
#[inline]
fn play_dev_card(s: &mut GameState, p: usize, kind: u8) -> bool {
    match kind {
        K_PLAY_KNIGHT => play_knight(s, p),
        K_PLAY_ROAD_BUILDING => {
            consume_dev(s, p, ROAD_BUILDING);
            s.phase = Phase::RoadBuilding1;
        }
        K_PLAY_YEAR_OF_PLENTY => {
            consume_dev(s, p, YEAR_OF_PLENTY);
            s.phase = Phase::YearOfPlenty1;
        }
        K_PLAY_MONOPOLY => {
            consume_dev(s, p, MONOPOLY);
            s.phase = Phase::Monopoly;
        }
        _ => return false,
    }
    true
}

fn play_knight(s: &mut GameState, p: usize) {
    consume_dev(s, p, KNIGHT);
    s.players[p].knights += 1;
    victory::reaward_largest_army(s, p);
    s.phase = Phase::MoveRobber;
}

fn begin_seven(s: &mut GameState) {
    match robber::next_discarder(s) {
        Some(q) => {
            s.phase = Phase::Discard;
            s.current = q;
        }
        None => {
            s.phase = Phase::MoveRobber;
            s.current = s.owner();
        }
    }
}

/// Where control returns after the robber has moved and any steal resolved.
///
/// The robber is reached two ways: from a seven, and from a knight played
/// before the roll. `ROLLED` distinguishes them with no extra state.
#[inline]
fn after_robber(s: &mut GameState) {
    s.current = s.owner();
    s.phase = after_dev_card(s);
}

/// Where a development card's own phases hand control back.
///
/// The same `ROLLED` question `after_robber` asks, and for the same reason: a
/// card can be played on either side of the dice, so "back to Main" is only
/// right once the dice have been thrown. Returning `Main` unconditionally would
/// skip the roll and cost the owner a turn of production — which is exactly the
/// bug the pre-roll golden tests are there to catch.
#[inline]
fn after_dev_card(s: &GameState) -> Phase {
    if s.turn_flags & flags::ROLLED != 0 {
        Phase::Main
    } else {
        Phase::Roll
    }
}

fn end_turn(s: &mut GameState) {
    // Cards bought this turn become playable; they were already in `devs`.
    s.bought_this_turn = [0; N_DEV_KINDS];
    s.turn_flags = 0;
    s.turn += 1;
    s.current = turn_owner(s.turn);
    s.phase = Phase::Roll;
}
