//! A small rule-of-thumb opponent: something better than uniform to train
//! against before a checkpoint exists. It is handed a [`PlayerView`], so its
//! own hand and the public board are all there is for it to read.
//!
//! It is a sparring partner, not a baseline to publish numbers against.

use catan_core::action::*;
use catan_core::cards::*;
use catan_core::legal::LegalActions;
use catan_core::topology::{EDGE_ENDS, HEX_INTERSECTIONS, INTERSECTION_HEXES, NONE};
use catan_core::{Board, N_PLAYERS, Phase, PlayerView, rng};

/// Ways to roll `n` with two dice.
fn pips(n: u8) -> i32 {
    if n == 0 {
        0
    } else {
        6 - (i32::from(n) - 7).abs()
    }
}

/// Expected production of a corner, with a small bonus per distinct resource.
fn vertex_value(board: &Board, v: u8) -> i32 {
    let mut kinds = 0u8;
    let mut total = 0;
    for &h in &INTERSECTION_HEXES[v as usize] {
        if h == NONE {
            continue;
        }
        let r = board.hex_resource[h as usize];
        if r != DESERT {
            kinds |= 1 << r;
            total += pips(board.hex_number[h as usize]);
        }
    }
    total * 3 + kinds.count_ones() as i32
}

fn robber_value(view: PlayerView<'_>, board: &Board, hex: u8) -> i32 {
    let weight = pips(board.hex_number[hex as usize]);
    let corners = HEX_INTERSECTIONS[hex as usize];
    let mut value = 0;
    for p in 0..N_PLAYERS as u8 {
        let player = view.public(p);
        let pieces = (player.settlements & corners).count_ones() as i32
            + 2 * (player.cities & corners).count_ones() as i32;
        if p == view.seat() {
            value -= 10 * weight * pieces;
        } else {
            value += weight * pieces * (1 + i32::from(player.public_vps));
        }
    }
    value
}

/// Cards still missing from `hand` to pay `cost`.
fn deficit(hand: &[u8; N_RESOURCES], cost: &[u8; N_RESOURCES]) -> u32 {
    (0..N_RESOURCES)
        .map(|r| u32::from(cost[r].saturating_sub(hand[r])))
        .sum()
}

/// What the player is saving for.
fn goal(view: PlayerView<'_>, la: &LegalActions) -> [u8; N_RESOURCES] {
    let me = view.public(view.seat());
    if me.settlements != 0 && me.cities_left() > 0 {
        COST_CITY
    } else if me.settlements_left() > 0 && la.settlements == 0 {
        COST_SETTLEMENT
    } else {
        COST_DEV
    }
}

/// The highest-scoring legal action, ties broken at random.
///
/// Scores are tiered by kind, so the ordering between kinds is readable off the
/// constants below. A trade scores above ending the turn only when it brings the
/// hand strictly closer to the goal, which is also what stops it from trading
/// back and forth for ever.
pub fn choose(view: PlayerView<'_>, board: &Board, la: &LegalActions, state: &mut u64) -> Action {
    let hand = view.hand();
    let goal = goal(view, la);
    let score = |a: Action| -> i32 {
        let arg = a.arg();
        match a.kind() {
            K_BUILD_CITY => 9_000 + vertex_value(board, arg),
            K_BUILD_SETTLEMENT => 8_000 + vertex_value(board, arg),
            K_BUILD_ROAD => {
                let (x, y) = EDGE_ENDS[arg as usize];
                let open = |v: u8| {
                    if view.blocked() & (1 << v) == 0 {
                        vertex_value(board, v)
                    } else {
                        0
                    }
                };
                let reach = open(x).max(open(y));
                // Roads are the cheapest way to waste wood: once there is
                // somewhere to settle, stop building them.
                if view.phase() == Phase::Main && la.settlements != 0 {
                    -1
                } else {
                    3_000 + reach
                }
            }
            K_PLAY_KNIGHT => {
                if robber_value(view, board, view.robber()) < 0 {
                    7_000
                } else if view.phase() == Phase::Main {
                    2_000
                } else {
                    -1
                }
            }
            K_PLAY_ROAD_BUILDING | K_PLAY_YEAR_OF_PLENTY | K_PLAY_MONOPOLY => {
                if view.phase() == Phase::Main {
                    6_000
                } else {
                    -1
                }
            }
            K_BUY_DEV => 4_000,
            K_MARITIME_TRADE => {
                let (rate, give, get) = a.trade_triple();
                let mut after = hand;
                after[give as usize] -= rate;
                after[get as usize] += 1;
                if deficit(&after, &goal) < deficit(&hand, &goal) {
                    1_000 - i32::from(rate)
                } else {
                    -1_000
                }
            }
            K_ROLL => 100,
            K_END_TURN => 0,
            K_MOVE_ROBBER => robber_value(view, board, arg),
            K_STEAL_FROM => i32::from(view.public(arg).hand_size),
            K_DISCARD => i32::from(hand[arg as usize]) - i32::from(goal[arg as usize]),
            K_CHOOSE_RESOURCE => {
                let r = arg as usize;
                10 * i32::from(goal[r].saturating_sub(hand[r])) - i32::from(hand[r])
            }
            _ => 0,
        }
    };

    let counts = la.counts();
    let mut best = la.select_with(&counts, 0);
    let mut best_score = i32::MIN;
    let mut ties = 0;
    for a in (0..la.count()).map(|k| la.select_with(&counts, k)) {
        let v = score(a);
        if v > best_score {
            (best, best_score, ties) = (a, v, 1);
        } else if v == best_score {
            ties += 1;
            if rng::below(state, ties) == 0 {
                best = a;
            }
        }
    }
    best
}
