//! A cheap static policy head: rules of thumb, no lookahead.
//!
//! Its job is to rank candidates well enough that a search can drop the tail,
//! so it has to separate actions of the same kind (which corner, which edge,
//! which trade) and not only the kinds.

use catan_core::action::*;
use catan_core::cards::*;
use catan_core::topology::*;
use catan_core::{Action, Board, LegalActions, Phase};
use catan_obs::{ObserverView, relative_seat};

use super::features::bits;

/// Priors for the actions of the seat to move, which should be the viewer.
pub(super) fn priors(view: &ObserverView, board: &Board, la: &LegalActions) -> Vec<f32> {
    let logits: Vec<f32> = (0..la.count())
        .map(|k| logit(view, board, la.select(k)))
        .collect();
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|&x| (x - top).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|x| x / sum).collect()
}

/// Dots on the number tokens around a corner: 36ths of a card per roll.
fn pips(board: &Board, v: usize) -> f32 {
    INTERSECTION_HEXES[v]
        .iter()
        .filter(|&&h| h != NONE)
        .map(|&h| hex_pips(board, h as usize))
        .sum()
}

fn hex_pips(board: &Board, h: usize) -> f32 {
    match board.hex_number[h] {
        0 => 0.0,
        n => f32::from(6 - n.abs_diff(7)),
    }
}

/// How many cards the builds still within reach are missing, over all of them.
fn shortfall(hand: [u8; N_RESOURCES]) -> u8 {
    [COST_SETTLEMENT, COST_CITY, COST_DEV]
        .iter()
        .map(|cost| {
            hand.iter()
                .zip(cost)
                .map(|(&have, &need)| need.saturating_sub(have))
                .sum::<u8>()
        })
        .sum()
}

fn logit(view: &ObserverView, board: &Board, a: Action) -> f32 {
    let arg = a.arg() as usize;
    let hand = view.hand;
    match a.kind() {
        K_BUILD_CITY => 6.0 + pips(board, arg) * 0.2,
        K_BUILD_SETTLEMENT => 5.0 + pips(board, arg) * 0.3,
        K_BUILD_ROAD => {
            // Where the road leads: an open corner at either end, or one step on.
            let open = !view.blocked & MASK_54;
            let mut best = 0.0f32;
            for v in bits(EDGE_END_MASK[arg]) {
                if open & (1 << v) != 0 {
                    best = best.max(pips(board, v));
                }
                for u in bits(NEIGHBOR_MASK[v] & open) {
                    best = best.max(pips(board, u) * 0.6);
                }
            }
            1.0 + best * 0.2
        }
        K_BUY_DEV => 2.5,
        K_PLAY_KNIGHT | K_PLAY_MONOPOLY | K_PLAY_YEAR_OF_PLENTY | K_PLAY_ROAD_BUILDING => 2.5,
        K_ROLL => 2.0,
        K_END_TURN => 1.0,
        K_MARITIME_TRADE => {
            let (rate, give, get) = a.trade_triple();
            let mut after = hand;
            // Saturating: a caller may pass another seat's view.
            after[give as usize] = after[give as usize].saturating_sub(rate);
            after[get as usize] += 1;
            let gain = f32::from(shortfall(hand)) - f32::from(shortfall(after));
            0.5 + gain * 0.8
        }
        K_MOVE_ROBBER => {
            // Pips denied to rivals, weighted up for the leaders, minus our own.
            let corners = HEX_INTERSECTIONS[arg];
            let mut swing = 0.0;
            for (rel, public) in view.seats.iter().enumerate() {
                let count = (corners & public.settlements).count_ones()
                    + 2 * (corners & public.cities).count_ones();
                let weight = if rel == view.current as usize {
                    -2.0
                } else {
                    0.5 + f32::from(public.public_vps) * 0.1
                };
                swing += count as f32 * weight;
            }
            1.0 + swing * hex_pips(board, arg) * 0.2
        }
        K_STEAL_FROM => {
            let victim = &view.seats[usize::from(relative_seat(view.seat, arg as u8))];
            1.0 + f32::from(victim.public_vps) * 0.3 + f32::from(victim.hand_size) * 0.05
        }
        K_CHOOSE_RESOURCE => {
            // Monopoly takes every copy the rivals hold, not one card.
            let gain = if view.phase == Phase::Monopoly {
                view.opponent_cards()[arg]
            } else {
                1
            };
            let mut after = hand;
            after[arg] += gain;
            let filled = f32::from(shortfall(hand)) - f32::from(shortfall(after));
            1.0 + filled + f32::from(gain) * 0.2
        }
        K_DISCARD => f32::from(hand[arg]),
        _ => 0.0,
    }
}
