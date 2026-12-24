// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Catanatron (https://github.com/bcollazo/catanatron).

//! The features of Catanatron's `base_fn` (`players/value.py` and
//! `features.py` at `d3f4ad05`), computed from an [`ObserverView`].
//!
//! For a seat other than the viewer's, the two features that need the cards'
//! identities (`hand_synergy`, `vp_cards`) are zero. Catanatron itself only
//! ever computes them for its own seat.

use catan_core::cards::*;
use catan_core::topology::*;
use catan_core::{Board, N_PLAYERS};
use catan_obs::{ObserverView, SeatView, relative_seat};

use crate::chance::dice_ways;

/// Catanatron's `TRANSLATE_VARIETY`: a new resource is worth four production
/// points.
const TRANSLATE_VARIETY: f64 = 4.0;
const PROBA_POINT: f64 = 2.778 / 100.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Features {
    pub public_vps: f64,
    /// Expected cards per roll, robber applied, plus the variety bonus.
    pub production: f64,
    /// The same for the next seat only, without the bonus.
    pub enemy_production: f64,
    pub reachable_production_0: f64,
    pub reachable_production_1: f64,
    pub hand_synergy: f64,
    pub buildable_nodes: f64,
    pub num_tiles: f64,
    pub num_in_hand: f64,
    pub longest_road: f64,
    pub hand_devs: f64,
    pub army_size: f64,
    /// Victory-point cards, known only to their holder.
    pub vp_cards: f64,
}

/// The features of the seat at absolute index `seat`.
pub fn extract(view: &ObserverView, board: &Board, seat: usize) -> Features {
    let me = public(view, seat);
    let buildings = me.settlements | me.cities;
    let own = seat == view.seat as usize;

    let production = production(view, board, seat);
    let variety = production.iter().filter(|&&p| p != 0.0).count() as f64;
    let enemy = self::production(view, board, (seat + 1) % N_PLAYERS);

    // Reachability: the nodes this seat could own, against those its roads
    // already touch (level 0) and those one road further (level 1).
    let buildable = !view.blocked & MASK_54;
    let zero = me.road_ends | buildings;
    let enemy_nodes = view.occupied & !buildings;
    let mut enemy_roads = 0u128;
    for p in (0..N_PLAYERS).filter(|&p| p != seat) {
        enemy_roads |= public(view, p).roads;
    }
    let mut one = zero;
    for v in bits(zero & !enemy_nodes) {
        let mut edges = INTERSECTION_EDGE_MASK[v] & !enemy_roads;
        while edges != 0 {
            let e = edges.trailing_zeros() as usize;
            edges &= edges - 1;
            one |= EDGE_END_MASK[e];
        }
    }
    let owned_or_buildable = buildings | buildable;

    let mut tiles = 0u32;
    for v in bits(buildings) {
        for &h in INTERSECTION_HEXES[v].iter().filter(|&&h| h != NONE) {
            tiles |= 1 << h;
        }
    }

    let (hand_synergy, vp_cards) = if own {
        (
            synergy(view.hand),
            f64::from(view.devs[VICTORY_POINT as usize]),
        )
    } else {
        (0.0, 0.0)
    };

    Features {
        public_vps: f64::from(me.public_vps),
        production: sum_in_their_order(production) + variety * TRANSLATE_VARIETY * PROBA_POINT,
        enemy_production: sum_in_their_order(enemy),
        reachable_production_0: node_production(board, owned_or_buildable & zero),
        reachable_production_1: node_production(board, owned_or_buildable & one),
        hand_synergy,
        buildable_nodes: f64::from((zero & buildable).count_ones()),
        num_tiles: f64::from(tiles.count_ones()),
        num_in_hand: f64::from(me.hand_size),
        longest_road: f64::from(me.longest_road),
        hand_devs: f64::from(me.dev_count),
        army_size: f64::from(me.devs_played[KNIGHT as usize]),
        vp_cards,
    }
}

pub(super) fn public(view: &ObserverView, seat: usize) -> &SeatView {
    &view.seats[usize::from(relative_seat(view.seat, seat as u8))]
}

/// How close the hand is to a city and to a settlement.
fn synergy(hand: [u8; N_RESOURCES]) -> f64 {
    let short = |r: u8, need: u8| f64::from(need.saturating_sub(hand[r as usize]));
    let to_city = (short(WHEAT, 2) + short(ORE, 3)) / 5.0;
    let to_settlement =
        (short(WHEAT, 1) + short(SHEEP, 1) + short(BRICK, 1) + short(WOOD, 1)) / 4.0;
    (2.0 - to_city - to_settlement) / 2.0
}

/// `number_probability`, accumulated in 36ths the way theirs is.
fn probability(number: u8) -> f64 {
    (0..dice_ways(number)).fold(0.0, |p, _| p + 1.0 / 36.0)
}

/// Expected cards per roll, per resource, for one seat: cities count twice and
/// the robbed hex not at all.
fn production(view: &ObserverView, board: &Board, seat: usize) -> [f64; N_RESOURCES] {
    let p = public(view, seat);
    let mut out = [0.0; N_RESOURCES];
    for (mask, weight) in [(p.settlements, 1.0), (p.cities, 2.0)] {
        for v in bits(mask) {
            for &h in INTERSECTION_HEXES[v].iter().filter(|&&h| h != NONE) {
                let r = board.hex_resource[h as usize];
                if r != DESERT && h != view.robber {
                    out[r as usize] += weight * probability(board.hex_number[h as usize]);
                }
            }
        }
    }
    out
}

/// `value_production` adds wheat, ore, sheep, wood, brick in that order. Do not
/// tidy it: float order decides ties.
fn sum_in_their_order(p: [f64; N_RESOURCES]) -> f64 {
    [WHEAT, ORE, SHEEP, WOOD, BRICK]
        .iter()
        .fold(0.0, |sum, &r| sum + p[r as usize])
}

/// Total production of a set of intersections, robber ignored.
fn node_production(board: &Board, nodes: u64) -> f64 {
    let mut per = [0.0; N_RESOURCES];
    for v in bits(nodes) {
        for &h in INTERSECTION_HEXES[v].iter().filter(|&&h| h != NONE) {
            let r = board.hex_resource[h as usize];
            if r != DESERT {
                per[r as usize] += probability(board.hex_number[h as usize]);
            }
        }
    }
    per.iter().sum()
}

pub(super) fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (m != 0).then(|| {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            v
        })
    })
}
