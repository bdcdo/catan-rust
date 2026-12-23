//! Filling the hidden information back in, for search over sampled worlds.

use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::rng;
use catan_core::state::{GameState, N_PLAYERS, Phase};

use crate::belief::BeliefTracker;
use crate::view::{N_OPPONENTS, ObserverView, absolute_seat, opponents};

/// Keeps a resource the expectation has written off, but the bounds still
/// allow, reachable.
const WEIGHT_FLOOR: f32 = 0.02;

type Matrix = [[u8; N_RESOURCES]; N_OPPONENTS];

impl BeliefTracker {
    /// Sample a complete `GameState` that the observer cannot distinguish from
    /// the real one.
    ///
    /// The result agrees with `view` on everything visible, conserves the bank
    /// and the development deck, and keeps each opponent's hand inside this
    /// tracker's bounds. Its dice generator is seeded from `seed_source`, never
    /// from the real game, so searching it reveals nothing about future rolls.
    ///
    /// The method takes the view rather than the state, so it cannot peek.
    ///
    /// Sampling is weighted by the tracker's expectations and by the unseen
    /// development pool; it is not an exact draw from the posterior.
    ///
    /// # Panics
    ///
    /// If the tracker belongs to another seat, or its bounds contradict the
    /// view because it was not fed this game's events.
    pub fn determinize(
        &self,
        view: &ObserverView,
        board: &Board,
        seed_source: &mut u64,
    ) -> GameState {
        assert_eq!(self.seat(), view.seat, "tracker and view disagree on seat");
        let seed = (rng::next_u32(seed_source) as u64) << 32 | rng::next_u32(seed_source) as u64;
        let mut s = GameState::new(seed, board);
        view.write_public(&mut s);
        self.deal_resources(view, seed_source, &mut s);
        self.deal_devs(view, seed_source, &mut s);
        for p in 0..s.players.len() {
            s.players[p].vps = s.recompute_vps(p);
        }
        s
    }

    fn deal_resources(&self, view: &ObserverView, random: &mut u64, s: &mut GameState) {
        let seats = opponents(view.seat);
        let supply = view.opponent_cards();
        let size: [u8; N_OPPONENTS] = std::array::from_fn(|i| view.seats[i + 1].hand_size);
        let low: Matrix = std::array::from_fn(|i| self.hand(seats[i] as u8).min);
        let high: Matrix = std::array::from_fn(|i| self.hand(seats[i] as u8).max);
        let (mut need, mut left, mut cap) = residual(&low, &high, &size, &supply)
            .filter(|(need, left, cap)| feasible(need, left, cap))
            .expect("the tracker was not fed this game's events");

        let mut hand = low;
        loop {
            let pending: u32 = need.iter().map(|&n| n as u32).sum();
            if pending == 0 {
                break;
            }
            // Whose card, in proportion to how many each still needs.
            let mut pick = rng::below(random, pending);
            let mut i = 0;
            while pick >= need[i] as u32 {
                pick -= need[i] as u32;
                i += 1;
            }
            // Which resource, among those that leave the rest dealable.
            let expected = self.hand(seats[i] as u8).expected;
            let weight: [f32; N_RESOURCES] = std::array::from_fn(|r| {
                if left[r] == 0 || cap[i][r] == 0 {
                    return 0.0;
                }
                let (mut n, mut l, mut c) = (need, left, cap);
                n[i] -= 1;
                l[r] -= 1;
                c[i][r] -= 1;
                if !feasible(&n, &l, &c) {
                    return 0.0;
                }
                (expected[r] - hand[i][r] as f32).max(0.0) + WEIGHT_FLOOR
            });
            let r = pick_weighted(random, &weight);
            hand[i][r] += 1;
            need[i] -= 1;
            left[r] -= 1;
            cap[i][r] -= 1;
        }

        for (i, &p) in seats.iter().enumerate() {
            s.players[p].hand = hand[i];
        }
    }

    fn deal_devs(&self, view: &ObserverView, random: &mut u64, s: &mut GameState) {
        const VP: usize = VICTORY_POINT as usize;
        let mut pool = view.unseen_devs();
        let owner = view.turn_owner as usize;
        // The observer's own seat needs nothing dealt.
        let limits: [(u8, u8); N_PLAYERS] = std::array::from_fn(|rel| match rel {
            0 => (0, 0),
            _ => victory_card_limits(view, rel),
        });
        // Cards each seat must be dealt that are not victory cards.
        let mut reserved: [u8; N_PLAYERS] = std::array::from_fn(|rel| match rel {
            0 => 0,
            _ => view.seats[rel].dev_count - limits[rel].1,
        });

        let order = std::array::from_fn::<usize, N_PLAYERS, _>(|i| (owner + i) % N_PLAYERS);
        for rel in order.into_iter().filter(|&rel| rel != 0) {
            let p = absolute_seat(view.seat, rel as u8) as usize;
            let count = view.seats[rel].dev_count;
            let (at_least, at_most) = limits[rel];
            reserved[rel] = 0;
            let later: u8 = reserved.iter().sum();

            let mut devs = [0u8; N_DEV_KINDS];
            devs[VP] = at_least.min(pool[VP]);
            pool[VP] -= devs[VP];
            for dealt in devs[VP]..count {
                let mut open = pool;
                if devs[VP] >= at_most {
                    open[VP] = 0;
                } else if count - dealt <= at_most - devs[VP]
                    && pool.iter().sum::<u8>() - pool[VP] <= later
                {
                    // What is left that is not a victory card is spoken for.
                    open = [0; N_DEV_KINDS];
                    open[VP] = pool[VP];
                }
                let k = rng::draw_weighted(random, &mut open)
                    .expect("the unseen pool covers every unplayed card")
                    as usize;
                devs[k] += 1;
                pool[k] -= 1;
            }
            s.players[p].devs = devs;

            if rel == owner {
                // Which of the owner's cards are this turn's purchases.
                let mut held = devs;
                let mut bought = [0u8; N_DEV_KINDS];
                for _ in 0..self.bought_this_turn(p as u8).min(count) {
                    if let Some(k) = rng::draw_weighted(random, &mut held) {
                        bought[k as usize] += 1;
                    }
                }
                s.bought_this_turn = bought;
            }
        }
        // Everything not in a hand is the deck.
        s.dev_deck = pool;
    }
}

/// The fewest and most victory-point cards an opponent can be holding.
///
/// Ten points on your own turn ends the game, so nobody is dealt enough to have
/// already won. Longest road is the one award that can arrive on somebody
/// else's turn, so its holder may be sitting on ten or eleven until their own.
fn victory_card_limits(view: &ObserverView, rel: usize) -> (u8, u8) {
    let seat = &view.seats[rel];
    let is_owner = view.turn_owner as usize == rel;
    if is_owner && view.phase == Phase::GameOver {
        // The owner won, so holds at least what was missing.
        let short = WINNING_VPS.saturating_sub(seat.public_vps);
        return (short.min(seat.dev_count), seat.dev_count);
    }
    let off_turn = if !is_owner && view.longest_road_holder as usize == rel {
        2
    } else {
        0
    };
    let most = (WINNING_VPS - 1 + off_turn).saturating_sub(seat.public_vps);
    (0, most.min(seat.dev_count))
}

/// Cards still to place once every minimum is dealt: per hand, per resource,
/// and the room in each cell. `None` if the bounds contradict the totals.
fn residual(
    low: &Matrix,
    high: &Matrix,
    size: &[u8; N_OPPONENTS],
    supply: &[u8; N_RESOURCES],
) -> Option<([u8; N_OPPONENTS], [u8; N_RESOURCES], Matrix)> {
    let mut need = *size;
    let mut left = *supply;
    let mut cap = [[0u8; N_RESOURCES]; N_OPPONENTS];
    for i in 0..N_OPPONENTS {
        for r in 0..N_RESOURCES {
            cap[i][r] = high[i][r].checked_sub(low[i][r])?;
            need[i] = need[i].checked_sub(low[i][r])?;
            left[r] = left[r].checked_sub(low[i][r])?;
        }
    }
    Some((need, left, cap))
}

/// Whether the cards can still be dealt: the max-flow/min-cut condition for a
/// three-by-five transportation problem with cell capacities, checked over all
/// eight subsets of hands.
fn feasible(need: &[u8; N_OPPONENTS], left: &[u8; N_RESOURCES], cap: &Matrix) -> bool {
    let total_need: u32 = need.iter().map(|&n| n as u32).sum();
    let total_left: u32 = left.iter().map(|&n| n as u32).sum();
    total_need == total_left
        && (1u32..1 << N_OPPONENTS).all(|set| {
            let inside = |i: &usize| set & (1 << i) != 0;
            let want: u32 = (0..N_OPPONENTS)
                .filter(inside)
                .map(|i| need[i] as u32)
                .sum();
            let can: u32 = (0..N_RESOURCES)
                .map(|r| {
                    let room: u32 = (0..N_OPPONENTS)
                        .filter(inside)
                        .map(|i| cap[i][r] as u32)
                        .sum();
                    room.min(left[r] as u32)
                })
                .sum();
            want <= can
        })
}

/// An index drawn in proportion to `weight`, never one of weight zero.
fn pick_weighted(random: &mut u64, weight: &[f32; N_RESOURCES]) -> usize {
    const SCALE: u32 = 1 << 24;
    let total: f32 = weight.iter().sum();
    debug_assert!(total > 0.0, "no resource can be dealt");
    let mut x = rng::below(random, SCALE) as f32 / SCALE as f32 * total;
    let mut chosen = 0;
    for (r, &w) in weight.iter().enumerate() {
        if w > 0.0 {
            chosen = r;
            if x < w {
                break;
            }
            x -= w;
        }
    }
    chosen
}
