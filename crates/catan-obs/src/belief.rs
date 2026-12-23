//! Card counting from the public event log.
//!
//! For every seat the tracker keeps, per resource, a hard interval `[min, max]`
//! and an expected count.
//!
//! - The **intervals are sound**: the true count is always inside them. They
//!   are tightened with the two exact totals a counter has — each seat's hand
//!   size, and how many of each resource the opponents hold between them.
//! - The **expectations are an approximation**, not the exact posterior. They
//!   treat a hidden steal as taking a proportional slice of the victim's
//!   expected hand, then rebalance to the hand sizes and resource totals. They
//!   are a feature and a sampling weight, never a fact.

use catan_core::cards::*;
use catan_core::event::{Event, Piece};
use catan_core::state::N_PLAYERS;

use crate::view::{N_OPPONENTS, ObserverView, absolute_seat, opponents};

/// No seat can hold more development cards than the deck has.
pub const MAX_UNPLAYED_DEVS: usize = DEV_DECK_SIZE as usize;

/// Sweeps of the row/column rebalancing. Three rows by five columns settles far
/// sooner than this.
const BALANCE_SWEEPS: usize = 24;

/// What the tracker knows about one hand.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct HandBelief {
    pub size: u8,
    pub min: [u8; N_RESOURCES],
    pub max: [u8; N_RESOURCES],
    pub expected: [f32; N_RESOURCES],
}

impl HandBelief {
    fn gain(&mut self, r: usize, n: u8) {
        self.size += n;
        self.min[r] += n;
        self.max[r] += n;
        self.expected[r] += n as f32;
    }

    /// `n` cards of `r` were seen leaving the hand.
    fn lose(&mut self, r: usize, n: u8) {
        debug_assert!(
            self.max[r] >= n,
            "spent more than the tracker thought possible"
        );
        self.size = self.size.saturating_sub(n);
        self.min[r] = self.min[r].saturating_sub(n);
        self.max[r] = self.max[r].saturating_sub(n);
        self.expected[r] = (self.expected[r] - n as f32).max(0.0);
    }
}

/// Purchase turns of one seat's unplayed development cards, oldest first.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Purchases {
    len: u8,
    turn: [u16; MAX_UNPLAYED_DEVS],
}

impl Purchases {
    const EMPTY: Purchases = Purchases {
        len: 0,
        turn: [0; MAX_UNPLAYED_DEVS],
    };

    fn as_slice(&self) -> &[u16] {
        &self.turn[..self.len as usize]
    }

    fn push(&mut self, turn: u16) {
        self.turn[self.len as usize] = turn;
        self.len += 1;
    }

    /// Which purchase a played card came from is not public, so the oldest is
    /// the one retired.
    fn retire_oldest(&mut self) {
        if self.len > 0 {
            self.turn.copy_within(1..self.len as usize, 0);
            self.len -= 1;
            self.turn[self.len as usize] = 0;
        }
    }
}

/// One seat's running account of the table. Lives outside `GameState`.
///
/// Feed it **every** event from the start of the game with
/// [`observe`](Self::observe). It redacts each one for its own seat before
/// reading it, so handing it the referee's unredacted log cannot leak.
///
/// Seat arguments are absolute.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BeliefTracker {
    seat: u8,
    turn: u16,
    /// Cards of each resource in all four hands together.
    held: [u8; N_RESOURCES],
    hands: [HandBelief; N_PLAYERS],
    devs: [Purchases; N_PLAYERS],
}

impl BeliefTracker {
    /// A tracker for `seat` at the start of a game.
    pub fn new(seat: u8) -> BeliefTracker {
        assert!((seat as usize) < N_PLAYERS, "no such seat: {seat}");
        BeliefTracker {
            seat,
            turn: 0,
            held: [0; N_RESOURCES],
            hands: [HandBelief::default(); N_PLAYERS],
            devs: [Purchases::EMPTY; N_PLAYERS],
        }
    }

    /// A tracker joining a game in progress, with no history: opponents' hands
    /// are bounded only by their sizes and the resource totals, and every
    /// unplayed development card is taken to be one turn old, except the
    /// observer's own purchases this turn, which the view knows.
    pub fn from_view(view: &ObserverView) -> BeliefTracker {
        let mut t = BeliefTracker::new(view.seat);
        t.turn = view.turn;
        t.held = std::array::from_fn(|r| BANK_START[r] - view.bank[r]);
        let pool = view.opponent_cards();
        let pooled: f32 = pool.iter().map(|&n| n as f32).sum();
        for (rel, seat) in view.seats.iter().enumerate() {
            let q = absolute_seat(view.seat, rel as u8) as usize;
            let h = &mut t.hands[q];
            h.size = seat.hand_size;
            if rel == 0 {
                h.min = view.hand;
                h.max = view.hand;
                h.expected = view.hand.map(f32::from);
            } else {
                h.max = pool.map(|n| n.min(h.size));
                h.expected = pool
                    .map(|n| h.size as f32 * n as f32 / if pooled > 0.0 { pooled } else { 1.0 });
            }
            let fresh: u8 = if rel == 0 {
                view.bought_this_turn.iter().sum()
            } else {
                0
            };
            for i in 0..seat.dev_count {
                let turns_ago = u16::from(i < seat.dev_count - fresh);
                t.devs[q].push(view.turn.saturating_sub(turns_ago));
            }
        }
        t.refine();
        t
    }

    #[inline]
    pub fn seat(&self) -> u8 {
        self.seat
    }

    /// Turns completed, as counted from the log.
    #[inline]
    pub fn turn(&self) -> u16 {
        self.turn
    }

    #[inline]
    pub fn hand(&self, seat: u8) -> &HandBelief {
        &self.hands[seat as usize]
    }

    /// Unplayed development cards `seat` holds.
    #[inline]
    pub fn dev_count(&self, seat: u8) -> u8 {
        self.devs[seat as usize].len
    }

    /// Age in turns of each unplayed development card, oldest first. Age 0 was
    /// bought this turn and cannot be played yet.
    pub fn dev_ages(&self, seat: u8) -> impl Iterator<Item = u16> + '_ {
        self.devs[seat as usize]
            .as_slice()
            .iter()
            .map(|&bought| self.turn.saturating_sub(bought))
    }

    /// How many of `seat`'s cards were bought this turn.
    pub fn bought_this_turn(&self, seat: u8) -> u8 {
        self.dev_ages(seat).filter(|&age| age == 0).count() as u8
    }

    /// Take in one event.
    pub fn observe(&mut self, event: &Event) {
        match event.redacted_for(self.seat) {
            Event::Produced { seat, cards } => {
                for (r, &n) in cards.iter().enumerate() {
                    self.gain(seat, r, n);
                }
            }
            Event::TookResource { seat, resource } => self.gain(seat, resource as usize, 1),
            Event::Discarded { seat, resource } => self.lose(seat, resource as usize, 1),
            Event::MaritimeTraded {
                seat,
                rate,
                give,
                get,
            } => {
                self.lose(seat, give as usize, rate);
                self.gain(seat, get as usize, 1);
            }
            Event::Built {
                seat,
                piece,
                paid: true,
                ..
            } => self.pay(
                seat,
                match piece {
                    Piece::Road => COST_ROAD,
                    Piece::Settlement => COST_SETTLEMENT,
                    Piece::City => COST_CITY,
                },
            ),
            Event::DevBought { seat, .. } => {
                self.pay(seat, COST_DEV);
                self.devs[seat as usize].push(self.turn);
            }
            // No hand changes, so there is nothing to refine.
            Event::DevPlayed { seat, .. } => {
                self.devs[seat as usize].retire_oldest();
                return;
            }
            Event::Stole {
                thief,
                victim,
                resource: Some(r),
            } => {
                self.lose(victim, r as usize, 1);
                self.gain(thief, r as usize, 1);
            }
            Event::Stole {
                thief,
                victim,
                resource: None,
            } => self.hidden_steal(thief as usize, victim as usize),
            Event::Monopolized {
                seat,
                resource,
                taken,
            } => {
                let r = resource as usize;
                let mut total = 0;
                for (q, &n) in taken.iter().enumerate() {
                    if q == seat as usize {
                        continue;
                    }
                    let h = &mut self.hands[q];
                    h.size = h.size.saturating_sub(n);
                    h.min[r] = 0;
                    h.max[r] = 0;
                    h.expected[r] = 0.0;
                    self.held[r] = self.held[r].saturating_sub(n);
                    total += n;
                }
                self.gain(seat, r, total);
            }
            Event::TurnEnded { .. } => {
                self.turn += 1;
                return;
            }
            Event::Built { paid: false, .. }
            | Event::DiceRolled { .. }
            | Event::RobberMoved { .. } => return,
        }
        self.refine();
    }

    fn gain(&mut self, seat: u8, r: usize, n: u8) {
        self.hands[seat as usize].gain(r, n);
        self.held[r] += n;
    }

    fn lose(&mut self, seat: u8, r: usize, n: u8) {
        self.hands[seat as usize].lose(r, n);
        self.held[r] = self.held[r].saturating_sub(n);
    }

    fn pay(&mut self, seat: u8, cost: [u8; N_RESOURCES]) {
        for (r, &n) in cost.iter().enumerate() {
            if n > 0 {
                self.lose(seat, r, n);
            }
        }
    }

    /// A card moved from `victim` to `thief` and the observer saw only its back.
    fn hidden_steal(&mut self, thief: usize, victim: usize) {
        let before = self.hands[victim];
        debug_assert!(before.size > 0);
        let mut taker = self.hands[thief];
        let mut giver = before;
        for r in 0..N_RESOURCES {
            if before.max[r] == 0 {
                continue;
            }
            let share = before.expected[r] / before.size as f32;
            giver.expected[r] = (giver.expected[r] - share).max(0.0);
            taker.expected[r] += share;
            // Any resource the victim could have held may be the one that left,
            // or may be one that stayed.
            giver.min[r] = giver.min[r].saturating_sub(1);
            taker.max[r] += 1;
        }
        giver.size = giver.size.saturating_sub(1);
        taker.size += 1;
        self.hands[victim] = giver;
        self.hands[thief] = taker;
    }

    /// Tighten the opponents' intervals against the exact totals, then
    /// rebalance their expectations.
    fn refine(&mut self) {
        let opp = opponents(self.seat);
        let me = self.seat as usize;
        let total: [i16; N_RESOURCES] =
            std::array::from_fn(|r| self.held[r] as i16 - self.hands[me].min[r] as i16);

        loop {
            let mut changed = false;
            for &q in &opp {
                for (r, &of_r) in total.iter().enumerate() {
                    let h = &self.hands[q];
                    let size = h.size as i16;
                    let row_min: i16 = h.min.iter().map(|&n| n as i16).sum();
                    let row_max: i16 = h.max.iter().map(|&n| n as i16).sum();
                    let (mut col_min, mut col_max) = (0i16, 0i16);
                    for &p in opp.iter().filter(|&&p| p != q) {
                        col_min += self.hands[p].min[r] as i16;
                        col_max += self.hands[p].max[r] as i16;
                    }
                    let (old_min, old_max) = (h.min[r] as i16, h.max[r] as i16);
                    let max = old_max.min(size - (row_min - old_min)).min(of_r - col_min);
                    let min = old_min.max(size - (row_max - old_max)).max(of_r - col_max);
                    debug_assert!(0 <= min && min <= max, "the log contradicts itself");
                    // A tracker that missed events must still terminate, with
                    // bounds `determinize` can reject.
                    let max = max.max(0);
                    let min = min.clamp(0, max);
                    if (min, max) != (old_min, old_max) {
                        self.hands[q].min[r] = min as u8;
                        self.hands[q].max[r] = max as u8;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Nothing to balance when every hand is known.
        if opp.iter().all(|&q| self.hands[q].min == self.hands[q].max) {
            for q in opp {
                self.hands[q].expected = self.hands[q].min.map(f32::from);
            }
            return;
        }

        // Rebalance the part above the minimum, `x`, within `0..=max - min`.
        let mut x = [[0f32; N_RESOURCES]; N_OPPONENTS];
        let mut cap = [[0f32; N_RESOURCES]; N_OPPONENTS];
        let mut row = [0f32; N_OPPONENTS];
        let mut col = total.map(f32::from);
        for (i, &q) in opp.iter().enumerate() {
            let h = &self.hands[q];
            row[i] = h.size as f32;
            for r in 0..N_RESOURCES {
                cap[i][r] = (h.max[r] - h.min[r]) as f32;
                x[i][r] = (h.expected[r] - h.min[r] as f32).clamp(0.0, cap[i][r]);
                row[i] -= h.min[r] as f32;
                col[r] -= h.min[r] as f32;
            }
        }
        for _ in 0..BALANCE_SWEEPS {
            for r in 0..N_RESOURCES {
                let mut column: [f32; N_OPPONENTS] = std::array::from_fn(|i| x[i][r]);
                scale_to(&mut column, &std::array::from_fn(|i| cap[i][r]), col[r]);
                for i in 0..N_OPPONENTS {
                    x[i][r] = column[i];
                }
            }
            // Rows last, so that expected counts add up to the hand size.
            for i in 0..N_OPPONENTS {
                scale_to(&mut x[i], &cap[i], row[i]);
            }
        }
        for (i, &q) in opp.iter().enumerate() {
            let h = &mut self.hands[q];
            for (r, &above) in x[i].iter().enumerate() {
                h.expected[r] = h.min[r] as f32 + above;
            }
        }
    }
}

/// Move `x` so that it sums to `target` with `0 <= x[i] <= cap[i]`: shrink
/// proportionally, or grow into the remaining headroom.
fn scale_to<const N: usize>(x: &mut [f32; N], cap: &[f32; N], target: f32) {
    let sum: f32 = x.iter().sum();
    if sum > target {
        let k = target.max(0.0) / sum;
        x.iter_mut().for_each(|v| *v *= k);
    } else if sum < target {
        let room: f32 = cap.iter().zip(x.iter()).map(|(c, v)| c - v).sum();
        if room > 0.0 {
            let k = ((target - sum) / room).min(1.0);
            for (v, c) in x.iter_mut().zip(cap) {
                *v += k * (c - *v);
            }
        }
    }
}
