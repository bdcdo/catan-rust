//! [`ObserverView`]: the part of a [`GameState`] one seat is entitled to.
//!
//! It is an owned projection rather than a borrow of the state. A view that
//! borrows can be made to leak by adding one accessor; a struct that does not
//! contain the opponents' cards cannot.

use catan_core::board::Board;
use catan_core::cards::*;
use catan_core::legal::LegalActions;
use catan_core::rules;
use catan_core::state::{GameState, N_PLAYERS, NO_HOLDER, Phase};

/// Where `seat` sits as seen from `me`: 0 is `me`, 1 plays next, and so on.
#[inline]
pub const fn relative_seat(me: u8, seat: u8) -> u8 {
    (seat + N_PLAYERS as u8 - me) % N_PLAYERS as u8
}

/// Inverse of [`relative_seat`].
#[inline]
pub const fn absolute_seat(me: u8, rel: u8) -> u8 {
    (me + rel) % N_PLAYERS as u8
}

pub(crate) const N_OPPONENTS: usize = N_PLAYERS - 1;

/// The absolute seats of `me`'s opponents, in egocentric order.
pub(crate) fn opponents(me: u8) -> [usize; N_OPPONENTS] {
    std::array::from_fn(|i| absolute_seat(me, i as u8 + 1) as usize)
}

/// What everybody can see about one seat.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SeatView {
    pub roads: u128,
    pub settlements: u64,
    pub cities: u64,
    pub road_ends: u64,
    pub devs_played: [u8; N_DEV_KINDS],
    pub hand_size: u8,
    /// Development cards held and not yet played, of any kind.
    pub dev_count: u8,
    /// Victory points **without** hidden victory-point cards.
    pub public_vps: u8,
    pub knights: u8,
    pub longest_road: u8,
    pub ports: u8,
}

/// Everything one seat can see, in egocentric order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ObserverView {
    /// The observer's absolute seat. Every other seat index in this struct is
    /// relative to it.
    pub seat: u8,
    /// `seats[0]` is the observer.
    pub seats: [SeatView; N_PLAYERS],

    // The observer's own cards.
    pub hand: [u8; N_RESOURCES],
    pub devs: [u8; N_DEV_KINDS],
    /// All zero unless it is the observer's turn: what somebody else bought is
    /// not the observer's to know.
    pub bought_this_turn: [u8; N_DEV_KINDS],
    /// Victory points including the observer's own victory-point cards.
    pub vps: u8,

    // The table.
    pub bank: [u8; N_RESOURCES],
    /// How many development cards are left, not which.
    pub dev_deck_size: u8,
    pub occupied: u64,
    pub blocked: u64,
    pub robber: u8,
    pub turn: u16,
    /// Relative seat that must act.
    pub current: u8,
    /// Relative seat whose turn it is.
    pub turn_owner: u8,
    pub discard_owed: u8,
    pub phase: Phase,
    /// Relative seat, or [`NO_HOLDER`].
    pub largest_army: u8,
    /// Relative seat, or [`NO_HOLDER`].
    pub longest_road_holder: u8,
    pub turn_flags: u8,
}

impl ObserverView {
    /// What `seat` sees of `s`.
    pub fn of(s: &GameState, seat: u8) -> ObserverView {
        assert!((seat as usize) < N_PLAYERS, "no such seat: {seat}");
        let rel = |abs: u8| {
            if abs == NO_HOLDER {
                NO_HOLDER
            } else {
                relative_seat(seat, abs)
            }
        };
        let seats = std::array::from_fn(|i| {
            let p = absolute_seat(seat, i as u8) as usize;
            let ps = &s.players[p];
            SeatView {
                roads: ps.roads,
                settlements: ps.settlements,
                cities: ps.cities,
                road_ends: ps.road_ends,
                devs_played: ps.devs_played,
                hand_size: ps.hand_size() as u8,
                dev_count: ps.dev_count() as u8,
                public_vps: s.recompute_vps(p) - ps.devs[VICTORY_POINT as usize],
                knights: ps.knights,
                longest_road: ps.longest_road,
                ports: ps.ports,
            }
        });
        let me = &s.players[seat as usize];
        ObserverView {
            seat,
            seats,
            hand: me.hand,
            devs: me.devs,
            bought_this_turn: if s.owner() == seat {
                s.bought_this_turn
            } else {
                [0; N_DEV_KINDS]
            },
            vps: s.recompute_vps(seat as usize),
            bank: s.bank,
            dev_deck_size: s.dev_deck.iter().sum(),
            occupied: s.occupied,
            blocked: s.blocked,
            robber: s.robber,
            turn: s.turn,
            current: rel(s.current),
            turn_owner: rel(s.owner()),
            discard_owed: s.discard_owed,
            phase: s.phase,
            largest_army: rel(s.largest_army),
            longest_road_holder: rel(s.longest_road_holder),
            turn_flags: s.turn_flags,
        }
    }

    /// Development cards the observer has not seen: the deck and the
    /// opponents' unplayed cards, pooled.
    pub fn unseen_devs(&self) -> [u8; N_DEV_KINDS] {
        std::array::from_fn(|k| {
            let played: u8 = self.seats.iter().map(|s| s.devs_played[k]).sum();
            DEV_DECK_START[k] - played - self.devs[k]
        })
    }

    /// Cards of each resource held by the three opponents together. Exact: it
    /// is what is neither in the bank nor in the observer's hand.
    pub fn opponent_cards(&self) -> [u8; N_RESOURCES] {
        std::array::from_fn(|r| BANK_START[r] - self.bank[r] - self.hand[r])
    }

    /// The observer's legal actions, or the empty set when somebody else is to
    /// act — their options depend on cards the observer cannot see.
    ///
    /// Actions carry **absolute** seats, as the engine expects them.
    pub fn legal_actions(&self, board: &Board) -> LegalActions {
        if self.current != 0 {
            return LegalActions::EMPTY;
        }
        rules::generate(&self.public_state(board))
    }

    /// A state holding what the observer knows and placeholders for the rest:
    /// opponents' cards are all wood and all knights, the right number of each.
    ///
    /// Private on purpose. It is good enough for [`rules::generate`] on the
    /// observer's own turn, which reads nothing about opponents' cards beyond
    /// how many there are, and for nothing else.
    fn public_state(&self, board: &Board) -> GameState {
        let mut s = GameState::new(0, board);
        self.write_public(&mut s);
        for rel in 1..N_PLAYERS {
            let p = &mut s.players[absolute_seat(self.seat, rel as u8) as usize];
            p.hand[WOOD as usize] = self.seats[rel].hand_size;
            p.devs[KNIGHT as usize] = self.seats[rel].dev_count;
        }
        s.dev_deck = [0; N_DEV_KINDS];
        s.dev_deck[KNIGHT as usize] = self.dev_deck_size;
        s
    }

    /// Copy every field the view knows into `s`. Opponents' `hand`, `devs` and
    /// `vps`, the deck, and an opponent's `bought_this_turn` are the caller's to
    /// fill; `rng` is left as `s` had it.
    pub(crate) fn write_public(&self, s: &mut GameState) {
        let abs = |rel: u8| {
            if rel == NO_HOLDER {
                NO_HOLDER
            } else {
                absolute_seat(self.seat, rel)
            }
        };
        for (rel, v) in self.seats.iter().enumerate() {
            let p = &mut s.players[absolute_seat(self.seat, rel as u8) as usize];
            p.roads = v.roads;
            p.settlements = v.settlements;
            p.cities = v.cities;
            p.road_ends = v.road_ends;
            p.devs_played = v.devs_played;
            p.vps = v.public_vps;
            p.knights = v.knights;
            p.longest_road = v.longest_road;
            p.ports = v.ports;
        }
        let me = &mut s.players[self.seat as usize];
        me.hand = self.hand;
        me.devs = self.devs;
        me.vps = self.vps;
        s.bought_this_turn = self.bought_this_turn;
        s.bank = self.bank;
        s.occupied = self.occupied;
        s.blocked = self.blocked;
        s.robber = self.robber;
        s.turn = self.turn;
        s.current = abs(self.current);
        s.discard_owed = self.discard_owed;
        s.phase = self.phase;
        s.largest_army = abs(self.largest_army);
        s.longest_road_holder = abs(self.longest_road_holder);
        s.turn_flags = self.turn_flags;
    }
}
