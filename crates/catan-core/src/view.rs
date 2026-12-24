//! [`PlayerView`]: what one seat may see, and all that a
//! [`Policy`](crate::policy::Policy) is handed.
//!
//! The information in a game of Catan splits three ways:
//!
//! - **Public**: the board, the bank, hand sizes, how many development cards
//!   each seat holds, the cards already played, public victory points, and how
//!   many cards are left in the deck.
//! - **Derivable**: what the public event log implies about an opponent's hand.
//!   Counting cards is playing well, not cheating. `catan-obs` does it, from
//!   the events of [`apply_observed`](crate::event::apply_observed).
//! - **Hidden**: which cards an opponent holds, what is left in the development
//!   deck, and the dice still to be rolled.
//!
//! A [`PlayerView`] borrows the state and answers for the public part and the
//! seat's own cards. It copies nothing and costs what a `&GameState` costs. The
//! rules, the replay harness and the invariant checks are the referee, and keep
//! the whole state.
//!
//! A policy reads its view like this:
//!
//! ```
//! use catan_core::{Board, LegalActions, PlayerView, policy::Policy};
//!
//! struct Peek;
//! impl Policy for Peek {
//!     fn choose(&mut self, view: PlayerView<'_>, _: &Board, _: &LegalActions, _: u32) -> u32 {
//!         let _ = view.public(1).hand_size;
//!         0
//!     }
//! }
//! ```
//!
//! and the state behind it is out of reach:
//!
//! ```compile_fail
//! use catan_core::{Board, LegalActions, PlayerView, policy::Policy};
//!
//! struct Peek;
//! impl Policy for Peek {
//!     fn choose(&mut self, view: PlayerView<'_>, _: &Board, _: &LegalActions, _: u32) -> u32 {
//!         let _ = view.players[1].hand;
//!         0
//!     }
//! }
//! ```
//!
//! ```compile_fail
//! use catan_core::{Board, LegalActions, PlayerView, policy::Policy};
//!
//! struct Peek;
//! impl Policy for Peek {
//!     fn choose(&mut self, view: PlayerView<'_>, _: &Board, _: &LegalActions, _: u32) -> u32 {
//!         let _ = view.s.players[1].hand;
//!         0
//!     }
//! }
//! ```

use crate::cards::*;
use crate::state::{self, GameState, N_PLAYERS, Phase};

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

impl SeatView {
    #[inline]
    pub fn roads_left(&self) -> u32 {
        state::roads_left(self.roads)
    }

    #[inline]
    pub fn settlements_left(&self) -> u32 {
        state::settlements_left(self.settlements)
    }

    #[inline]
    pub fn cities_left(&self) -> u32 {
        state::cities_left(self.cities)
    }
}

/// The part of a [`GameState`] that `seat` is entitled to.
///
/// Every seat index taken or returned here is absolute, like the ones in an
/// [`Action`](crate::Action).
///
/// It deliberately derives nothing that would compare, hash or print the state
/// behind it: a policy could use `==` against a state of its own making to
/// guess hidden cards one at a time.
#[derive(Clone, Copy)]
pub struct PlayerView<'a> {
    s: &'a GameState,
    seat: u8,
}

impl<'a> PlayerView<'a> {
    /// What `seat` sees of `s`.
    #[inline]
    pub fn new(s: &'a GameState, seat: u8) -> PlayerView<'a> {
        assert!((seat as usize) < N_PLAYERS, "no such seat: {seat}");
        PlayerView { s, seat }
    }

    /// The view of the seat that must act, which is the one a policy gets.
    #[inline]
    pub fn to_act(s: &'a GameState) -> PlayerView<'a> {
        PlayerView::new(s, s.current)
    }

    /// Whose view this is.
    #[inline]
    pub fn seat(&self) -> u8 {
        self.seat
    }

    /// The public side of any seat, the viewer's included.
    #[inline]
    pub fn public(&self, seat: u8) -> SeatView {
        let p = seat as usize;
        let ps = &self.s.players[p];
        SeatView {
            roads: ps.roads,
            settlements: ps.settlements,
            cities: ps.cities,
            road_ends: ps.road_ends,
            devs_played: ps.devs_played,
            hand_size: ps.hand_size() as u8,
            dev_count: ps.dev_count() as u8,
            public_vps: self.s.recompute_vps(p) - ps.devs[VICTORY_POINT as usize],
            knights: ps.knights,
            longest_road: ps.longest_road,
            ports: ps.ports,
        }
    }

    /// The viewer's own resource cards.
    #[inline]
    pub fn hand(&self) -> [u8; N_RESOURCES] {
        self.s.players[self.seat as usize].hand
    }

    /// The viewer's own unplayed development cards.
    #[inline]
    pub fn devs(&self) -> [u8; N_DEV_KINDS] {
        self.s.players[self.seat as usize].devs
    }

    /// The viewer's purchases of this turn. All zero on somebody else's turn:
    /// what another seat bought is not the viewer's to know.
    #[inline]
    pub fn bought_this_turn(&self) -> [u8; N_DEV_KINDS] {
        if self.s.owner() == self.seat {
            self.s.bought_this_turn
        } else {
            [0; N_DEV_KINDS]
        }
    }

    /// The viewer's victory points, its own victory-point cards included.
    #[inline]
    pub fn vps(&self) -> u8 {
        self.s.recompute_vps(self.seat as usize)
    }

    #[inline]
    pub fn bank(&self) -> [u8; N_RESOURCES] {
        self.s.bank
    }

    /// How many development cards are left, not which.
    #[inline]
    pub fn dev_deck_size(&self) -> u8 {
        self.s.dev_deck.iter().sum()
    }

    #[inline]
    pub fn occupied(&self) -> u64 {
        self.s.occupied
    }

    #[inline]
    pub fn blocked(&self) -> u64 {
        self.s.blocked
    }

    #[inline]
    pub fn robber(&self) -> u8 {
        self.s.robber
    }

    #[inline]
    pub fn turn(&self) -> u16 {
        self.s.turn
    }

    /// The seat that must act.
    #[inline]
    pub fn current(&self) -> u8 {
        self.s.current
    }

    /// The seat whose turn it is.
    #[inline]
    pub fn owner(&self) -> u8 {
        self.s.owner()
    }

    #[inline]
    pub fn discard_owed(&self) -> u8 {
        self.s.discard_owed
    }

    #[inline]
    pub fn phase(&self) -> Phase {
        self.s.phase
    }

    /// The holder, or [`NO_HOLDER`](crate::state::NO_HOLDER).
    #[inline]
    pub fn largest_army(&self) -> u8 {
        self.s.largest_army
    }

    /// The holder, or [`NO_HOLDER`](crate::state::NO_HOLDER).
    #[inline]
    pub fn longest_road_holder(&self) -> u8 {
        self.s.longest_road_holder
    }

    #[inline]
    pub fn turn_flags(&self) -> u8 {
        self.s.turn_flags
    }
}
