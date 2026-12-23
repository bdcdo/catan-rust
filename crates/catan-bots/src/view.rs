//! What one seat is allowed to know, and how to guess the rest.
//!
//! This is the only module that holds a reference to the real `GameState`. The
//! reference is private, so a bot or evaluator cannot read a rival's hand by
//! accident: there is no accessor for it.
//!
//! Three kinds of information (issue #20):
//!
//! - **public**: buildings, roads, bank, robber, card counts, played cards;
//! - **derivable**: what counting the public record gives, e.g. how many of each
//!   resource all rivals hold *together* ([`PlayerView::unseen_resources`]);
//! - **hidden**: which rival holds which card, and the order of the dice.

use catan_core::cards::*;
use catan_core::rng::below;
use catan_core::{Board, GameState, N_PLAYERS, Phase};

/// The part of a player everybody at the table can see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicPlayer {
    pub roads: u128,
    pub settlements: u64,
    pub cities: u64,
    pub road_ends: u64,
    pub ports: u8,
    pub knights: u8,
    pub longest_road: u8,
    pub devs_played: [u8; N_DEV_KINDS],
    /// Buildings plus the two award cards. Victory-point cards are not in it.
    pub public_vps: u8,
    pub hand_size: u32,
    pub dev_count: u32,
}

/// One seat's view of a game.
#[derive(Clone, Copy)]
pub struct PlayerView<'a> {
    state: &'a GameState,
    seat: u8,
}

impl<'a> PlayerView<'a> {
    pub fn new(state: &'a GameState, seat: u8) -> PlayerView<'a> {
        assert!((seat as usize) < N_PLAYERS, "no seat {seat}");
        PlayerView { state, seat }
    }

    /// The seat whose knowledge this is.
    pub fn seat(&self) -> u8 {
        self.seat
    }

    pub fn current(&self) -> u8 {
        self.state.current
    }

    pub fn owner(&self) -> u8 {
        self.state.owner()
    }

    pub fn phase(&self) -> Phase {
        self.state.phase
    }

    pub fn turn(&self) -> u16 {
        self.state.turn
    }

    pub fn robber(&self) -> u8 {
        self.state.robber
    }

    pub fn bank(&self) -> [u8; N_RESOURCES] {
        self.state.bank
    }

    pub fn occupied(&self) -> u64 {
        self.state.occupied
    }

    pub fn blocked(&self) -> u64 {
        self.state.blocked
    }

    /// The winner, once the game is over.
    pub fn winner(&self) -> Option<u8> {
        catan_core::rules::victory::winner(self.state)
    }

    pub fn player(&self, p: usize) -> PublicPlayer {
        let ps = &self.state.players[p];
        let mut public_vps = (ps.settlements.count_ones() + 2 * ps.cities.count_ones()) as u8;
        if self.state.largest_army == p as u8 {
            public_vps += 2;
        }
        if self.state.longest_road_holder == p as u8 {
            public_vps += 2;
        }
        PublicPlayer {
            roads: ps.roads,
            settlements: ps.settlements,
            cities: ps.cities,
            road_ends: ps.road_ends,
            ports: ps.ports,
            knights: ps.knights,
            longest_road: ps.longest_road,
            devs_played: ps.devs_played,
            public_vps,
            hand_size: ps.hand_size(),
            dev_count: ps.dev_count(),
        }
    }

    /// The viewer's own resource cards.
    pub fn hand(&self) -> [u8; N_RESOURCES] {
        self.state.players[self.seat as usize].hand
    }

    /// The viewer's own unplayed development cards.
    pub fn devs(&self) -> [u8; N_DEV_KINDS] {
        self.state.players[self.seat as usize].devs
    }

    /// Cards left in the development deck. Their identities are hidden.
    pub fn dev_deck_size(&self) -> u32 {
        self.state.dev_deck.iter().map(|&c| c as u32).sum()
    }

    /// Resources held by all rivals together: whatever is neither in the bank
    /// nor in the viewer's hand.
    pub fn unseen_resources(&self) -> [u8; N_RESOURCES] {
        let hand = self.hand();
        std::array::from_fn(|r| BANK_START[r] - self.state.bank[r] - hand[r])
    }

    /// Development cards the viewer has not seen: the deck plus rivals' hands.
    pub fn unseen_devs(&self) -> [u8; N_DEV_KINDS] {
        let own = self.devs();
        std::array::from_fn(|k| {
            let played: u8 = self.state.players.iter().map(|p| p.devs_played[k]).sum();
            DEV_DECK_START[k] - played - own[k]
        })
    }

    /// A full state consistent with this view and with the guess `hidden`,
    /// whose dice and draws come from `seed`.
    ///
    /// Panics if `hidden` contradicts the view's card counts.
    ///
    /// Built field by field on a fresh `GameState` rather than copied from the
    /// real one, which would carry its generator — and with it the next roll.
    pub fn world(&self, board: &Board, hidden: &Hidden, seed: u64) -> GameState {
        let real = self.state;
        assert_eq!(hidden.hands[self.seat as usize], self.hand(), "own hand");
        assert_eq!(hidden.devs[self.seat as usize], self.devs(), "own devs");
        let unseen = self.unseen_resources();
        for (r, &expected) in unseen.iter().enumerate() {
            let dealt: u8 = (0..N_PLAYERS)
                .filter(|&p| p != self.seat as usize)
                .map(|p| hidden.hands[p][r])
                .sum();
            assert_eq!(dealt, expected, "resource {r} dealt to rivals");
        }
        let mut s = GameState::new(seed, board);
        s.occupied = real.occupied;
        s.blocked = real.blocked;
        s.turn = real.turn;
        s.bank = real.bank;
        s.robber = real.robber;
        s.current = real.current;
        s.discard_owed = real.discard_owed;
        s.phase = real.phase;
        s.largest_army = real.largest_army;
        s.longest_road_holder = real.longest_road_holder;
        s.turn_flags = real.turn_flags;
        s.dev_deck = hidden.dev_deck;
        s.bought_this_turn = hidden.bought_this_turn;
        for p in 0..N_PLAYERS {
            let public = self.player(p);
            let out = &mut s.players[p];
            out.roads = public.roads;
            out.settlements = public.settlements;
            out.cities = public.cities;
            out.road_ends = public.road_ends;
            out.ports = public.ports;
            out.knights = public.knights;
            out.longest_road = public.longest_road;
            out.devs_played = public.devs_played;
            out.hand = hidden.hands[p];
            out.devs = hidden.devs[p];
            assert_eq!(out.hand_size(), public.hand_size, "seat {p} hand size");
            assert_eq!(out.dev_count(), public.dev_count, "seat {p} dev count");
            s.players[p].vps = s.recompute_vps(p);
        }
        s
    }
}

/// A guess at everything the viewer cannot see. The viewer's own entries must
/// be their real cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hidden {
    pub hands: [[u8; N_RESOURCES]; N_PLAYERS],
    pub devs: [[u8; N_DEV_KINDS]; N_PLAYERS],
    pub dev_deck: [u8; N_DEV_KINDS],
    pub bought_this_turn: [u8; N_DEV_KINDS],
}

/// The plug for a belief model: propose the hidden cards.
///
/// It receives only the view, so an implementation cannot peek either.
pub trait Determinizer {
    fn sample(&mut self, view: &PlayerView<'_>, rng: &mut u64) -> Hidden;
}

/// Deals the unseen cards uniformly at random, respecting every public count.
#[derive(Clone, Copy, Debug, Default)]
pub struct UniformDeterminizer;

impl Determinizer for UniformDeterminizer {
    fn sample(&mut self, view: &PlayerView<'_>, rng: &mut u64) -> Hidden {
        let me = view.seat() as usize;
        let mut hands = [[0u8; N_RESOURCES]; N_PLAYERS];
        let mut devs = [[0u8; N_DEV_KINDS]; N_PLAYERS];
        hands[me] = view.hand();
        devs[me] = view.devs();

        let mut cards = view.unseen_resources();
        let mut deck = view.unseen_devs();
        for p in (0..N_PLAYERS).filter(|&p| p != me) {
            let public = view.player(p);
            for _ in 0..public.hand_size {
                let r = catan_core::rng::draw_weighted(rng, &mut cards)
                    .expect("fewer unseen resources than rivals hold");
                hands[p][r as usize] += 1;
            }
            for _ in 0..public.dev_count {
                let k = catan_core::rng::draw_weighted(rng, &mut deck)
                    .expect("fewer unseen development cards than rivals hold");
                devs[p][k as usize] += 1;
            }
        }
        remove_impossible_win(view, &mut devs, &mut deck);

        Hidden {
            hands,
            devs,
            dev_deck: deck,
            bought_this_turn: sample_bought(view, &devs, rng),
        }
    }
}

/// The turn owner cannot already be on ten points: the game would be over. Trade
/// the victory-point cards they were dealt for cards from the deck or, once that
/// has none left to give, from another rival.
fn remove_impossible_win(
    view: &PlayerView<'_>,
    devs: &mut [[u8; N_DEV_KINDS]; N_PLAYERS],
    deck: &mut [u8; N_DEV_KINDS],
) {
    let owner = view.owner() as usize;
    let me = view.seat() as usize;
    if owner == me || view.winner().is_some() {
        return;
    }
    let vp = VICTORY_POINT as usize;
    let other_than_vp =
        |cards: &[u8; N_DEV_KINDS]| (0..N_DEV_KINDS).find(|&k| k != vp && cards[k] > 0);
    while view.player(owner).public_vps + devs[owner][vp] >= WINNING_VPS && devs[owner][vp] > 0 {
        if let Some(k) = other_than_vp(deck) {
            deck[k] -= 1;
            deck[vp] += 1;
            devs[owner][k] += 1;
        } else if let Some((p, k)) = (0..N_PLAYERS)
            .filter(|&p| p != owner && p != me)
            .find_map(|p| other_than_vp(&devs[p]).map(|k| (p, k)))
        {
            devs[p][k] -= 1;
            devs[p][vp] += 1;
            devs[owner][k] += 1;
        } else {
            break;
        }
        devs[owner][vp] -= 1;
    }
}

/// Which of the turn owner's cards were bought this turn.
///
/// Exact when the viewer is the owner. Otherwise only the number is public, so
/// the kinds are drawn from the owner's sampled cards.
fn sample_bought(
    view: &PlayerView<'_>,
    devs: &[[u8; N_DEV_KINDS]; N_PLAYERS],
    rng: &mut u64,
) -> [u8; N_DEV_KINDS] {
    let owner = view.owner() as usize;
    let bought = view.state.bought_this_turn;
    if owner == view.seat() as usize {
        return bought;
    }
    let mut pool = devs[owner];
    let mut out = [0u8; N_DEV_KINDS];
    for _ in 0..bought.iter().map(|&c| c as u32).sum() {
        let total: u32 = pool.iter().map(|&c| c as u32).sum();
        let mut pick = below(rng, total);
        let mut k = 0;
        while pick >= pool[k] as u32 {
            pick -= pool[k] as u32;
            k += 1;
        }
        pool[k] -= 1;
        out[k] += 1;
    }
    out
}
