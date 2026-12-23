//! Compact action encoding.
//!
//! `Action` is a `u16` split on a byte boundary rather than bit-packed. Both
//! accessors are a single instruction, and `0x0217` read in a debugger is
//! immediately "kind 2 (road), edge 23". Bit-packing would buy nothing:
//! `Action` never appears inside `GameState`.

use crate::cards::{N_RESOURCES, N_TRADE_RATES};
use crate::state::Phase;
use crate::topology::{N_EDGES, N_HEXES, N_INTERSECTIONS};

pub const K_BUILD_SETTLEMENT: u8 = 0;
pub const K_BUILD_CITY: u8 = 1;
pub const K_BUILD_ROAD: u8 = 2;
pub const K_MOVE_ROBBER: u8 = 3;
/// `arg` is `rate_index(rate) * 25 + give * 5 + get`, where `rate` is how many
/// cards are given away. The diagonal (`give == get`) is never legal.
///
/// The rate is part of the action because the player picks it: holding a 3:1
/// port does not make the 4:1 trade illegal, and it is not even dominated —
/// see [`crate::cards::TRADE_RATES`].
pub const K_MARITIME_TRADE: u8 = 4;
pub const K_ROLL: u8 = 5;
pub const K_END_TURN: u8 = 6;
pub const K_BUY_DEV: u8 = 7;
pub const K_PLAY_KNIGHT: u8 = 8;
pub const K_PLAY_ROAD_BUILDING: u8 = 9;
pub const K_PLAY_YEAR_OF_PLENTY: u8 = 10;
pub const K_PLAY_MONOPOLY: u8 = 11;
/// Give up one card. `arg` is the resource.
///
/// One action per card rather than one action per discard: the rules give the
/// choice to the player, and a single opaque `K_DISCARD` gave it to the engine.
/// `GameState::discard_owed` carries how many are still due.
pub const K_DISCARD: u8 = 12;
/// Year of Plenty pick, or Monopoly pick. `arg` is the resource.
pub const K_CHOOSE_RESOURCE: u8 = 13;
pub const K_STEAL_FROM: u8 = 14;
/// Road Building or Year of Plenty with nothing legal to place or take.
pub const K_SKIP: u8 = 15;

pub const N_KINDS: usize = 16;

pub const KIND_NAMES: [&str; N_KINDS] = [
    "settlement",
    "city",
    "road",
    "robber",
    "trade",
    "roll",
    "end_turn",
    "buy_dev",
    "knight",
    "road_building",
    "year_of_plenty",
    "monopoly",
    "discard",
    "choose",
    "steal",
    "skip",
];

/// How many distinct `arg` values each kind admits.
pub const KIND_ARITY: [usize; N_KINDS] = [
    N_INTERSECTIONS,
    N_INTERSECTIONS,
    N_EDGES,
    N_HEXES,
    N_TRADE_RATES * N_RESOURCES * N_RESOURCES,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    N_RESOURCES,
    N_RESOURCES,
    crate::state::N_PLAYERS,
    1,
];

/// Upper bound on the action space, and the width of the one-hot vector the
/// PyO3 layer will expose at M5.
pub const ACTION_SPACE: usize = {
    let mut n = 0;
    let mut k = 0;
    while k < N_KINDS {
        n += KIND_ARITY[k];
        k += 1;
    }
    n
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Action(pub u16);

impl Action {
    #[inline]
    pub const fn new(kind: u8, arg: u8) -> Action {
        Action(((kind as u16) << 8) | arg as u16)
    }

    #[inline]
    pub const fn kind(self) -> u8 {
        (self.0 >> 8) as u8
    }

    #[inline]
    pub const fn arg(self) -> u8 {
        self.0 as u8
    }

    /// Decompose a maritime trade into `(rate, give, get)`, where `rate` is how
    /// many cards are given away.
    #[inline]
    pub const fn trade_triple(self) -> (u8, u8, u8) {
        let arg = self.arg();
        let pair = arg % 25;
        (rate_of_index(arg / 25), pair / 5, pair % 5)
    }

    #[inline]
    pub const fn trade(rate: u8, give: u8, get: u8) -> Action {
        Action::new(K_MARITIME_TRADE, rate_index(rate) * 25 + give * 5 + get)
    }
}

/// Position of `rate` in [`crate::cards::TRADE_RATES`].
///
/// The table is `[4, 3, 2]`, so this is one subtraction rather than a lookup —
/// pinned by the `const _` below, which fails the build if the table is
/// reordered or extended without revisiting this.
#[inline]
pub const fn rate_index(rate: u8) -> u8 {
    debug_assert!(matches!(rate, 2..=4));
    4 - rate
}

/// Inverse of [`rate_index`].
#[inline]
pub const fn rate_of_index(i: u8) -> u8 {
    debug_assert!(i < N_TRADE_RATES as u8);
    4 - i
}

impl core::fmt::Debug for Action {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let k = self.kind() as usize;
        let name = KIND_NAMES.get(k).copied().unwrap_or("?");
        if KIND_ARITY.get(k).copied().unwrap_or(1) == 1 {
            write!(f, "{name}")
        } else if self.kind() == K_MARITIME_TRADE {
            let (rate, give, get) = self.trade_triple();
            write!(
                f,
                "trade({rate}:1 {}->{})",
                crate::cards::RESOURCE_NAMES[give as usize],
                crate::cards::RESOURCE_NAMES[get as usize]
            )
        } else {
            write!(f, "{name}({})", self.arg())
        }
    }
}

/// Which action kinds may appear in each phase, as a bitmask over kinds.
///
/// Used by a property test: every generated action must be legal *for its
/// phase*, which catches a whole class of dispatch mistakes before they turn
/// into rules bugs.
pub const PHASE_KINDS: [u32; crate::state::N_PHASES] = {
    const fn bit(k: u8) -> u32 {
        1u32 << k
    }
    let mut t = [0u32; crate::state::N_PHASES];
    t[Phase::SetupSettlement as usize] = bit(K_BUILD_SETTLEMENT);
    t[Phase::SetupRoad as usize] = bit(K_BUILD_ROAD);
    // Any development card may be played before the dice, not just the knight.
    t[Phase::Roll as usize] = bit(K_ROLL)
        | bit(K_PLAY_KNIGHT)
        | bit(K_PLAY_ROAD_BUILDING)
        | bit(K_PLAY_YEAR_OF_PLENTY)
        | bit(K_PLAY_MONOPOLY);
    t[Phase::Discard as usize] = bit(K_DISCARD);
    t[Phase::MoveRobber as usize] = bit(K_MOVE_ROBBER);
    // No `K_SKIP`: with no target to steal from, `apply` leaves `MoveRobber`
    // for `Main` or `Roll` directly, so `Steal` is only ever entered when at
    // least one target exists.
    t[Phase::Steal as usize] = bit(K_STEAL_FROM);
    t[Phase::Main as usize] = bit(K_BUILD_SETTLEMENT)
        | bit(K_BUILD_CITY)
        | bit(K_BUILD_ROAD)
        | bit(K_MARITIME_TRADE)
        | bit(K_END_TURN)
        | bit(K_BUY_DEV)
        | bit(K_PLAY_KNIGHT)
        | bit(K_PLAY_ROAD_BUILDING)
        | bit(K_PLAY_YEAR_OF_PLENTY)
        | bit(K_PLAY_MONOPOLY);
    t[Phase::RoadBuilding1 as usize] = bit(K_BUILD_ROAD) | bit(K_SKIP);
    t[Phase::RoadBuilding2 as usize] = bit(K_BUILD_ROAD) | bit(K_SKIP);
    t[Phase::YearOfPlenty1 as usize] = bit(K_CHOOSE_RESOURCE) | bit(K_SKIP);
    t[Phase::YearOfPlenty2 as usize] = bit(K_CHOOSE_RESOURCE) | bit(K_SKIP);
    t[Phase::Monopoly as usize] = bit(K_CHOOSE_RESOURCE);
    t[Phase::GameOver as usize] = 0;
    t
};

const _: () = {
    assert!(size_of::<Action>() == 2);
    // 54 settlements + 54 cities + 72 roads + 19 robber hexes + 75 trades
    // (3 rates x 25 pairs) + 5 discards + 5 resource picks + 4 steal targets
    // + 7 singleton kinds + skip = 296. Fifteen of the trades are the
    // give == get diagonal and are never legal, so 281 are actually reachable.
    //
    // This width is what the PyO3 one-hot at M5 will be, and nothing is built
    // on it yet. It last changed here, when maritime trade stopped emitting
    // only the best rate and discard became a per-card choice.
    assert!(ACTION_SPACE == 296);
    // `rate_index` is arithmetic rather than a search of TRADE_RATES. If the
    // table is ever reordered, this is what says so.
    let mut i = 0;
    while i < N_TRADE_RATES {
        assert!(rate_index(crate::cards::TRADE_RATES[i]) as usize == i);
        assert!(rate_of_index(i as u8) == crate::cards::TRADE_RATES[i]);
        i += 1;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_over_the_whole_space() {
        for kind in 0..N_KINDS as u8 {
            for arg in 0..KIND_ARITY[kind as usize] as u8 {
                let a = Action::new(kind, arg);
                assert_eq!(a.kind(), kind);
                assert_eq!(a.arg(), arg);
            }
        }
    }

    #[test]
    fn trade_triples_round_trip() {
        let mut seen = std::collections::HashSet::new();
        for &rate in crate::cards::TRADE_RATES.iter() {
            for give in 0..N_RESOURCES as u8 {
                for get in 0..N_RESOURCES as u8 {
                    let a = Action::trade(rate, give, get);
                    assert_eq!(a.kind(), K_MARITIME_TRADE);
                    assert_eq!(a.trade_triple(), (rate, give, get));
                    assert!(
                        (a.arg() as usize) < KIND_ARITY[K_MARITIME_TRADE as usize],
                        "{a:?} encodes outside the kind's arity"
                    );
                    // The three rates must not alias: the whole point of the
                    // widening is that trading 4 wood is a different action
                    // from trading 3 wood for the same card.
                    assert!(seen.insert(a), "{a:?} collides with another trade");
                }
            }
        }
        assert_eq!(seen.len(), KIND_ARITY[K_MARITIME_TRADE as usize]);
    }

    #[test]
    fn distinct_kind_arg_pairs_are_distinct_actions() {
        let mut seen = std::collections::HashSet::new();
        for kind in 0..N_KINDS as u8 {
            for arg in 0..KIND_ARITY[kind as usize] as u8 {
                assert!(seen.insert(Action::new(kind, arg)), "collision");
            }
        }
        assert_eq!(seen.len(), ACTION_SPACE);
    }

    #[test]
    fn game_over_admits_no_actions() {
        assert_eq!(PHASE_KINDS[Phase::GameOver as usize], 0);
        for (p, &kinds) in PHASE_KINDS.iter().enumerate() {
            if p != Phase::GameOver as usize {
                assert_ne!(kinds, 0, "phase {p} must admit some action kind");
            }
        }
    }
}
