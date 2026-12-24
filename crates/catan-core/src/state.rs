//! The game state. Everything else in the engine exists to serve two
//! properties of this file:
//!
//! - `GameState` is `Copy`, heap-free, and 304 bytes. Copying one is a few
//!   nanoseconds, which is why there is no undo machinery anywhere in the
//!   crate: search copies at the node and moves on.
//! - Derived facts that would be expensive to recompute (`occupied`,
//!   `blocked`, `road_ends`) are maintained incrementally. All three are
//!   *monotone*: nothing is ever removed from a Catan board, so they cannot
//!   drift.

use crate::cards::*;
use crate::topology::*;

pub const N_PLAYERS: usize = 4;
/// `largest_army` / `longest_road_holder` when nobody holds the card.
pub const NO_HOLDER: u8 = 255;

/// What the acting player must decide next.
///
/// Only thirteen values, and only two setup phases rather than four, because
/// `turn` already encodes which setup round we are in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Phase {
    SetupSettlement = 0,
    SetupRoad = 1,
    /// May also play a knight before rolling.
    Roll = 2,
    /// The only phase where `current` is not the turn owner.
    Discard = 3,
    MoveRobber = 4,
    Steal = 5,
    Main = 6,
    RoadBuilding1 = 7,
    RoadBuilding2 = 8,
    YearOfPlenty1 = 9,
    YearOfPlenty2 = 10,
    Monopoly = 11,
    GameOver = 12,
}

pub const N_PHASES: usize = 13;

/// Short names, indexed by [`Phase::index`]. Kept next to the enum so that
/// reordering the variants and forgetting the names is a diff on one screen
/// rather than a silent mislabel in another crate.
pub const PHASE_NAMES: [&str; N_PHASES] = [
    "setup_settle",
    "setup_road",
    "roll",
    "discard",
    "move_robber",
    "steal",
    "main",
    "road_bld_1",
    "road_bld_2",
    "yop_1",
    "yop_2",
    "monopoly",
    "game_over",
];

impl Phase {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        PHASE_NAMES[self.index()]
    }
}

// `GameOver` is the last variant, so this pins the table to the enum: adding a
// phase without extending N_PHASES and the names breaks the build.
const _: () = assert!(Phase::GameOver.index() + 1 == N_PHASES);

/// Bits in [`GameState::turn_flags`].
pub mod flags {
    /// A development card has already been played this turn.
    pub const DEV_PLAYED: u8 = 1 << 0;
    /// The dice have been rolled this turn (so `Main` cannot roll again).
    pub const ROLLED: u8 = 1 << 1;
}

// The supply of pieces, shared with `SeatView`, which knows the same boards.

#[inline]
pub(crate) fn roads_left(roads: u128) -> u32 {
    MAX_ROADS - roads.count_ones()
}

#[inline]
pub(crate) fn settlements_left(settlements: u64) -> u32 {
    MAX_SETTLEMENTS - settlements.count_ones()
}

#[inline]
pub(crate) fn cities_left(cities: u64) -> u32 {
    MAX_CITIES - cities.count_ones()
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PlayerState {
    /// Edge bitboard, 72 bits.
    pub roads: u128,
    /// Intersection bitboard, 54 bits.
    pub settlements: u64,
    pub cities: u64,
    /// Intersections touched by one of this player's roads.
    ///
    /// Monotone, one OR per road built, and it costs zero bytes: without it
    /// `PlayerState` is 59 bytes and still rounds to 64. It collapses
    /// settlement generation to `road_ends & !blocked`, which is the highest
    /// value-per-byte field in the design.
    pub road_ends: u64,
    pub hand: [u8; N_RESOURCES],
    /// Development cards in hand and playable.
    pub devs: [u8; N_DEV_KINDS],
    /// Development cards already played, kept for the conservation property.
    pub devs_played: [u8; N_DEV_KINDS],
    pub vps: u8,
    pub knights: u8,
    pub longest_road: u8,
    /// Bits 0..=4: a 2:1 port for that resource. Bit 5: a 3:1 generic port.
    pub ports: u8,
}

impl PlayerState {
    pub const EMPTY: PlayerState = PlayerState {
        roads: 0,
        settlements: 0,
        cities: 0,
        road_ends: 0,
        hand: [0; N_RESOURCES],
        devs: [0; N_DEV_KINDS],
        devs_played: [0; N_DEV_KINDS],
        vps: 0,
        knights: 0,
        longest_road: 0,
        ports: 0,
    };

    #[inline]
    pub fn hand_size(&self) -> u32 {
        self.hand.iter().map(|&c| c as u32).sum()
    }

    #[inline]
    pub fn dev_count(&self) -> u32 {
        self.devs.iter().map(|&c| c as u32).sum()
    }

    /// Piece counts are popcounts, not stored fields: zero bytes, one cycle.
    /// Upgrading a settlement to a city returns the settlement to the supply.
    #[inline]
    pub fn roads_left(&self) -> u32 {
        roads_left(self.roads)
    }

    #[inline]
    pub fn settlements_left(&self) -> u32 {
        settlements_left(self.settlements)
    }

    #[inline]
    pub fn cities_left(&self) -> u32 {
        cities_left(self.cities)
    }

    /// Every intersection carrying one of this player's buildings.
    #[inline]
    pub fn buildings(&self) -> u64 {
        self.settlements | self.cities
    }

    #[inline]
    pub fn can_afford(&self, cost: [u8; N_RESOURCES]) -> bool {
        crate::counters::bump(1);
        self.hand[0] >= cost[0]
            && self.hand[1] >= cost[1]
            && self.hand[2] >= cost[2]
            && self.hand[3] >= cost[3]
            && self.hand[4] >= cost[4]
    }

    #[inline]
    pub fn pay(&mut self, cost: [u8; N_RESOURCES]) {
        for (have, owed) in self.hand.iter_mut().zip(cost) {
            debug_assert!(*have >= owed);
            *have -= owed;
        }
    }

    /// Whether this player may give away `rate` cards of `r` for one card back.
    ///
    /// Note that the rates a player holds are **not** an interval: a 2:1 wood
    /// port without a generic port allows 2 and 4 and not 3. Everybody always
    /// holds 4:1.
    ///
    /// Not instrumented — generation goes through [`trade_rates`], and this is
    /// the shared definition behind it, the `apply` assertion and the reference
    /// filter.
    #[inline]
    pub fn holds_rate(&self, r: u8, rate: u8) -> bool {
        match rate {
            4 => true,
            3 => self.ports & crate::board::PORT_BIT_GENERIC != 0,
            2 => self.ports & (1 << r) != 0,
            _ => false,
        }
    }

    /// Every maritime rate this player may pay for `r`, as a mask over
    /// `action::rate_index`.
    #[inline]
    pub fn trade_rates(&self, r: u8) -> u32 {
        crate::counters::bump(1);
        let mut m = 0;
        for i in 0..N_TRADE_RATES {
            if self.holds_rate(r, crate::action::rate_of_index(i as u8)) {
                m |= 1 << i;
            }
        }
        m
    }

    /// The cheapest rate for giving away `r`: 2 with the matching 2:1 port,
    /// else 3 with a generic port, else 4.
    ///
    /// The best rate is not the only legal one — see [`trade_rates`]. This is
    /// kept for evaluation and reporting, not for generation.
    ///
    /// **Not instrumented**, unlike [`trade_rates`]. A check is a predicate
    /// `generate` evaluates, and this one is no longer on that path; counting it
    /// would put checks in the ratio that no generated position paid for.
    #[inline]
    pub fn trade_rate(&self, r: u8) -> u8 {
        if self.ports & (1 << r) != 0 {
            2
        } else if self.ports & crate::board::PORT_BIT_GENERIC != 0 {
            3
        } else {
            4
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct GameState {
    pub players: [PlayerState; N_PLAYERS],
    /// Union of every settlement and city. Monotone.
    pub occupied: u64,
    /// `occupied` plus every neighbour of an occupied intersection — the
    /// distance rule, precomputed. Monotone.
    pub blocked: u64,
    /// Private, with no accessor. It is inside the state so that any game is
    /// replayable from its seed, but a search policy handed a `&GameState`
    /// must not be able to read the next dice roll out of it.
    rng: u64,
    pub turn: u16,
    pub bank: [u8; N_RESOURCES],
    pub dev_deck: [u8; N_DEV_KINDS],
    /// Development cards bought this turn, which cannot be played until the
    /// next one. Only the turn owner can buy or play, so one shared array
    /// suffices: five bytes instead of twenty.
    pub bought_this_turn: [u8; N_DEV_KINDS],
    pub robber: u8,
    /// The player who must act. Equal to `turn_owner(turn)` in every phase
    /// except [`Phase::Discard`].
    pub current: u8,
    /// Cards `current` still has to give up. Non-zero exactly in
    /// [`Phase::Discard`].
    ///
    /// A counter is unavoidable once the player picks the cards one at a time:
    /// "how many are due" stops being a function of the hand. A hand of nine
    /// owes four, and after one card is gone `floor(8 / 2)` is still four, so
    /// re-deriving it would take five.
    ///
    /// One byte, not four. Only one player discards at a time, and nothing
    /// moves another player's hand between the roll and their turn to discard,
    /// so each seat's count is exact when it is computed on entry. It also
    /// costs nothing: `GameState` had exactly one byte of tail padding.
    pub discard_owed: u8,
    pub phase: Phase,
    pub largest_army: u8,
    pub longest_road_holder: u8,
    pub turn_flags: u8,
}

// ---------------------------------------------------------------------------
// M0 gate. These are compile errors, not test failures.
// ---------------------------------------------------------------------------
const _: () = {
    assert!(size_of::<PlayerState>() == 64);
    assert!(size_of::<GameState>() == 304);
    assert!(size_of::<GameState>() <= 320);
    assert!(align_of::<GameState>() == 16);
};

const fn assert_copy<T: Copy + Send + Sync>() {}
const _: () = assert_copy::<GameState>();
const _: () = assert_copy::<PlayerState>();

/// Whose turn it is, derived from `turn` and never stored.
///
/// Turns 0..3 are the first setup round in seat order, 4..7 the second in
/// reverse (snake), and everything after that is plain seat order. Catan never
/// skips or reorders turns, so this is exact.
#[inline]
pub const fn turn_owner(turn: u16) -> u8 {
    if turn < 4 {
        turn as u8
    } else if turn < 8 {
        (7 - turn) as u8
    } else {
        ((turn - 8) & 3) as u8
    }
}

/// Turns 0..7 are the initial placement.
pub const SETUP_TURNS: u16 = 8;

impl GameState {
    pub fn new(seed: u64, board: &crate::board::Board) -> GameState {
        GameState {
            players: [PlayerState::EMPTY; N_PLAYERS],
            occupied: 0,
            blocked: 0,
            rng: crate::rng::seed_state(seed),
            turn: 0,
            bank: BANK_START,
            dev_deck: DEV_DECK_START,
            bought_this_turn: [0; N_DEV_KINDS],
            robber: board.desert,
            current: 0,
            discard_owed: 0,
            phase: Phase::SetupSettlement,
            largest_army: NO_HOLDER,
            longest_road_holder: NO_HOLDER,
            turn_flags: 0,
        }
    }

    #[inline]
    pub fn owner(&self) -> u8 {
        turn_owner(self.turn)
    }

    #[inline]
    pub fn is_setup(&self) -> bool {
        self.turn < SETUP_TURNS
    }

    #[inline]
    pub fn me(&self) -> &PlayerState {
        &self.players[self.current as usize]
    }

    #[inline]
    pub fn me_mut(&mut self) -> &mut PlayerState {
        &mut self.players[self.current as usize]
    }

    /// Every road on the board, regardless of owner.
    #[inline]
    pub fn all_roads(&self) -> u128 {
        self.players[0].roads
            | self.players[1].roads
            | self.players[2].roads
            | self.players[3].roads
    }

    /// The state's generator, reachable only inside the crate.
    ///
    /// It has to live in the state so a game replays exactly from its seed, but
    /// a search policy handed a `&GameState` must have no way to read the next
    /// roll out of it — that would show up at M4 as inexplicably strong play.
    #[inline]
    pub(crate) fn rng_mut(&mut self) -> &mut u64 {
        &mut self.rng
    }

    #[inline]
    pub(crate) fn roll_dice(&mut self) -> u8 {
        crate::rng::roll_2d6(&mut self.rng)
    }

    /// Draw a development card, or `None` if the deck is empty.
    #[inline]
    pub(crate) fn draw_dev(&mut self) -> Option<u8> {
        crate::rng::draw_weighted(&mut self.rng, &mut self.dev_deck)
    }

    /// Recompute `occupied` and `blocked` from scratch. Used by the property
    /// test that checks the incremental versions have not drifted.
    pub fn recompute_occupancy(&self) -> (u64, u64) {
        let mut occ = 0u64;
        for p in &self.players {
            occ |= p.buildings();
        }
        let mut blocked = occ;
        let mut m = occ;
        while m != 0 {
            let v = m.trailing_zeros();
            m &= m - 1;
            blocked |= NEIGHBOR_MASK[v as usize];
        }
        (occ, blocked)
    }

    /// Total victory points, recomputed from components rather than tracked as
    /// six separate deltas: four adds, and much harder to get wrong.
    pub fn recompute_vps(&self, p: usize) -> u8 {
        let ps = &self.players[p];
        // A victory-point card is never *played*, so it is only ever in `devs`
        // — `devs_played[VICTORY_POINT]` is structurally zero and adding it
        // would be a term that can never contribute.
        debug_assert_eq!(ps.devs_played[VICTORY_POINT as usize], 0);
        let mut vps = ps.settlements.count_ones() as u8 + 2 * ps.cities.count_ones() as u8;
        vps += ps.devs[VICTORY_POINT as usize];
        if self.largest_army == p as u8 {
            vps += 2;
        }
        if self.longest_road_holder == p as u8 {
            vps += 2;
        }
        vps
    }

    /// A cheap order-sensitive hash of the whole state, for determinism tests.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x1000_0000_01b3);
        };
        for p in &self.players {
            mix(p.roads as u64);
            mix((p.roads >> 64) as u64);
            mix(p.settlements);
            mix(p.cities);
            mix(p.road_ends);
            mix(u64::from_le_bytes([
                p.hand[0],
                p.hand[1],
                p.hand[2],
                p.hand[3],
                p.hand[4],
                p.vps,
                p.knights,
                p.longest_road,
            ]));
            mix(u64::from_le_bytes([
                p.devs[0], p.devs[1], p.devs[2], p.devs[3], p.devs[4], p.ports, 0, 0,
            ]));
            mix(u64::from_le_bytes([
                p.devs_played[0],
                p.devs_played[1],
                p.devs_played[2],
                p.devs_played[3],
                p.devs_played[4],
                0,
                0,
                0,
            ]));
        }
        mix(self.occupied);
        mix(self.blocked);
        mix(self.rng);
        mix(u64::from_le_bytes([
            self.bank[0],
            self.bank[1],
            self.bank[2],
            self.bank[3],
            self.bank[4],
            self.robber,
            self.current,
            self.phase as u8,
        ]));
        mix(u64::from_le_bytes([
            self.dev_deck[0],
            self.dev_deck[1],
            self.dev_deck[2],
            self.dev_deck[3],
            self.dev_deck[4],
            self.largest_army,
            self.longest_road_holder,
            self.turn_flags,
        ]));
        mix(((self.discard_owed as u64) << 16) | self.turn as u64);
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The M0 size gate is not a test: the `const _` block above makes it a
    // compile error, so a runtime assertion here could never fire.

    #[test]
    fn turn_order_is_a_snake_through_setup_then_plain() {
        let seats: Vec<u8> = (0..16).map(turn_owner).collect();
        assert_eq!(
            seats,
            vec![0, 1, 2, 3, 3, 2, 1, 0, 0, 1, 2, 3, 0, 1, 2, 3],
            "setup runs 0,1,2,3 then 3,2,1,0, then plain seat order"
        );
    }

    #[test]
    fn piece_counts_are_popcounts() {
        let mut p = PlayerState::EMPTY;
        assert_eq!(p.roads_left(), 15);
        assert_eq!(p.settlements_left(), 5);
        assert_eq!(p.cities_left(), 4);
        p.roads = 0b1011;
        assert_eq!(p.roads_left(), 12);
        p.settlements = 0b11;
        p.cities = 0b100;
        assert_eq!(p.settlements_left(), 3);
        assert_eq!(p.cities_left(), 3);
        assert_eq!(p.buildings(), 0b111);
    }

    #[test]
    fn trade_rate_prefers_the_specific_port() {
        let mut p = PlayerState::EMPTY;
        assert_eq!(p.trade_rate(WOOD), 4);
        p.ports |= crate::board::PORT_BIT_GENERIC;
        assert_eq!(p.trade_rate(WOOD), 3);
        assert_eq!(p.trade_rate(ORE), 3);
        p.ports |= 1 << WOOD;
        assert_eq!(p.trade_rate(WOOD), 2, "2:1 must beat the generic 3:1");
        assert_eq!(p.trade_rate(ORE), 3);
    }

    #[test]
    fn a_new_game_starts_with_the_robber_on_the_desert() {
        let b = crate::board::Board::standard();
        let s = GameState::new(1, &b);
        assert_eq!(s.robber, b.desert);
        assert_eq!(s.phase, Phase::SetupSettlement);
        assert_eq!(s.bank, BANK_START);
        assert_eq!(s.dev_deck, DEV_DECK_START);
        assert_eq!(s.largest_army, NO_HOLDER);
        assert_eq!(s.owner(), 0);
        assert!(s.is_setup());
        for p in 0..N_PLAYERS {
            assert_eq!(s.recompute_vps(p), 0);
        }
    }

    #[test]
    fn different_seeds_give_different_fingerprints() {
        let b = crate::board::Board::standard();
        assert_ne!(
            GameState::new(1, &b).fingerprint(),
            GameState::new(2, &b).fingerprint()
        );
        assert_eq!(
            GameState::new(7, &b).fingerprint(),
            GameState::new(7, &b).fingerprint()
        );
    }
}
