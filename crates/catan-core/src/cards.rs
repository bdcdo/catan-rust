//! Resource and development-card indices, and the supply each starts with.
//!
//! Both are plain `u8` indices rather than enums: they index `[u8; 5]` arrays
//! on the hot path, and every conversion would be noise.

pub const WOOD: u8 = 0;
pub const BRICK: u8 = 1;
pub const SHEEP: u8 = 2;
pub const WHEAT: u8 = 3;
pub const ORE: u8 = 4;
pub const N_RESOURCES: usize = 5;

/// Marker used in `Board::hex_resource` for the desert, which produces nothing.
pub const DESERT: u8 = 5;

pub const RESOURCE_NAMES: [&str; N_RESOURCES] = ["wood", "brick", "sheep", "wheat", "ore"];

/// 19 of each resource in the bank.
pub const BANK_START: [u8; N_RESOURCES] = [19; N_RESOURCES];

pub const KNIGHT: u8 = 0;
pub const VICTORY_POINT: u8 = 1;
pub const ROAD_BUILDING: u8 = 2;
pub const YEAR_OF_PLENTY: u8 = 3;
pub const MONOPOLY: u8 = 4;
pub const N_DEV_KINDS: usize = 5;

/// 14 knights, 5 victory points, 2 each of the other three: 25 cards.
///
/// Stored and drawn as counts, never as a shuffled `Vec`. Drawing kind `i` with
/// probability `count[i] / total` is distributionally identical to taking the
/// top card off a uniformly shuffled deck, and it keeps the deck inside a
/// `Copy` state.
pub const DEV_DECK_START: [u8; N_DEV_KINDS] = [14, 5, 2, 2, 2];

pub const DEV_DECK_SIZE: u32 = 25;

// Build costs, as resource vectors.
pub const COST_ROAD: [u8; N_RESOURCES] = [1, 1, 0, 0, 0];
pub const COST_SETTLEMENT: [u8; N_RESOURCES] = [1, 1, 1, 1, 0];
pub const COST_CITY: [u8; N_RESOURCES] = [0, 0, 0, 2, 3];
pub const COST_DEV: [u8; N_RESOURCES] = [0, 0, 1, 1, 1];

/// Piece supply per player.
pub const MAX_ROADS: u32 = 15;
pub const MAX_SETTLEMENTS: u32 = 5;
pub const MAX_CITIES: u32 = 4;

/// Victory points needed to win.
pub const WINNING_VPS: u8 = 10;
/// Roads needed before longest road is awarded at all.
pub const MIN_LONGEST_ROAD: u8 = 5;
/// Knights needed before largest army is awarded at all.
pub const MIN_LARGEST_ARMY: u8 = 3;
/// A hand strictly larger than this must discard on a 7.
pub const HAND_LIMIT: u32 = 7;

/// Maritime exchange rates: cards given away for one card back.
///
/// Every player may trade at 4:1; a generic port adds 3:1; a matching 2:1 port
/// adds 2:1. All of the rates a player holds are generated, not just the best
/// one, because **a worse rate is not dominated**: a trade moves the hand by
/// `-(rate - 1)`, so the worse rate sheds more cards, and shedding is what the
/// hand limit rewards. Nine cards with a 2:1 port trade down to eight, which
/// still owes four on the next seven; at 4:1 they trade down to six, which owes
/// nothing. The encoding that depends on this order is in `action.rs`.
pub const TRADE_RATES: [u8; N_TRADE_RATES] = [4, 3, 2];
pub const N_TRADE_RATES: usize = 3;

const _: () = {
    let mut sum = 0u32;
    let mut i = 0;
    while i < N_DEV_KINDS {
        sum += DEV_DECK_START[i] as u32;
        i += 1;
    }
    assert!(sum == DEV_DECK_SIZE);
};
