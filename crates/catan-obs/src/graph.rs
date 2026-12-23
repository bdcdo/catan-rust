//! Graph-structured features for a GNN: 19 hexes, 54 intersections, 72 edges
//! and one global vector, plus the action mask.
//!
//! Node ids are `catan-core`'s. The adjacency is static and lives there too
//! (`topology::{EDGE_ENDS, INTERSECTION_HEXES, HEX_INTERSECTIONS}`), so it is
//! not repeated per observation.
//!
//! All arrays are flat and row-major: feature `f` of node `n` is at
//! `n * F + f`. Seat channels are egocentric.
//!
//! | hex (`F_H` = 19)   |                                                    |
//! |--------------------|----------------------------------------------------|
//! | 0..6               | resource one-hot, desert last                      |
//! | 6                  | pips / 5                                           |
//! | 7..18              | number token one-hot, 2..=12                       |
//! | 18                 | robber here                                        |
//!
//! | vertex (`F_V` = 25) |                                                   |
//! |---------------------|---------------------------------------------------|
//! | 0..4                | settlement, by seat                               |
//! | 4..8                | city, by seat                                     |
//! | 8                   | open to a settlement under the distance rule      |
//! | 9..15               | port kind one-hot (five 2:1, then 3:1)            |
//! | 15..20              | adjacent pips per resource / 10                   |
//! | 20                  | touches the robber's hex                          |
//! | 21..25              | touched by a road, by seat                        |
//!
//! | edge (`F_E` = 6) |                                                      |
//! |------------------|------------------------------------------------------|
//! | 0..4             | road, by seat                                        |
//! | 4                | empty                                                |
//! | 5                | on the coast                                         |
//!
//! | global (`F_G` = 190) |                                                  |
//! |----------------------|--------------------------------------------------|
//! | 0..92                | four seat blocks of 23, see `seat_block`         |
//! | 92..108              | own hand, dev cards, bought this turn, true VPs  |
//! | 108..162             | three opponent belief blocks of 18               |
//! | 162..190             | bank, deck, unseen dev pool, phase, turn, flags  |

use catan_core::action::*;
use catan_core::board::{Board, N_PORT_KINDS};
use catan_core::cards::*;
use catan_core::state::{N_PHASES, N_PLAYERS, NO_HOLDER, PlayerState, flags};
use catan_core::topology::*;

use crate::belief::BeliefTracker;
use crate::view::{ObserverView, SeatView, absolute_seat, relative_seat};

pub const F_H: usize = 19;
pub const F_V: usize = 25;
pub const F_E: usize = 6;
pub const F_G: usize = 190;

const SEAT_BLOCK: usize = 23;
const OWN_AT: usize = N_PLAYERS * SEAT_BLOCK;
const BELIEF_AT: usize = OWN_AT + 3 * 5 + 1;
const BELIEF_BLOCK: usize = 3 * N_RESOURCES + 3;
const TABLE_AT: usize = BELIEF_AT + 3 * BELIEF_BLOCK;
const _: () = assert!(TABLE_AT + N_RESOURCES + 1 + N_DEV_KINDS + N_PHASES + 4 == F_G);

/// Index of the first action of each kind in the dense action space.
const KIND_OFFSET: [usize; N_KINDS] = {
    let mut t = [0; N_KINDS];
    let mut k = 1;
    while k < N_KINDS {
        t[k] = t[k - 1] + KIND_ARITY[k - 1];
        k += 1;
    }
    t
};

/// Position of `a` in the action mask for the observer at absolute `seat`.
///
/// Offsets are cumulative [`KIND_ARITY`]; the argument is the action's own,
/// except for a steal, whose victim is encoded **egocentrically**.
pub fn action_index(a: Action, seat: u8) -> usize {
    let kind = a.kind();
    let arg = if kind == K_STEAL_FROM {
        relative_seat(seat, a.arg())
    } else {
        a.arg()
    };
    KIND_OFFSET[kind as usize] + arg as usize
}

/// Inverse of [`action_index`].
pub fn action_from_index(index: usize, seat: u8) -> Action {
    assert!(index < ACTION_SPACE, "no action {index}");
    let mut kind = N_KINDS - 1;
    while KIND_OFFSET[kind] > index {
        kind -= 1;
    }
    let mut arg = (index - KIND_OFFSET[kind]) as u8;
    if kind as u8 == K_STEAL_FROM {
        arg = absolute_seat(seat, arg);
    }
    Action::new(kind as u8, arg)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Mask maritime trades at a worse rate than the best the seat holds for
    /// that resource.
    ///
    /// This is an exploration aid for RL training, **not** a rules statement:
    /// a worse rate is legal and is not dominated, because it sheds more cards
    /// ahead of a seven.
    pub best_rate_only: bool,
}

/// Caller-owned buffers for one observation.
pub struct GraphObsMut<'a> {
    /// `19 * F_H`
    pub hex: &'a mut [f32],
    /// `54 * F_V`
    pub vertex: &'a mut [f32],
    /// `72 * F_E`
    pub edge: &'a mut [f32],
    /// `F_G`
    pub global: &'a mut [f32],
    /// `ACTION_SPACE`, 1.0 for a legal action
    pub action_mask: &'a mut [f32],
}

/// One observation with its own storage, for callers without a batch buffer.
#[derive(Clone, PartialEq, Debug)]
pub struct GraphObs {
    pub hex: [f32; N_HEXES * F_H],
    pub vertex: [f32; N_INTERSECTIONS * F_V],
    pub edge: [f32; N_EDGES * F_E],
    pub global: [f32; F_G],
    pub action_mask: [f32; ACTION_SPACE],
}

impl GraphObs {
    pub const fn new() -> GraphObs {
        GraphObs {
            hex: [0.0; N_HEXES * F_H],
            vertex: [0.0; N_INTERSECTIONS * F_V],
            edge: [0.0; N_EDGES * F_E],
            global: [0.0; F_G],
            action_mask: [0.0; ACTION_SPACE],
        }
    }

    pub fn as_mut(&mut self) -> GraphObsMut<'_> {
        GraphObsMut {
            hex: &mut self.hex,
            vertex: &mut self.vertex,
            edge: &mut self.edge,
            global: &mut self.global,
            action_mask: &mut self.action_mask,
        }
    }
}

impl Default for GraphObs {
    fn default() -> Self {
        GraphObs::new()
    }
}

/// Write the observation into `out`, overwriting it entirely.
///
/// Takes no `GameState`: what is not in the view or the tracker cannot reach a
/// tensor.
///
/// # Panics
///
/// If a buffer has the wrong length, or the tracker and the view belong to
/// different seats.
pub fn encode(
    view: &ObserverView,
    board: &Board,
    belief: &BeliefTracker,
    options: EncodeOptions,
    out: GraphObsMut<'_>,
) {
    assert_eq!(
        belief.seat(),
        view.seat,
        "tracker and view disagree on seat"
    );
    assert_eq!(out.hex.len(), N_HEXES * F_H);
    assert_eq!(out.vertex.len(), N_INTERSECTIONS * F_V);
    assert_eq!(out.edge.len(), N_EDGES * F_E);
    assert_eq!(out.global.len(), F_G);
    assert_eq!(out.action_mask.len(), ACTION_SPACE);

    encode_hexes(view, board, out.hex);
    encode_vertices(view, board, out.vertex);
    encode_edges(view, out.edge);
    encode_global(view, belief, out.global);
    encode_mask(view, board, options, out.action_mask);
}

/// Dice combinations that roll `n`; zero for the desert.
fn pips(n: u8) -> u8 {
    if n == 0 { 0 } else { 6 - n.abs_diff(7) }
}

fn encode_hexes(view: &ObserverView, board: &Board, out: &mut [f32]) {
    out.fill(0.0);
    for (h, f) in out.chunks_exact_mut(F_H).enumerate() {
        let n = board.hex_number[h];
        f[board.hex_resource[h] as usize] = 1.0;
        f[6] = pips(n) as f32 / 5.0;
        if n != 0 {
            f[7 + n as usize - 2] = 1.0;
        }
        f[18] = flag(h as u8 == view.robber);
    }
}

fn encode_vertices(view: &ObserverView, board: &Board, out: &mut [f32]) {
    out.fill(0.0);
    for (v, f) in out.chunks_exact_mut(F_V).enumerate() {
        let bit = 1u64 << v;
        for (rel, seat) in view.seats.iter().enumerate() {
            f[rel] = flag(seat.settlements & bit != 0);
            f[4 + rel] = flag(seat.cities & bit != 0);
            f[21 + rel] = flag(seat.road_ends & bit != 0);
        }
        f[8] = flag(view.blocked & bit == 0);
        for k in 0..N_PORT_KINDS {
            f[9 + k] = flag(board.port_masks[k] & bit != 0);
        }
        for &h in INTERSECTION_HEXES[v].iter().filter(|&&h| h != NONE) {
            let resource = board.hex_resource[h as usize];
            if resource != DESERT {
                f[15 + resource as usize] += pips(board.hex_number[h as usize]) as f32 / 10.0;
            }
            if h == view.robber {
                f[20] = 1.0;
            }
        }
    }
}

fn encode_edges(view: &ObserverView, out: &mut [f32]) {
    out.fill(0.0);
    for (e, f) in out.chunks_exact_mut(F_E).enumerate() {
        let bit = 1u128 << e;
        let mut empty = true;
        for (rel, seat) in view.seats.iter().enumerate() {
            if seat.roads & bit != 0 {
                f[rel] = 1.0;
                empty = false;
            }
        }
        f[4] = flag(empty);
        f[5] = flag(BOUNDARY_EDGES & bit != 0);
    }
}

/// hand size, dev count, devs played (5), public VPs, knights, road length,
/// ports (6), pieces left (3), holds army, holds road, to act, turn owner.
fn seat_block(view: &ObserverView, rel: u8, s: &SeatView, out: &mut [f32]) {
    let player = PlayerState {
        roads: s.roads,
        settlements: s.settlements,
        cities: s.cities,
        ..PlayerState::EMPTY
    };
    out[0] = s.hand_size as f32 / 10.0;
    out[1] = s.dev_count as f32 / 5.0;
    for k in 0..N_DEV_KINDS {
        out[2 + k] = s.devs_played[k] as f32 / 5.0;
    }
    out[7] = s.public_vps as f32 / WINNING_VPS as f32;
    out[8] = s.knights as f32 / 5.0;
    out[9] = s.longest_road as f32 / MAX_ROADS as f32;
    for k in 0..N_PORT_KINDS {
        out[10 + k] = flag(s.ports & (1 << k) != 0);
    }
    out[16] = player.roads_left() as f32 / MAX_ROADS as f32;
    out[17] = player.settlements_left() as f32 / MAX_SETTLEMENTS as f32;
    out[18] = player.cities_left() as f32 / MAX_CITIES as f32;
    out[19] = flag(view.largest_army != NO_HOLDER && view.largest_army == rel);
    out[20] = flag(view.longest_road_holder != NO_HOLDER && view.longest_road_holder == rel);
    out[21] = flag(view.current == rel);
    out[22] = flag(view.turn_owner == rel);
}

fn encode_global(view: &ObserverView, belief: &BeliefTracker, out: &mut [f32]) {
    out.fill(0.0);
    for (rel, (s, block)) in view
        .seats
        .iter()
        .zip(out.chunks_exact_mut(SEAT_BLOCK))
        .enumerate()
    {
        seat_block(view, rel as u8, s, block);
    }

    let own = &mut out[OWN_AT..BELIEF_AT];
    for (f, &n) in own.iter_mut().zip(&view.hand) {
        *f = n as f32 / 10.0;
    }
    for k in 0..N_DEV_KINDS {
        own[5 + k] = view.devs[k] as f32 / 5.0;
        own[10 + k] = view.bought_this_turn[k] as f32 / 5.0;
    }
    own[15] = view.vps as f32 / WINNING_VPS as f32;

    // Per opponent: min, max, expected, then cards bought this turn, oldest
    // card's age and mean age.
    for (i, f) in out[BELIEF_AT..TABLE_AT]
        .chunks_exact_mut(BELIEF_BLOCK)
        .enumerate()
    {
        let q = absolute_seat(view.seat, i as u8 + 1);
        let h = belief.hand(q);
        for r in 0..N_RESOURCES {
            f[r] = h.min[r] as f32 / 10.0;
            f[5 + r] = h.max[r] as f32 / 10.0;
            f[10 + r] = h.expected[r] / 10.0;
        }
        let (mut oldest, mut sum) = (0u32, 0u32);
        for age in belief.dev_ages(q) {
            oldest = oldest.max(age as u32);
            sum += age as u32;
        }
        let held = belief.dev_count(q);
        f[15] = belief.bought_this_turn(q) as f32 / 5.0;
        f[16] = (oldest as f32 / 16.0).min(1.0);
        if held > 0 {
            f[17] = (sum as f32 / held as f32 / 16.0).min(1.0);
        }
    }

    let table = &mut out[TABLE_AT..];
    for r in 0..N_RESOURCES {
        table[r] = view.bank[r] as f32 / BANK_START[r] as f32;
    }
    table[5] = view.dev_deck_size as f32 / DEV_DECK_SIZE as f32;
    let unseen = view.unseen_devs();
    for k in 0..N_DEV_KINDS {
        table[6 + k] = unseen[k] as f32 / DEV_DECK_START[k] as f32;
    }
    table[11 + view.phase.index()] = 1.0;
    let rest = &mut table[11 + N_PHASES..];
    rest[0] = view.turn as f32 / 200.0;
    rest[1] = view.discard_owed as f32 / 10.0;
    rest[2] = flag(view.turn_flags & flags::DEV_PLAYED != 0);
    rest[3] = flag(view.turn_flags & flags::ROLLED != 0);
}

fn encode_mask(view: &ObserverView, board: &Board, options: EncodeOptions, out: &mut [f32]) {
    out.fill(0.0);
    let legal = view.legal_actions(board);
    let counts = legal.counts();
    let me = PlayerState {
        ports: view.seats[0].ports,
        ..PlayerState::EMPTY
    };
    for k in 0..legal.count() {
        let a = legal.select_with(&counts, k);
        if options.best_rate_only && a.kind() == K_MARITIME_TRADE {
            let (rate, give, _) = a.trade_triple();
            if rate != me.trade_rate(give) {
                continue;
            }
        }
        out[action_index(a, view.seat)] = 1.0;
    }
}

#[inline]
fn flag(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}
