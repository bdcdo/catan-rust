//! The legal action set: six bitmasks, no allocation, 64 bytes.
//!
//! Generation is in `rules::generate`. This file is the container and the
//! indexing scheme: how a set of masks turns into a count, and how the k-th
//! action is selected without materialising a list.
//!
//! It is deliberately *not* part of `GameState`, which is what makes widening a
//! category here cheap: it lives on the stack for the length of one action.

use crate::action::*;
use crate::cards::N_RESOURCES;
use crate::state::N_PLAYERS;

pub mod flag {
    pub const ROLL: u32 = 0;
    pub const END_TURN: u32 = 1;
    pub const BUY_DEV: u32 = 2;
    pub const PLAY_KNIGHT: u32 = 3;
    pub const PLAY_ROAD_BUILDING: u32 = 4;
    pub const PLAY_YEAR_OF_PLENTY: u32 = 5;
    pub const PLAY_MONOPOLY: u32 = 6;
    /// Bits 7..=11: give up one card of resource 0..=4.
    pub const DISCARD_RESOURCE: u32 = 7;
    /// Bits 12..=16: pick resource 0..=4.
    pub const CHOOSE_RESOURCE: u32 = 12;
    /// Bits 17..=20: steal from seat 0..=3.
    pub const STEAL_FROM: u32 = 17;
    pub const SKIP: u32 = 21;
    pub const N_FLAGS: u32 = 22;
}

// Ten bits of `flags` are still free. A hole in the numbering would map to
// `K_SKIP` through `FLAG_ACTION`'s default initialiser rather than failing, so
// the round-trip test below is what actually guards this block.
const _: () = assert!(flag::N_FLAGS <= 32);

/// Flag bit index to the action it stands for.
const FLAG_ACTION: [Action; flag::N_FLAGS as usize] = {
    let mut t = [Action::new(K_SKIP, 0); flag::N_FLAGS as usize];
    t[flag::ROLL as usize] = Action::new(K_ROLL, 0);
    t[flag::END_TURN as usize] = Action::new(K_END_TURN, 0);
    t[flag::BUY_DEV as usize] = Action::new(K_BUY_DEV, 0);
    t[flag::PLAY_KNIGHT as usize] = Action::new(K_PLAY_KNIGHT, 0);
    t[flag::PLAY_ROAD_BUILDING as usize] = Action::new(K_PLAY_ROAD_BUILDING, 0);
    t[flag::PLAY_YEAR_OF_PLENTY as usize] = Action::new(K_PLAY_YEAR_OF_PLENTY, 0);
    t[flag::PLAY_MONOPOLY as usize] = Action::new(K_PLAY_MONOPOLY, 0);
    let mut r = 0u8;
    while (r as usize) < N_RESOURCES {
        t[flag::DISCARD_RESOURCE as usize + r as usize] = Action::new(K_DISCARD, r);
        t[flag::CHOOSE_RESOURCE as usize + r as usize] = Action::new(K_CHOOSE_RESOURCE, r);
        r += 1;
    }
    let mut p = 0u8;
    while (p as usize) < N_PLAYERS {
        t[flag::STEAL_FROM as usize + p as usize] = Action::new(K_STEAL_FROM, p);
        p += 1;
    }
    t[flag::SKIP as usize] = Action::new(K_SKIP, 0);
    t
};

/// Reverse of [`FLAG_ACTION`]: the flag bit for a singleton-ish action, or
/// `None` if the action belongs to one of the mask categories.
pub const fn flag_of(a: Action) -> Option<u32> {
    match a.kind() {
        K_ROLL => Some(flag::ROLL),
        K_END_TURN => Some(flag::END_TURN),
        K_BUY_DEV => Some(flag::BUY_DEV),
        K_PLAY_KNIGHT => Some(flag::PLAY_KNIGHT),
        K_PLAY_ROAD_BUILDING => Some(flag::PLAY_ROAD_BUILDING),
        K_PLAY_YEAR_OF_PLENTY => Some(flag::PLAY_YEAR_OF_PLENTY),
        K_PLAY_MONOPOLY => Some(flag::PLAY_MONOPOLY),
        // The range guards are not decoration. `contains` is public and replay
        // feeds it hand-built actions; without them a malformed `K_DISCARD(7)`
        // would silently alias onto a `CHOOSE_RESOURCE` bit and answer `true`.
        K_DISCARD if (a.arg() as usize) < N_RESOURCES => {
            Some(flag::DISCARD_RESOURCE + a.arg() as u32)
        }
        K_CHOOSE_RESOURCE if (a.arg() as usize) < N_RESOURCES => {
            Some(flag::CHOOSE_RESOURCE + a.arg() as u32)
        }
        K_STEAL_FROM if (a.arg() as usize) < N_PLAYERS => Some(flag::STEAL_FROM + a.arg() as u32),
        K_SKIP => Some(flag::SKIP),
        _ => None,
    }
}

/// Every action legal right now.
///
/// The canonical enumeration order is frozen: settlements ascending, then
/// cities, roads, robber hexes, bank trades, then flags by bit index. Search,
/// replay and the PyO3 layer all depend on it being stable.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LegalActions {
    /// Intersections where a settlement may be built.
    pub settlements: u64,
    /// Intersections where a settlement may be upgraded to a city.
    pub cities: u64,
    /// Edges where a road may be built.
    pub roads: u128,
    /// Hexes the robber may move to; 19 bits.
    pub robber_hex: u32,
    /// Bit `rate_index(rate) * 25 + give * 5 + get`; 75 bits.
    ///
    /// Every rate the player holds, not only the best one. Trading 4 wood for a
    /// brick while holding a 2:1 wood port looks dominated and is not: it sheds
    /// two more cards, and from a hand of nine that is the difference between
    /// six and eight — eight still owes four on the next seven.
    pub bank_trades: u128,
    /// See [`flag`].
    pub flags: u32,
}

// 8 + 8 + 16 + 4 + 16 + 4 = 56 bytes of fields, and `u128` forces 16-byte
// alignment, so the struct rounds to 64. It is on the stack for one action and
// never inside `GameState`, so this is not the M0 budget.
const _: () = assert!(size_of::<LegalActions>() == 64);

/// Per-category populations of a [`LegalActions`], in canonical order:
/// settlements, cities, roads, robber hexes, bank trades, flags.
pub type Counts = [u32; 6];

#[inline]
pub fn total(counts: &Counts) -> u32 {
    counts[0] + counts[1] + counts[2] + counts[3] + counts[4] + counts[5]
}

impl LegalActions {
    pub const EMPTY: LegalActions = LegalActions {
        settlements: 0,
        cities: 0,
        roads: 0,
        robber_hex: 0,
        bank_trades: 0,
        flags: 0,
    };

    /// Population of each category, in canonical order.
    ///
    /// The playout loop needs both the total and the per-category breakdown at
    /// every decision — the total to bound the policy's choice, the breakdown to
    /// resolve it. Computing them separately does the same six popcounts twice.
    #[inline]
    pub fn counts(&self) -> Counts {
        [
            self.settlements.count_ones(),
            self.cities.count_ones(),
            self.roads.count_ones(),
            self.robber_hex.count_ones(),
            self.bank_trades.count_ones(),
            self.flags.count_ones(),
        ]
    }

    #[inline]
    pub fn count(&self) -> u32 {
        total(&self.counts())
    }

    /// The `k`-th legal action in canonical order. `k` must be `< count()`.
    ///
    /// A wrapper over [`select_with`](Self::select_with) for callers that do not
    /// already hold the counts. The hot loop uses `select_with`.
    #[inline]
    pub fn select(&self, k: u32) -> Action {
        self.select_with(&self.counts(), k)
    }

    /// [`select`](Self::select) given counts already computed by
    /// [`counts`](Self::counts). `counts` must be this set's own.
    #[inline]
    pub fn select_with(&self, counts: &Counts, k: u32) -> Action {
        debug_assert_eq!(*counts, self.counts(), "counts belong to another set");
        let mut k = k;

        let c = counts[0];
        if k < c {
            return Action::new(
                K_BUILD_SETTLEMENT,
                select_bit_u64(self.settlements, k) as u8,
            );
        }
        k -= c;

        let c = counts[1];
        if k < c {
            return Action::new(K_BUILD_CITY, select_bit_u64(self.cities, k) as u8);
        }
        k -= c;

        let c = counts[2];
        if k < c {
            return Action::new(K_BUILD_ROAD, select_bit_u128(self.roads, k) as u8);
        }
        k -= c;

        let c = counts[3];
        if k < c {
            return Action::new(
                K_MOVE_ROBBER,
                select_bit_u64(self.robber_hex as u64, k) as u8,
            );
        }
        k -= c;

        let c = counts[4];
        if k < c {
            return Action::new(K_MARITIME_TRADE, select_bit_u128(self.bank_trades, k) as u8);
        }
        k -= c;

        // The last category is bounded like the other five rather than being the
        // fallthrough, which is what makes an out-of-range `k` a diagnostic.
        //
        // It used to be an unconditional `FLAG_ACTION[..]` guarded only by a
        // `debug_assert!(k < total)`. In a release build, asking an empty set for
        // action 0 therefore reported `index out of bounds: the len is 18 but the
        // index is 64` — `select_bit` returns 64 for an empty mask — from a
        // function three levels below the one with the actual bug. The comparison
        // here costs what the elided bounds check cost, and the message is now the
        // same in both profiles.
        let c = counts[5];
        if k < c {
            return FLAG_ACTION[select_bit_u64(self.flags as u64, k) as usize];
        }
        out_of_range(total(counts))
    }

    /// Whether `a` is in this set. Used by the reference cross-check and by
    /// replay; not on the hot path.
    ///
    /// Total over every `Action`, including ones the engine never builds. The
    /// arity gate is the same argument as the range guards in [`flag_of`], and it
    /// has to be here too: `arg()` is a `u8` and the masks are 19 to 75 bits
    /// wide, so `1 << a.arg()` on a hand-built action is a shift overflow —
    /// which panics in debug and, worse, silently wraps in release, answering
    /// `true` for `K_MARITIME_TRADE(200)` whenever bit 72 happens to be set.
    pub fn contains(&self, a: Action) -> bool {
        let k = a.kind() as usize;
        if (a.arg() as usize) >= KIND_ARITY.get(k).copied().unwrap_or(0) {
            return false;
        }
        match a.kind() {
            K_BUILD_SETTLEMENT => self.settlements & (1u64 << a.arg()) != 0,
            K_BUILD_CITY => self.cities & (1u64 << a.arg()) != 0,
            K_BUILD_ROAD => self.roads & (1u128 << a.arg()) != 0,
            K_MOVE_ROBBER => self.robber_hex & (1u32 << a.arg()) != 0,
            K_MARITIME_TRADE => self.bank_trades & (1u128 << a.arg()) != 0,
            _ => match flag_of(a) {
                Some(b) => self.flags & (1u32 << b) != 0,
                None => false,
            },
        }
    }

    /// Every legal action, in canonical order. Allocates; tests and tooling
    /// only.
    pub fn to_vec(&self) -> Vec<Action> {
        (0..self.count()).map(|k| self.select(k)).collect()
    }
}

/// The diagnostic for selecting an action a set does not contain.
///
/// `#[cold]` and out of line so the hot path carries a jump to it and nothing
/// else. The one reachable way to get here is a state with no legal action at
/// all, which is why the message names that case first: every phase has been
/// traced and none can produce it, so if this ever fires the bug is in
/// `generate`, not in the caller's arithmetic.
#[cold]
#[inline(never)]
fn out_of_range(total: u32) -> ! {
    if total == 0 {
        panic!("no legal action in this position: generate produced an empty set");
    }
    panic!("action index out of range: this set has {total}");
}

/// Index of the `k`-th set bit of `m`, zero-based.
#[inline]
pub fn select_bit_u64(m: u64, k: u32) -> u32 {
    debug_assert!(k < m.count_ones());
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // pdep deposits a single bit into the k-th set position. Three cycles
        // on Intel and on Zen 3 and later. It is microcoded and 6-100x slower
        // on Zen 1/2, which is why `target-cpu=native` is banned in the README:
        // it would silently select this path there.
        //
        // SAFETY: `_pdep_u64` requires the BMI2 target feature, which the
        // enclosing `cfg` guarantees is enabled for this compilation unit — so
        // the instruction is present on any CPU that can run this binary at all.
        // It reads no memory and has no other precondition; `k >= 64` would
        // deposit nothing and yield 64, which the `debug_assert` above rules out
        // and `select_with` turns into a diagnostic rather than a bad index.
        unsafe { core::arch::x86_64::_pdep_u64(1u64 << k, m).trailing_zeros() }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        select_bit_u64_portable(m, k)
    }
}

/// Portable `select`, and the reference the `pdep` path is tested against.
#[inline]
pub fn select_bit_u64_portable(m: u64, k: u32) -> u32 {
    debug_assert!(k < m.count_ones());
    let mut m = m;
    for _ in 0..k {
        m &= m - 1;
    }
    m.trailing_zeros()
}

#[inline]
pub fn select_bit_u128(m: u128, k: u32) -> u32 {
    debug_assert!(k < m.count_ones());
    let lo = m as u64;
    let n = lo.count_ones();
    if k < n {
        select_bit_u64(lo, k)
    } else {
        64 + select_bit_u64((m >> 64) as u64, k - n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{next_u32, seed_state};

    // Size is pinned by the `const _` above, so it cannot be a test.

    #[test]
    fn pdep_and_portable_agree() {
        // The insurance policy for the one piece of arch-specific code here.
        let mut s = seed_state(1234);
        for _ in 0..10_000 {
            // `.max(1)` rather than a `continue` guard: an all-zero draw has
            // probability 2^-64, so the guard was a branch no run would ever
            // take, and a line the suite could never cover.
            let m = (((next_u32(&mut s) as u64) << 32) | next_u32(&mut s) as u64).max(1);
            let k = next_u32(&mut s) % m.count_ones();
            assert_eq!(
                select_bit_u64(m, k),
                select_bit_u64_portable(m, k),
                "mask {m:#x}, k {k}"
            );
        }
    }

    #[test]
    fn select_bit_u128_spans_the_halves() {
        let m = (1u128 << 3) | (1u128 << 63) | (1u128 << 64) | (1u128 << 71);
        assert_eq!(select_bit_u128(m, 0), 3);
        assert_eq!(select_bit_u128(m, 1), 63);
        assert_eq!(select_bit_u128(m, 2), 64);
        assert_eq!(select_bit_u128(m, 3), 71);
    }

    fn sample() -> LegalActions {
        use crate::cards::{ORE, WOOD};
        LegalActions {
            settlements: (1 << 5) | (1 << 40),
            cities: 1 << 2,
            roads: (1u128 << 1) | (1u128 << 70),
            robber_hex: 1 << 18,
            // The same pair at two rates: they must enumerate as two distinct
            // actions, best rate last, since `rate_index` puts 4:1 at index 0.
            bank_trades: (1u128 << Action::trade(2, WOOD, ORE).arg())
                | (1u128 << Action::trade(4, WOOD, ORE).arg()),
            flags: (1 << flag::END_TURN) | (1 << flag::SKIP),
        }
    }

    #[test]
    fn enumeration_follows_the_canonical_order() {
        use crate::cards::{ORE, WOOD};
        let la = sample();
        assert_eq!(la.count(), 10);
        assert_eq!(
            la.to_vec(),
            vec![
                Action::new(K_BUILD_SETTLEMENT, 5),
                Action::new(K_BUILD_SETTLEMENT, 40),
                Action::new(K_BUILD_CITY, 2),
                Action::new(K_BUILD_ROAD, 1),
                Action::new(K_BUILD_ROAD, 70),
                Action::new(K_MOVE_ROBBER, 18),
                Action::trade(4, WOOD, ORE),
                Action::trade(2, WOOD, ORE),
                Action::new(K_END_TURN, 0),
                Action::new(K_SKIP, 0),
            ]
        );
    }

    #[test]
    fn select_and_contains_agree() {
        let la = sample();
        let listed = la.to_vec();
        for a in &listed {
            assert!(la.contains(*a), "{a:?} was enumerated but not contained");
        }
        // And nothing outside the set is contained.
        for kind in 0..N_KINDS as u8 {
            for arg in 0..KIND_ARITY[kind as usize] as u8 {
                let a = Action::new(kind, arg);
                assert_eq!(
                    la.contains(a),
                    listed.contains(&a),
                    "{a:?} disagreed between contains and enumeration"
                );
            }
        }
    }

    #[test]
    fn contains_is_total_over_out_of_range_args() {
        // `contains` is public and replay feeds it hand-built actions, so it has
        // to answer rather than wrap. Every mask here is full, so a `true` can
        // only come from an argument that aliased onto a real bit: 200 & 127 is
        // 72, a legal trade bit, and 200 & 63 is 8, a legal settlement.
        let full = LegalActions {
            settlements: !0,
            cities: !0,
            roads: !0,
            robber_hex: !0,
            bank_trades: !0,
            flags: !0,
        };
        for kind in 0..N_KINDS as u8 {
            let arity = KIND_ARITY[kind as usize];
            for arg in arity..=255 {
                let a = Action::new(kind, arg as u8);
                assert!(
                    !full.contains(a),
                    "kind {kind} arg {arg} is outside the arity of {arity} and \
                     must not be contained"
                );
            }
        }
        // An unknown kind is not a panic either.
        assert!(!full.contains(Action::new(N_KINDS as u8, 0)));
        assert!(!full.contains(Action::new(255, 255)));
    }

    #[test]
    fn every_flag_bit_maps_to_a_distinct_action() {
        let mut seen = std::collections::HashSet::new();
        for b in 0..flag::N_FLAGS {
            let la = LegalActions {
                flags: 1 << b,
                ..LegalActions::EMPTY
            };
            assert_eq!(la.count(), 1);
            let a = la.select(0);
            assert_eq!(flag_of(a), Some(b), "flag {b} does not round-trip");
            assert!(seen.insert(a), "flag {b} duplicates an earlier action");
        }
    }

    #[test]
    fn empty_set_counts_zero() {
        assert_eq!(LegalActions::EMPTY.count(), 0);
        assert_eq!(LegalActions::default(), LegalActions::EMPTY);
    }
}
