//! PCG-XSH-RR 64/32: 64 bits of state, 32 bits of output.
//!
//! The design document called for Xoshiro256++, but that needs `[u64; 4]` —
//! 32 bytes — which pushes `GameState` past the 320-byte ceiling. PCG's single
//! `u64` fits, and its quality is far beyond what dice rolls and uniform action
//! choice require.
//!
//! The generator lives inside `GameState` so that any game replays exactly from
//! its seed. Policies get their own, separate stream: entangling the two would
//! make state evolution depend on who was choosing, not just on the action
//! sequence.

const MULT: u64 = 6_364_136_223_846_793_005;
const INC: u64 = 1_442_695_040_888_963_407;

/// Scatter a user-supplied seed so that 0, 1, 2 give unrelated streams.
#[inline]
pub const fn seed_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
pub fn next_u32(state: &mut u64) -> u32 {
    let old = *state;
    *state = old.wrapping_mul(MULT).wrapping_add(INC);
    let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
    let rot = (old >> 59) as u32;
    xorshifted.rotate_right(rot)
}

/// A uniform value in `0..n`, by Lemire's multiply-shift.
///
/// One multiply and a shift, versus a division for `%`. The bias is at most
/// `n / 2^32`, which for the values used here (at most a few hundred) is under
/// 1e-7 — orders of magnitude below the noise floor of any experiment this
/// engine will run. `below_unbiased` exists for the uniformity tests.
#[inline]
pub fn below(state: &mut u64, n: u32) -> u32 {
    debug_assert!(n > 0);
    ((next_u32(state) as u64 * n as u64) >> 32) as u32
}

/// Rejection-sampled, exactly uniform. Used by tests that assert uniformity, so
/// that they measure the die and not the reduction.
///
/// `zone` is the largest multiple of `n` that fits in the output range, and the
/// accepted region is `0..zone`. That it is a multiple of `n` is the whole
/// property: `r % n` is only exactly uniform when every residue class has the
/// same number of accepted values. Computed in `u64` so that `n == 1` accepts
/// the full `2^32` values rather than rejecting `u32::MAX`.
#[inline]
pub fn below_unbiased(state: &mut u64, n: u32) -> u32 {
    debug_assert!(n > 0);
    let zone = accept_zone(n);
    loop {
        let r = next_u32(state) as u64;
        if r < zone {
            return (r % n as u64) as u32;
        }
    }
}

/// The size of [`below_unbiased`]'s accepted region, exposed so the test can
/// assert the multiple-of-`n` property directly rather than infer it from a
/// histogram.
#[inline]
pub const fn accept_zone(n: u32) -> u64 {
    ((1u64 << 32) / n as u64) * n as u64
}

/// Two six-sided dice. Returns both faces, each 1..=6.
#[inline]
pub fn roll_2d6_faces(state: &mut u64) -> (u8, u8) {
    let first = below(state, 6) as u8 + 1;
    let second = below(state, 6) as u8 + 1;
    (first, second)
}

/// Two six-sided dice. Returns the sum, 2..=12.
#[inline]
pub fn roll_2d6(state: &mut u64) -> u8 {
    let (first, second) = roll_2d6_faces(state);
    first + second
}

/// Draw one card from a deck held as counts, returning its kind.
///
/// Picking kind `i` with probability `count[i] / total` is distributionally
/// identical to taking the top card off a uniformly shuffled deck. Returns
/// `None` when the deck is empty.
#[inline]
pub fn draw_weighted<const K: usize>(state: &mut u64, counts: &mut [u8; K]) -> Option<u8> {
    let total: u32 = counts.iter().map(|&c| c as u32).sum();
    if total == 0 {
        return None;
    }
    let mut pick = below(state, total);
    // Walk to the slot `pick` falls in. `pick < total` and `total` is the sum, so
    // this cannot walk off the end — and expressing it as a `while` on that
    // condition means the function has no fallthrough at all.
    //
    // It used to `return` from inside a `for` and close with
    // `unreachable!("weighted draw fell through a non-empty deck")`. That arm was
    // correct and it was also a line no input could reach, so nothing could ever
    // execute it, and "the deck is non-empty" was asserted by a comment rather
    // than by the shape of the code. Empty slots need no special case: `pick >= 0`
    // is always true, so the walk steps straight over them.
    let mut i = 0usize;
    while pick >= counts[i] as u32 {
        pick -= counts[i] as u32;
        i += 1;
    }
    counts[i] -= 1;
    Some(i as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{DEV_DECK_SIZE, DEV_DECK_START};

    #[test]
    fn is_deterministic() {
        let mut a = seed_state(42);
        let mut b = seed_state(42);
        for _ in 0..1000 {
            assert_eq!(next_u32(&mut a), next_u32(&mut b));
        }
    }

    #[test]
    fn nearby_seeds_diverge_immediately() {
        // Without the SplitMix scatter, seeds 1 and 2 would produce almost the
        // same first output, and per-game seeds are consecutive in practice.
        let (mut a, mut b) = (seed_state(1), seed_state(2));
        let (x, y) = (next_u32(&mut a), next_u32(&mut b));
        assert_ne!(x, y);
        assert!(
            (x ^ y).count_ones() > 5,
            "seeds 1 and 2 produced suspiciously similar first outputs"
        );
    }

    #[test]
    fn below_stays_in_range() {
        let mut s = seed_state(7);
        for n in 1..=64u32 {
            for _ in 0..500 {
                assert!(below(&mut s, n) < n);
                assert!(below_unbiased(&mut s, n) < n);
            }
        }
    }

    /// `below_unbiased` is the exactness reference the whole `below` argument
    /// leans on, so exactness is asserted structurally rather than measured.
    /// A histogram cannot tell a bias of 2 values in 2^32 from noise.
    #[test]
    fn the_unbiased_reduction_is_actually_unbiased() {
        for n in 1..=256u32 {
            let zone = accept_zone(n);
            assert_eq!(
                zone % n as u64,
                0,
                "the accepted region for {n} is not a whole number of residue classes"
            );
            // Two assertions, not `a && b`: the right half of a conjunction is
            // only evaluated when the left one holds, so its false case is
            // unreachable and the operand is a branch nothing can complete.
            assert!(zone > 0);
            assert!(zone <= 1u64 << 32);
            // And it discards as little as possible: one more class would not fit.
            assert!(
                zone + n as u64 > 1u64 << 32,
                "zone for {n} is needlessly small"
            );
        }
        assert_eq!(accept_zone(1), 1u64 << 32, "n = 1 must never reject");
    }

    /// The rejection actually rejects.
    ///
    /// At the values this engine uses — at most a few hundred — the accepted
    /// region covers all but `n` of the 2^32 outputs, so the retry happens with
    /// probability about 1e-7 and no test run had ever taken it. Just above 2^31
    /// the zone is a single multiple of `n`, so half of all draws are thrown away
    /// and the loop is exercised on essentially every call.
    #[test]
    fn the_rejection_loop_retries() {
        const N: u32 = (1 << 31) + 1;
        let zone = accept_zone(N);
        assert_eq!(zone, N as u64, "just one residue class fits");

        // Count how often a raw draw would have been rejected, and check the
        // reduction still lands in range every time.
        let mut raw = seed_state(99);
        let mut rejected = 0;
        for _ in 0..2_000 {
            if next_u32(&mut raw) as u64 >= zone {
                rejected += 1;
            }
        }
        assert!(
            (600..1400).contains(&rejected),
            "expected roughly half of 2000 draws to be rejected, got {rejected}"
        );

        let mut s = seed_state(99);
        for _ in 0..2_000 {
            assert!(below_unbiased(&mut s, N) < N);
        }
        // The rejected draws are consumed, so the stream has advanced further than
        // the number of values returned — which is the loop having run.
        let mut plain = seed_state(99);
        for _ in 0..2_000 {
            next_u32(&mut plain);
        }
        assert_ne!(
            s, plain,
            "no draw was ever rejected, so the retry never executed"
        );
    }

    /// The reason `below` is allowed to be the biased-but-cheap one: at the
    /// values this engine uses, its output is indistinguishable from the
    /// rejection-sampled version. This is the test `below_unbiased` exists for.
    #[test]
    fn below_is_indistinguishable_from_the_unbiased_reduction() {
        const N: u32 = 200_000;
        // 6 is the die; 19 and 37 are around the largest action counts seen.
        for n in [6u32, 19, 37] {
            let mut fast = seed_state(3);
            let mut exact = seed_state(3);
            let mut hist_fast = vec![0u32; n as usize];
            let mut hist_exact = vec![0u32; n as usize];
            for _ in 0..N {
                hist_fast[below(&mut fast, n) as usize] += 1;
                hist_exact[below_unbiased(&mut exact, n) as usize] += 1;
            }
            let expect = N as f64 / n as f64;
            // Four sigma of a binomial with p = 1/n, plus a floor for small n.
            let tol = 4.0 * expect.sqrt() + 20.0;
            for v in 0..n as usize {
                let (fast, exact) = (hist_fast[v] as f64, hist_exact[v] as f64);
                assert!(
                    (fast - expect).abs() < tol,
                    "below({n}) is not uniform at {v}: {fast} vs {expect:.0}"
                );
                assert!(
                    (exact - expect).abs() < tol,
                    "below_unbiased({n}) is not uniform at {v}: {exact} vs {expect:.0}"
                );
            }
        }
    }

    #[test]
    fn two_dice_are_triangular() {
        // 100k rolls is enough to see the shape without being a slow test.
        let mut s = seed_state(99);
        let mut hist = [0u32; 13];
        const N: u32 = 100_000;
        for _ in 0..N {
            let r = roll_2d6(&mut s);
            assert!((2..=12).contains(&r));
            hist[r as usize] += 1;
        }
        // Expected proportions are k/36 for the usual k.
        let weights = [0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];
        for r in 2..=12usize {
            let expect = N as f64 * weights[r] as f64 / 36.0;
            let got = hist[r] as f64;
            assert!(
                (got - expect).abs() < 4.0 * expect.sqrt() + 20.0,
                "roll {r}: expected about {expect:.0}, got {got}"
            );
        }
        assert_eq!(hist[0], 0);
        assert_eq!(hist[1], 0);
    }

    #[test]
    fn weighted_draw_empties_the_deck_exactly() {
        let mut s = seed_state(5);
        let mut deck = DEV_DECK_START;
        let mut drawn = [0u32; 5];
        for _ in 0..DEV_DECK_SIZE {
            let k = draw_weighted(&mut s, &mut deck).expect("deck should not be empty yet");
            drawn[k as usize] += 1;
        }
        assert_eq!(deck, [0; 5], "the deck must be exactly emptied");
        assert!(draw_weighted(&mut s, &mut deck).is_none());
        for k in 0..5 {
            assert_eq!(drawn[k], DEV_DECK_START[k] as u32);
        }
    }

    #[test]
    fn weighted_draw_matches_the_deck_proportions() {
        // Draw one card from a full deck many times; the distribution of the
        // first card must match the deck composition.
        let mut s = seed_state(11);
        let mut hist = [0u32; 5];
        const N: u32 = 200_000;
        for _ in 0..N {
            let mut deck = DEV_DECK_START;
            let k = draw_weighted(&mut s, &mut deck).unwrap();
            hist[k as usize] += 1;
        }
        for k in 0..5 {
            let expect = N as f64 * DEV_DECK_START[k] as f64 / DEV_DECK_SIZE as f64;
            let got = hist[k] as f64;
            assert!(
                (got - expect).abs() < 5.0 * expect.sqrt(),
                "dev kind {k}: expected about {expect:.0}, got {got}"
            );
        }
    }
}
