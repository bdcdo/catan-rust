//! Debug-only instrumentation for the legality-check ratio.
//!
//! The bound this exists to enforce is in the README: a `generate` call may
//! evaluate at most `2 * n_legal_actions + 16` predicates. The one prior Rust
//! port we measured did 362 checks for 4.3 legal actions and nobody noticed for
//! years, because nothing was counting.
//!
//! Where the counter lives is constrained from three directions. `GameState` is
//! `Copy` and heap-free, so the counter cannot live in it — it would be copied
//! per node and would corrupt state equality and the fingerprint. Rayon will run
//! games on several threads at M5, so an `AtomicU64` would both contend and mix
//! counts from unrelated games. `static mut` is unsound.
//!
//! A `thread_local!` with a `const`-initialised `Cell` satisfies all three. The
//! const initialiser compiles to a plain TLS-register-relative load and store,
//! with no lazy-init branch and no `__tls_get_addr` call, and it is compiled out
//! of release builds entirely.

#[cfg(debug_assertions)]
use std::cell::Cell;

/// Fixed per-call overhead allowed on top of `2n`.
///
/// Not slack for sloppiness: `Phase::Roll` has exactly one legal action but
/// still costs a phase dispatch and a knight gate, so a pure `2n` bound is
/// unsatisfiable. Five cost gates plus dispatch plus the piece-count gates fit
/// inside sixteen.
pub const CHECK_SLACK: u64 = 16;

#[cfg(debug_assertions)]
thread_local! {
    static CHECKS: Cell<u64> = const { Cell::new(0) };
    static GENERATE_CALLS: Cell<u64> = const { Cell::new(0) };
}

/// Record `n` legality checks. A no-op in release.
#[inline(always)]
pub fn bump(n: u64) {
    #[cfg(debug_assertions)]
    CHECKS.with(|c| c.set(c.get() + n));
    #[cfg(not(debug_assertions))]
    {
        let _ = n;
    }
}

#[cfg(debug_assertions)]
#[inline]
pub fn checks() -> u64 {
    CHECKS.with(Cell::get)
}

#[cfg(debug_assertions)]
#[inline]
pub fn bump_generate_calls() {
    GENERATE_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(debug_assertions)]
#[inline]
pub fn generate_calls() -> u64 {
    GENERATE_CALLS.with(Cell::get)
}

#[cfg(debug_assertions)]
pub fn reset() {
    CHECKS.with(|c| c.set(0));
    GENERATE_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_within_a_thread() {
        reset();
        assert_eq!(checks(), 0);
        bump(3);
        bump(4);
        assert_eq!(checks(), 7);
        reset();
        assert_eq!(checks(), 0);
    }

    #[test]
    fn counters_are_per_thread() {
        reset();
        bump(10);
        let other = std::thread::spawn(|| {
            // A fresh thread starts at zero regardless of what this one did.
            let before = checks();
            bump(1);
            (before, checks())
        })
        .join()
        .unwrap();
        assert_eq!(other, (0, 1));
        assert_eq!(checks(), 10, "the other thread must not have touched ours");
    }
}
