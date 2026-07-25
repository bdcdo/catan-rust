//! The M2 gate: a hard floor on single-core throughput.
//!
//! Criterion tracks *relative* regressions well and absolute floors badly, so
//! this is a separate absolute check. It is `#[ignore]`d because it is
//! meaningless in a debug build; run it with:
//!
//! ```sh
//! cargo test --profile bench -- --ignored --nocapture
//! ```
//!
//! CI lowers the floor via `CATAN_GATE` to absorb shared-runner noise, while
//! local development keeps the real target. The metrics print whether or not
//! the gate passes, so the CI log becomes a throughput record over time.

use catan_core::board::Board;
use catan_core::policy::RandomPolicy;
use catan_core::sim;

/// The design target: 2000 random games/s on one core, against Catanatron's
/// 26.2. Override with `CATAN_GATE`.
const DEFAULT_GATE: f64 = 2000.0;

#[test]
#[ignore = "throughput gate: run with --profile bench --ignored"]
fn m2_throughput_gate() {
    const GAMES: u64 = 400;
    const SEED: u64 = 20240101;

    let gate: f64 = std::env::var("CATAN_GATE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_GATE);

    let board = Board::standard();

    // One untimed pass so the measurement is not paying for cold caches.
    {
        sim::play_many(SEED, 20, &board, RandomPolicy::seats);
    }

    let t0 = std::time::Instant::now();
    let stats = sim::play_many(SEED, GAMES, &board, RandomPolicy::seats);
    let secs = t0.elapsed().as_secs_f64();

    let games_per_sec = stats.games as f64 / secs;
    let decisions_per_sec = stats.decisions as f64 / secs;

    println!("--- M2 throughput gate ---");
    println!("games/s          {games_per_sec:>12.1}  (gate {gate:.0})");
    println!("decisions/s      {decisions_per_sec:>12.0}");
    println!("actions/s        {:>12.0}", stats.actions as f64 / secs);
    println!("decisions/game   {:>12.1}", stats.decisions_per_game());
    println!("actions/game     {:>12.1}", stats.actions_per_game());
    println!("turns/game       {:>12.1}", stats.turns_per_game());
    println!("stalemates       {:>12}", stats.stalemates);

    assert_eq!(stats.stalemates, 0, "a game hit the action cap");

    // actions/game is the hidden variable behind games/s. A rules bug that
    // lengthens games looks exactly like a performance regression, and the two
    // want completely different diagnoses -- so check it before blaming speed.
    //
    // Actions, not decisions: eliding forced states moves decisions/game
    // without a single rule changing, so it is the wrong thing to hang a
    // rules-bug detector on.
    //
    // The band was 300..3000 — a 10x window around a measured 966, loose enough
    // that a substantial rules regression fits inside it and the guard never
    // fires. 700..1300 is roughly +/-35%, which still absorbs the board and
    // policy variance a shared runner sees while being a bound that could
    // actually be crossed.
    let apg = stats.actions_per_game();
    assert!(
        (700.0..1300.0).contains(&apg),
        "actions/game is {apg:.0}, which points at a rules bug rather than a \
         performance problem -- diagnose game length first"
    );

    assert!(
        games_per_sec >= gate,
        "M2 gate failed: {games_per_sec:.0} games/s against a floor of {gate:.0}. \
         Check actions/game ({apg:.0}) before reaching for a profiler."
    );
}
