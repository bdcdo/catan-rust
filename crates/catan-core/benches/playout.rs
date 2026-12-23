//! The headline benchmark.
//!
//! Throughput is reported in **actions**, not games. Games/s conflates engine
//! speed with policy strength: a stronger agent finishes in fewer turns and
//! makes games/s rise without a line of the engine changing. Actions rather
//! than decisions because this measures engine work, and a forced position
//! costs `generate` and `apply` like any other.

use catan_core::board::Board;
use catan_core::policy::RandomPolicy;
use catan_core::sim;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

/// Actions in a fixed batch of games, measured once so the throughput figure is
/// right rather than assumed.
fn actions_in(seed: u64, games: u64) -> u64 {
    let board = Board::standard();
    sim::play_many(seed, games, &board, RandomPolicy::seats).actions
}

fn bench_playout(c: &mut Criterion) {
    const GAMES: u64 = 64;
    const SEED: u64 = 20240101;

    let board = Board::standard();
    let actions = actions_in(SEED, GAMES);

    let mut g = c.benchmark_group("playout");
    g.sample_size(20);

    g.throughput(Throughput::Elements(actions));
    g.bench_function("random_4p_actions", |b| {
        b.iter(|| {
            sim::play_many(
                black_box(SEED),
                black_box(GAMES),
                &board,
                RandomPolicy::seats,
            )
        })
    });

    // The same work, reported per game, so the M2 gate figure is directly
    // readable next to the actions number it should be judged by.
    g.throughput(Throughput::Elements(GAMES));
    g.bench_function("random_4p_games", |b| {
        b.iter(|| {
            sim::play_many(
                black_box(SEED),
                black_box(GAMES),
                &board,
                RandomPolicy::seats,
            )
        })
    });
    g.finish();
}

criterion_group!(benches, bench_playout);
criterion_main!(benches);
