//! Micro-benchmarks for the primitives the playout loop is made of.
//!
//! `apply` is split by action kind on purpose: a regression that only touches
//! one branch is invisible in an aggregate number.

mod common;

use catan_core::action::*;
use catan_core::legal::{select_bit_u64, select_bit_u64_portable, select_bit_u128};
use catan_core::rng::{next_u32, seed_state};
use catan_core::rules;
use catan_core::state::{GameState, Phase};
use common::Corpus;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_generate(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let mut g = c.benchmark_group("generate");
    g.throughput(Throughput::Elements(1));

    for (name, s) in [
        ("setup", corpus.phase(Phase::SetupSettlement)),
        ("setup_road", corpus.phase(Phase::SetupRoad)),
        ("roll", corpus.phase(Phase::Roll)),
        ("discard", corpus.phase(Phase::Discard)),
        ("move_robber", corpus.phase(Phase::MoveRobber)),
        ("main_early", corpus.turn(8)),
        ("main_mid", corpus.turn(40)),
        ("main_late", corpus.turn(70)),
        ("main_endgame", corpus.turn(140)),
    ] {
        g.bench_function(name, |b| b.iter(|| rules::generate(black_box(&s))));
    }
    g.finish();
}

fn bench_count_select(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let s = corpus.turn(40);
    let la = corpus.legal(&s);
    let n = la.count().max(1);

    let mut g = c.benchmark_group("count_select");
    g.bench_function("count", |b| b.iter(|| black_box(&la).count()));
    g.bench_function("select_all", |b| {
        b.iter(|| {
            let la = black_box(&la);
            let mut acc = 0u32;
            for k in 0..n {
                acc = acc.wrapping_add(la.select(k).0 as u32);
            }
            acc
        })
    });

    // The pdep path against the portable fallback, on the same inputs.
    //
    // k varies with the mask: at k = 0 the portable loop body never runs, so a
    // fixed k = 0 would compare pdep against nothing and report a dead heat.
    let mut rng = seed_state(9);
    let cases: Vec<(u64, u32)> = (0..256)
        .map(|_| ((next_u32(&mut rng) as u64) << 32) | next_u32(&mut rng) as u64)
        .filter(|&m| m != 0)
        .map(|m| {
            let k = m.count_ones() - 1; // worst case for the portable path
            (m, k)
        })
        .collect();
    g.bench_function("select_bit_u64", |b| {
        b.iter(|| {
            let mut acc = 0u32;
            for &(m, k) in black_box(&cases) {
                acc ^= select_bit_u64(m, k);
            }
            acc
        })
    });
    g.bench_function("select_bit_u64_portable", |b| {
        b.iter(|| {
            let mut acc = 0u32;
            for &(m, k) in black_box(&cases) {
                acc ^= select_bit_u64_portable(m, k);
            }
            acc
        })
    });
    g.bench_function("select_bit_u128", |b| {
        b.iter(|| {
            let mut acc = 0u32;
            for &(m, k) in black_box(&cases) {
                let wide = (m as u128) | ((m as u128) << 64);
                acc ^= select_bit_u128(wide, k);
            }
            acc
        })
    });
    g.finish();
}

fn bench_apply(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let mut g = c.benchmark_group("apply");
    g.throughput(Throughput::Elements(1));

    for kind in 0..N_KINDS as u8 {
        let Some((s, a)) = corpus.kind(kind) else {
            continue;
        };
        g.bench_function(KIND_NAMES[kind as usize], |b| {
            b.iter(|| {
                let mut next = black_box(s);
                rules::apply(&mut next, &corpus.board, black_box(a));
                next
            })
        });
    }
    g.finish();
}

fn bench_production(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let s = corpus.turn(40);
    let mut g = c.benchmark_group("production");
    g.bench_function("distribute", |b| {
        b.iter(|| {
            let mut next = black_box(s);
            // 8 is a two-hex number on the standard board.
            rules::production::distribute(&mut next, &corpus.board, 8);
            next
        })
    });
    g.finish();
}

fn bench_longest_road(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let late = corpus.turn(70);
    let mut g = c.benchmark_group("longest_road");

    // The seat with the most roads, which is the worst case actually reachable.
    let p = (0..catan_core::state::N_PLAYERS)
        .max_by_key(|&p| late.players[p].roads.count_ones())
        .unwrap();
    let ps = late.players[p];
    let cut = rules::longest_road::cut_vertices(&late, p);
    g.bench_function("recompute_busiest", |b| {
        b.iter(|| {
            rules::longest_road::longest_road(
                black_box(ps.roads),
                black_box(ps.road_ends),
                black_box(cut),
            )
        })
    });
    g.finish();
}

fn bench_state_copy(c: &mut Criterion) {
    let corpus = Corpus::build(20240101);
    let s = corpus.turn(40);
    let mut g = c.benchmark_group("state");
    // Pre-validates the M4 search cost: this is the whole reason there is no
    // undo machinery in the crate.
    g.bench_function("copy", |b| {
        b.iter(|| {
            let t: GameState = black_box(s);
            black_box(t)
        })
    });
    g.bench_function("fingerprint", |b| b.iter(|| black_box(&s).fingerprint()));
    g.finish();
}

criterion_group!(
    benches,
    bench_generate,
    bench_count_select,
    bench_apply,
    bench_production,
    bench_longest_road,
    bench_state_copy,
);
criterion_main!(benches);
