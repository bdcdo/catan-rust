//! One forward pass, one position, one core: `cargo bench -p catan-nn`.
//!
//! The weights and features are random, which changes nothing about the cost:
//! no kernel here branches on a value.

use std::hint::black_box;

use catan_nn::{Arch, Header, Network, Observation, Output, Scratch};
use criterion::{Criterion, criterion_group, criterion_main};

fn forward(c: &mut Criterion) {
    let mut g = c.benchmark_group("forward");
    for (name, arch, width, layers) in [
        ("gnn_64x6", Arch::Gnn, 64, 6),
        ("gnn_72x6", Arch::Gnn, 72, 6),
        ("mlp_256x2", Arch::Mlp, 256, 2),
    ] {
        // The feature counts of `catan-obs`, which this crate does not depend on.
        let header = Header {
            arch,
            obs_schema: 1,
            f_hex: 19,
            f_vertex: 25,
            f_edge: 6,
            f_global: 190,
            width,
            layers,
            aux_dim: 16,
        };
        let net = Network::random(header, 7).unwrap();
        let input: Vec<f32> = (0..header.flat_input())
            .map(|i| (i % 7) as f32 / 7.0)
            .collect();
        let obs = Observation::from_flat(&header, &input);
        let mut scratch = Scratch::default();
        let mut out = Output::default();
        g.bench_function(name, |b| {
            b.iter(|| {
                net.forward(black_box(obs), &mut scratch, &mut out);
                black_box(&out);
            })
        });
    }
    g.finish();
}

criterion_group!(benches, forward);
criterion_main!(benches);
