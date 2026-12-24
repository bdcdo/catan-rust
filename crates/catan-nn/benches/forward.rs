//! One forward pass, one position, one core: `cargo bench -p catan-nn`.
//!
//! The weights are random, which changes nothing about the cost. The features
//! are as sparse as a real observation's, which does: a lone row skips zeros.

use std::hint::black_box;

use catan_nn::{Arch, Header, Network, Observation, Output, Scratch};
use catan_obs::{F_E, F_G, F_H, F_V, OBS_SCHEMA};
use criterion::{Criterion, criterion_group, criterion_main};

fn forward(c: &mut Criterion) {
    let mut g = c.benchmark_group("forward");
    for (name, arch, width, layers) in [
        ("gnn_64x6", Arch::Gnn, 64, 6),
        ("gnn_72x6", Arch::Gnn, 72, 6),
        ("mlp_256x2", Arch::Mlp, 256, 2),
    ] {
        let header = Header {
            arch,
            obs_schema: OBS_SCHEMA,
            f_hex: F_H as u32,
            f_vertex: F_V as u32,
            f_edge: F_E as u32,
            f_global: F_G as u32,
            width,
            layers,
            aux_dim: 16,
        };
        let net = Network::random(header, 7).unwrap();
        // About one feature in six is set, as in the observations of real games.
        let input: Vec<f32> = (0..header.flat_input())
            .map(|i| if i % 11 < 2 { 0.5 } else { 0.0 })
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
