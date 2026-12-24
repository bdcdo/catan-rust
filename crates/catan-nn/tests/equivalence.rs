//! Rust against PyTorch: same file, same input, same numbers.
//!
//! The fixtures are written by `tools/ctnn_reference.py`.

use std::path::PathBuf;

use catan_nn::{Arch, Network, Observation, Output, Scratch};

const TOLERANCE: f32 = 1e-5;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn floats(name: &str) -> Vec<f32> {
    std::fs::read(fixture(name))
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn check(name: &str, arch: Arch) {
    let net = Network::load(fixture(&format!("{name}.ctnn"))).unwrap();
    assert_eq!(net.header().arch, arch);
    let input = floats(&format!("{name}.input.f32"));
    let obs = Observation::from_flat(net.header(), &input);
    let mut scratch = Scratch::default();
    let mut out = Output::default();
    // Twice: the second call runs on dirty scratch and must not notice.
    net.forward(obs, &mut scratch, &mut out);
    net.forward(obs, &mut scratch, &mut out);

    let got: Vec<f32> = out
        .policy
        .iter()
        .chain(&out.value)
        .chain(&out.aux)
        .copied()
        .collect();
    let want = floats(&format!("{name}.output.f32"));
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(&want)
        .enumerate()
        .map(|(i, (g, w))| (i, (g - w).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(
        worst.1 < TOLERANCE,
        "{name}: output {} differs by {} ({} vs {})",
        worst.0,
        worst.1,
        got[worst.0],
        want[worst.0]
    );
}

#[test]
fn gnn_matches_pytorch() {
    check("gnn", Arch::Gnn);
}

#[test]
fn mlp_matches_pytorch() {
    check("mlp", Arch::Mlp);
}

#[test]
fn writing_a_loaded_file_reproduces_it() {
    for name in ["gnn.ctnn", "mlp.ctnn"] {
        let bytes = std::fs::read(fixture(name)).unwrap();
        assert_eq!(Network::from_bytes(&bytes).unwrap().to_bytes(), bytes);
    }
}

#[test]
fn a_damaged_file_is_rejected() {
    let good = std::fs::read(fixture("gnn.ctnn")).unwrap();
    let rejects = |bytes: &[u8], why: &str| {
        let err = Network::from_bytes(bytes).err().expect(why).to_string();
        assert!(err.contains(why), "expected {why:?}, got {err:?}");
    };
    let with = |at: usize, v: u8| {
        let mut b = good.clone();
        b[at] = v;
        b
    };
    rejects(&good[..10], "shorter than the header");
    rejects(&with(0, b'X'), "bad magic");
    rejects(&with(4, 2), "unsupported version");
    rejects(&with(8, 9), "unknown architecture");
    rejects(&with(32, 9), "parameters");
    rejects(&good[..good.len() - 4], "payload");
    // One flipped bit in a weight, and one in a header field nothing else checks.
    rejects(&with(100, good[100] ^ 1), "checksum");
    rejects(&with(12, good[12] ^ 1), "checksum");
}

#[test]
fn non_finite_weights_are_rejected() {
    let good = std::fs::read(fixture("gnn.ctnn")).unwrap();
    let header = *Network::from_bytes(&good).unwrap().header();
    for bad in [f32::NAN, f32::INFINITY] {
        let mut params = vec![0.0; header.n_params() as usize];
        params[7] = bad;
        let err = Network::from_params(header, params)
            .err()
            .expect("accepted");
        assert!(err.to_string().contains("non-finite"), "{err}");
    }
}

#[test]
fn the_committed_topology_is_the_engines() {
    let committed = include_str!("../tools/topology.json");
    assert_eq!(committed, catan_nn::topology_json());
}
