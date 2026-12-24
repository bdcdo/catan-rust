//! IS-MCTS over a `VecEnv`: the batched path against the local one.

use std::sync::Arc;

use catan_bots::search::MctsConfig;
use catan_core::action::ACTION_SPACE;
use catan_nn::{Network, Observation, Output, Scratch};
use catan_py::Seat;
use catan_py::table::{FLAT_DIM, Settings, encoder_header};
use catan_py::venv::{Config, Judge, VecEnv};

const ENVS: usize = 6;
const CONFIG: MctsConfig = MctsConfig {
    iterations: 24,
    time_budget: None,
    c_puct: 1.5,
};
const SEED: u64 = 4;

fn net() -> Arc<Network> {
    let header = encoder_header(catan_nn::Arch::Gnn, 8, 1, 16);
    Arc::new(Network::random(header, 5).unwrap())
}

/// What `evaluator(flat)` does in Python, one row at a time.
fn evaluate(net: &Network, flat: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (mut scratch, mut out) = (Scratch::default(), Output::default());
    let (mut policy, mut value) = (Vec::new(), Vec::new());
    for row in flat.chunks_exact(FLAT_DIM) {
        let obs = Observation::from_flat(net.header(), row);
        net.forward(obs, &mut scratch, &mut out);
        policy.extend_from_slice(&out.policy);
        value.extend_from_slice(&out.value);
    }
    (policy, value)
}

struct Run {
    env: VecEnv,
    obs: Vec<f32>,
    mask: Vec<bool>,
}

/// Games some way past the opening, with every seat an agent.
fn run(n_threads: Option<usize>) -> Run {
    let env = VecEnv::new(Config {
        num_envs: ENVS,
        seed: 11,
        lineup: [Seat::Agent, Seat::Agent, Seat::Agent, Seat::Agent],
        shuffle_seats: false,
        auto_reset: true,
        settings: Settings::default(),
        n_threads,
    })
    .unwrap();
    let mut run = Run {
        env,
        obs: vec![0.0; ENVS * FLAT_DIM],
        mask: vec![false; ENVS * ACTION_SPACE],
    };
    run.env.reset(None, &mut run.obs, &mut run.mask).unwrap();
    let mut rng = catan_core::rng::seed_state(99);
    for _ in 0..60 {
        let actions: Vec<i64> = run
            .mask
            .chunks(ACTION_SPACE)
            .map(|m| {
                let legal: Vec<usize> = (0..ACTION_SPACE).filter(|&i| m[i]).collect();
                legal[catan_core::rng::below(&mut rng, legal.len() as u32) as usize] as i64
            })
            .collect();
        run.env.step(&actions, &mut run.obs, &mut run.mask).unwrap();
    }
    run
}

const ROWS: [usize; ENVS] = [0, 1, 2, 3, 4, 5];

#[test]
fn visits_are_the_simulations_spread_over_legal_actions() {
    let run = run(None);
    for judge in [Judge::Heuristic, Judge::Net(net())] {
        let visits = run.env.search(&ROWS, CONFIG, SEED, judge).unwrap();
        for (row, mask) in visits
            .chunks(ACTION_SPACE)
            .zip(run.mask.chunks(ACTION_SPACE))
        {
            assert_eq!(row.iter().sum::<f32>(), CONFIG.iterations as f32);
            assert!(row.iter().zip(mask).all(|(&n, &legal)| legal || n == 0.0));
        }
    }
    assert!(
        run.env
            .search(&[ENVS], CONFIG, SEED, Judge::Heuristic)
            .is_err()
    );
}

#[test]
fn batching_changes_neither_the_trees_nor_with_the_threads() {
    let net = net();
    let run_wide = run(None);
    let local = run_wide
        .env
        .search(&ROWS, CONFIG, SEED, Judge::Net(net.clone()))
        .unwrap();
    let single = run(Some(1))
        .env
        .search(&ROWS, CONFIG, SEED, Judge::Net(net.clone()))
        .unwrap();
    assert_eq!(local, single, "one thread");

    let mut batches = Vec::new();
    let batched = run_wide
        .env
        .search_batched(&ROWS, CONFIG, SEED, |flat| {
            batches.push(flat.clone());
            Ok::<_, String>(evaluate(&net, &flat))
        })
        .unwrap();
    assert_eq!(local, batched);

    // The first question of every search is the decision itself, as the
    // policy is shown it: same view, same card counting.
    assert_eq!(batches[0], run_wide.obs);
    assert!(batches.iter().all(|b| b.len() <= ENVS * FLAT_DIM));
    assert!(
        batches.len() < 2 * CONFIG.iterations as usize,
        "batches of one"
    );

    // A subset keeps each row's own seed, so it finds the same tree.
    let one = run_wide
        .env
        .search(&[3], CONFIG, SEED, Judge::Net(net.clone()))
        .unwrap();
    assert_eq!(one, local[3 * ACTION_SPACE..4 * ACTION_SPACE]);
}

#[test]
fn a_failing_evaluator_is_reported_and_leaves_the_env_usable() {
    let mut run = run(None);
    let net = net();
    let mut calls = 0;
    let failed = run.env.search_batched(&ROWS, CONFIG, SEED, |flat| {
        calls += 1;
        if calls == 3 {
            return Err("out of memory".to_string());
        }
        Ok(evaluate(&net, &flat))
    });
    assert_eq!(failed, Err("out of memory".to_string()));
    assert_eq!(calls, 3, "asked again after failing");

    let nan = run.env.search_batched(&ROWS, CONFIG, SEED, |flat| {
        let rows = flat.len() / FLAT_DIM;
        Ok::<_, String>((vec![f32::NAN; rows * ACTION_SPACE], vec![0.0; rows * 4]))
    });
    assert!(nan.unwrap_err().contains("NaN"));

    let actions: Vec<i64> = run
        .mask
        .chunks(ACTION_SPACE)
        .map(|m| m.iter().position(|&m| m).unwrap() as i64)
        .collect();
    run.env.step(&actions, &mut run.obs, &mut run.mask).unwrap();
}
