use std::sync::Arc;

use catan_bots::bot::Kind;
use catan_bots::search::MctsConfig;
use catan_core::action::ACTION_SPACE;
use catan_core::policy::RandomPolicy;
use catan_core::{Board, sim::play_many};
use catan_nn::{Arch, Header, Network};
use catan_obs::{F_E, F_G, F_H, F_V, OBS_SCHEMA};
use catan_py::sim::{par_play_many, simulate_batch};
use catan_py::table::{FLAT_DIM, Settings, check_network};
use catan_py::venv::{Config, Outcome, VecEnv};
use catan_py::{BoardMode, Seat};

fn net(arch: Arch, width: u32, layers: u32) -> Network {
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
    Network::random(header, 5).unwrap()
}

fn value() -> Seat {
    Seat::Bot(Kind::Value.into())
}

fn config(num_envs: usize) -> Config {
    Config {
        num_envs,
        seed: 11,
        lineup: [Seat::Agent, Seat::Random, value(), Seat::Random],
        shuffle_seats: true,
        auto_reset: true,
        settings: Settings::default(),
        n_threads: None,
    }
}

struct Run {
    env: VecEnv,
    obs: Vec<f32>,
    mask: Vec<bool>,
    rng: u64,
}

impl Run {
    fn new(config: Config) -> Run {
        let n = config.num_envs;
        let mut run = Run {
            env: VecEnv::new(config).unwrap(),
            obs: vec![0.0; n * FLAT_DIM],
            mask: vec![false; n * ACTION_SPACE],
            rng: catan_core::rng::seed_state(99),
        };
        run.env.reset(None, &mut run.obs, &mut run.mask).unwrap();
        run
    }

    /// A uniformly chosen legal action for every env.
    fn actions(&mut self) -> Vec<i64> {
        self.mask
            .chunks(ACTION_SPACE)
            .map(|m| {
                let legal: Vec<usize> = (0..ACTION_SPACE).filter(|&i| m[i]).collect();
                assert!(!legal.is_empty(), "an observation with no legal action");
                legal[catan_core::rng::below(&mut self.rng, legal.len() as u32) as usize] as i64
            })
            .collect()
    }

    fn step(&mut self) {
        let actions = self.actions();
        self.env
            .step(&actions, &mut self.obs, &mut self.mask)
            .unwrap();
    }

    fn outcomes(&self) -> Vec<Outcome> {
        (0..self.env.num_envs())
            .map(|i| *self.env.outcome(i))
            .collect()
    }
}

#[test]
fn episodes_end_reset_and_account_for_every_point() {
    let n = 16;
    let mut run = Run::new(config(n));
    let mut points = vec![[0i32; 4]; n];
    let mut finished = 0;
    let mut agent_wins = 0;
    let mut agent_seats = std::collections::BTreeSet::new();
    for _ in 0..3_000 {
        let waiting = run.outcomes();
        run.step();
        for (i, o) in run.outcomes().into_iter().enumerate() {
            assert_eq!(o.acted_seat, waiting[i].seat);
            // The waiting seat is always the lineup's agent, in the new game too.
            assert_eq!(o.player, 0);
            for (total, delta) in points[i].iter_mut().zip(o.vp_delta) {
                *total += i32::from(delta);
            }
            assert_eq!(points[i], o.vps.map(i32::from), "vp_delta lost points");
            if o.done {
                finished += 1;
                assert!(!o.truncated);
                let w = o.winner as usize;
                assert!(o.vps[w] >= 10);
                assert_eq!(o.rewards.iter().sum::<f32>(), 1.0);
                assert_eq!(o.rewards[w], 1.0);
                assert_eq!(o.reward, o.rewards[o.acted_seat as usize]);
                if o.players[w] == 0 {
                    agent_wins += 1;
                }
                // The next game counts from zero.
                points[i] = [0; 4];
            } else {
                assert_eq!(o.rewards, [0.0; 4]);
                assert_eq!(o.players[o.seat as usize], 0);
                agent_seats.insert(o.seat);
            }
        }
        if finished >= 40 {
            break;
        }
    }
    assert!(finished >= 40, "only {finished} games finished");
    assert!(agent_wins < finished, "a random agent cannot win them all");
    assert_eq!(agent_seats.len(), 4, "shuffling never moved the agent");
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let with = |threads| {
        let mut run = Run::new(Config {
            n_threads: Some(threads),
            ..config(8)
        });
        for _ in 0..300 {
            run.step();
        }
        let outcomes = run.outcomes();
        (run.obs, run.mask, outcomes)
    };
    assert_eq!(with(1), with(8));
}

#[test]
fn an_illegal_action_moves_nothing() {
    let mut run = Run::new(config(4));
    let mut actions = run.actions();
    let illegal = run.mask[2 * ACTION_SPACE..3 * ACTION_SPACE]
        .iter()
        .position(|&m| !m)
        .unwrap();
    actions[2] = illegal as i64;
    let before = (run.obs.clone(), run.mask.clone(), run.outcomes());
    for bad in [illegal as i64, -1, ACTION_SPACE as i64] {
        actions[2] = bad;
        let err = run
            .env
            .step(&actions, &mut run.obs, &mut run.mask)
            .unwrap_err();
        assert!(err.contains("env 2"), "{err}");
        assert_eq!(before, (run.obs.clone(), run.mask.clone(), run.outcomes()));
    }
    assert!(
        run.env
            .step(&actions[..3], &mut run.obs, &mut run.mask)
            .is_err()
    );
}

#[test]
fn without_auto_reset_a_finished_env_offers_only_skip() {
    let mut run = Run::new(Config {
        lineup: [Seat::Agent, Seat::Agent, Seat::Agent, Seat::Agent],
        shuffle_seats: false,
        auto_reset: false,
        ..config(3)
    });
    let mut done = [0; 3];
    for _ in 0..20_000 {
        run.step();
        for (i, o) in run.outcomes().into_iter().enumerate() {
            done[i] += u32::from(o.done);
        }
        if done == [1; 3] {
            break;
        }
    }
    assert_eq!(done, [1; 3], "each game ends and reports exactly once");
    run.step();
    for i in 0..3 {
        let o = run.env.outcome(i);
        assert_eq!((o.done, o.seat), (false, -1));
        let mask = &run.mask[i * ACTION_SPACE..(i + 1) * ACTION_SPACE];
        assert_eq!(mask.iter().filter(|&&m| m).count(), 1);
        assert!(mask[ACTION_SPACE - 1]);
    }
    run.env.reset(None, &mut run.obs, &mut run.mask).unwrap();
    assert!((0..3).all(|i| run.env.outcome(i).seat == 0));
}

#[test]
fn explicit_seeds_replay_the_same_games() {
    // Without auto-reset: the game after this one comes from the master seed.
    let one_game = Config {
        auto_reset: false,
        ..config(3)
    };
    let mut a = Run::new(one_game.clone());
    let mut b = Run::new(Config {
        seed: 12345,
        ..one_game
    });
    for run in [&mut a, &mut b] {
        run.env
            .reset(Some(&[7, 8, 9]), &mut run.obs, &mut run.mask)
            .unwrap();
    }
    for _ in 0..500 {
        a.step();
        b.step();
        assert_eq!(a.obs, b.obs);
        assert_eq!(a.outcomes(), b.outcomes());
    }
    assert!(a.env.reset(Some(&[1]), &mut a.obs, &mut a.mask).is_err());
}

#[test]
fn a_truncated_game_has_no_winner() {
    let mut run = Run::new(Config {
        settings: Settings {
            max_actions: 40,
            ..Settings::default()
        },
        ..config(4)
    });
    for _ in 0..60 {
        run.step();
        for o in run.outcomes() {
            if o.done {
                assert!(o.truncated);
                assert_eq!(o.winner, -1);
                assert_eq!(o.rewards, [0.0; 4]);
                return;
            }
        }
    }
    panic!("no game hit a 40 action cap");
}

#[test]
fn bad_configurations_are_refused() {
    assert!(VecEnv::new(config(0)).is_err());
    assert!(
        VecEnv::new(Config {
            lineup: [Seat::Random, Seat::Random, Seat::Random, Seat::Random],
            ..config(1)
        })
        .is_err()
    );
    assert!(
        VecEnv::new(Config {
            settings: Settings {
                max_actions: 4,
                ..Settings::default()
            },
            ..config(1)
        })
        .is_err()
    );
}

#[test]
fn checkpoints_play_as_opponents() {
    for arch in [Arch::Gnn, Arch::Mlp] {
        let net = Arc::new(net(arch, 8, 2));
        check_network(&net).unwrap();
        let seat = |temperature| Seat::Net {
            net: net.clone(),
            temperature,
        };
        let mut run = Run::new(Config {
            lineup: [Seat::Agent, seat(0.0), seat(1.0), seat(1.0)],
            ..config(4)
        });
        for _ in 0..100 {
            run.step();
        }
    }
    let mut header = *net(Arch::Mlp, 4, 1).header();
    header.obs_schema += 1;
    assert!(check_network(&Network::random(header, 0).unwrap()).is_err());
}

#[test]
fn parallel_playouts_equal_the_serial_ones() {
    let board = Board::standard();
    let serial = play_many(3, 200, &board, RandomPolicy::seats);
    for threads in [1, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let parallel = pool.install(|| par_play_many(3, 200, &board, RandomPolicy::seats));
        assert_eq!(parallel, serial, "{threads} threads");
    }
}

#[test]
fn simulate_batch_is_the_engine_loop_and_tracks_players() {
    let settings = Settings {
        board: BoardMode::Standard,
        ..Settings::default()
    };
    let random = [Seat::Random, Seat::Random, Seat::Random, Seat::Random];
    let batch = simulate_batch(&random, 100, 3, false, &settings);
    assert_eq!(
        batch.stats,
        play_many(3, 100, &Board::standard(), RandomPolicy::seats)
    );
    assert_eq!(batch.player_wins, batch.stats.winners);

    let lineup = [value(), Seat::Random, Seat::Random, Seat::Random];
    let batch = simulate_batch(&lineup, 200, 1, true, &Settings::default());
    assert_eq!(batch.stats.games, 200);
    assert_eq!(batch.stats.stalemates, 0);
    assert_eq!(batch.player_wins.iter().sum::<u64>(), 200);
    assert!(
        batch.player_wins[0] > 150,
        "the value bot should crush random play, won {} of 200",
        batch.player_wins[0]
    );
}

#[test]
fn player_names_who_is_to_act_even_after_a_reset() {
    let mut run = Run::new(Config {
        lineup: [Seat::Agent, Seat::Agent, Seat::Random, Seat::Random],
        ..config(8)
    });
    // A step's `players` describes the game the action landed in: the one the
    // previous step's `seat` and `player` were talking about.
    let mut games = 0;
    for _ in 0..3_000 {
        let waiting = run.outcomes();
        run.step();
        for (o, was) in run.outcomes().into_iter().zip(waiting) {
            assert_eq!(o.players[was.seat as usize] as i8, was.player);
            assert!(o.player == 0 || o.player == 1, "not an agent's turn");
            games += u32::from(o.done);
        }
    }
    assert!(
        games > 8,
        "never checked a decision made right after a reset"
    );
}

/// Every bot and the search with a checkpoint: the games are the same on any
/// number of threads.
#[test]
fn bot_seats_do_not_depend_on_the_thread_count() {
    let net = Arc::new(net(Arch::Gnn, 8, 1));
    let searching = [
        "alphabeta:depth=1",
        "turn:node_budget=40,max_depth=3",
        "mcts:iterations=16",
    ]
    .map(|text| Seat::Bot(text.parse().unwrap()));
    let [alphabeta, turn, mcts] = searching;
    let net_search = Seat::NetSearch {
        net,
        config: MctsConfig {
            iterations: 8,
            ..MctsConfig::default()
        },
    };
    let lineups = [
        [value(), alphabeta, turn, mcts],
        [
            Seat::Bot(Kind::First.into()),
            Seat::Bot(Kind::Random.into()),
            Seat::Bot(Kind::Weighted.into()),
            net_search.clone(),
        ],
    ];
    let settings = Settings {
        max_actions: 300,
        ..Settings::default()
    };
    for lineup in &lineups {
        let play = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| simulate_batch(lineup, 4, 9, true, &settings))
        };
        assert_eq!(play(1), play(4));
    }

    let run = |threads| {
        let mut run = Run::new(Config {
            lineup: [
                Seat::Agent,
                value(),
                lineups[0][3].clone(),
                net_search.clone(),
            ],
            n_threads: Some(threads),
            ..config(4)
        });
        for _ in 0..40 {
            run.step();
        }
        (*run.env.outcome(3), run.obs, run.mask)
    };
    assert_eq!(run(1), run(4));
}
