//! Fit `ValueWeights::WIN_PROB` to who actually wins, then play the result
//! against the weights in the code.
//!
//! `cargo run --release -p catan-bots --example tune -- [games] [match-games]`
//!
//! The value head is a softmax over the four seats' weighted sums, so the fit is
//! a conditional logit: maximise the probability it gave to the winner, over
//! positions sampled from games between the current bots.

use std::sync::atomic::{AtomicU64, Ordering};

use catan_bots::bot::{AnyBot, Kind, Seated};
use catan_bots::eval::{extract, score};
use catan_bots::search::{SoIsmctsBot, TurnSearchBot};
use catan_bots::{HeuristicEvaluator, ValueWeights};
use catan_core::policy::Policy;
use catan_core::sim::{Stats, play_game};
use catan_core::{Board, GameState, LegalActions, N_PLAYERS};
use catan_obs::ObserverView;

const N: usize = ValueWeights::LEN;

/// What the value head sees of each seat from the seat to move.
type Row = [[f64; N]; N_PLAYERS];

struct Recorder {
    bot: Seated<AnyBot>,
    rows: Vec<Row>,
    rng: u64,
}

impl Policy for Recorder {
    fn choose(&mut self, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        if catan_core::rng::below(&mut self.rng, 25) == 0 {
            let view = ObserverView::of(s, s.current);
            self.rows.push(std::array::from_fn(|p| {
                let f = extract(&view, board, p);
                // The sum is linear in the weights, so one unit vector at a
                // time reads out the term each of them multiplies.
                std::array::from_fn(|k| {
                    let mut unit = [0.0; N];
                    unit[k] = 1.0;
                    score(&f, &ValueWeights::from_array(unit))
                })
            }));
        }
        self.bot.choose(s, board, la, n)
    }
}

/// Run `job(i)` for `i` in `0..count` on every core, in order of `i`.
fn parallel<T: Send>(count: u64, job: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let next = AtomicU64::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut done: Vec<(u64, T)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break out;
                        }
                        out.push((i, job(i)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a game panicked"))
            .collect()
    });
    done.sort_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, t)| t).collect()
}

/// One game's sampled positions and its winner.
fn sample(i: u64) -> (Vec<Row>, usize) {
    let board = Board::shuffled(i);
    let mut table: [_; N_PLAYERS] = std::array::from_fn(|p| {
        let seed = i * 4 + p as u64 + 1;
        // Mostly the bot that will use the weights, some of the greedy one.
        let kind = if (i + p as u64).is_multiple_of(3) {
            Kind::Value
        } else {
            Kind::Turn
        };
        Recorder {
            bot: Seated(kind.build(seed)),
            rows: Vec::new(),
            rng: catan_core::rng::seed_state(seed ^ 0x5eed),
        }
    });
    let outcome = play_game(i, &board, &mut table, &mut Stats::default());
    let rows = table.into_iter().flat_map(|r| r.rows).collect();
    (rows, outcome.winner.expect("a finished game") as usize)
}

/// Mean negative log-likelihood of the winners, and its gradient.
fn loss(data: &[(Row, usize)], w: &[f64; N]) -> (f64, [f64; N]) {
    let mut total = 0.0;
    let mut grad = [0.0; N];
    for (row, winner) in data {
        let z: [f64; N_PLAYERS] =
            std::array::from_fn(|p| row[p].iter().zip(w).map(|(x, w)| x * w).sum());
        let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp = z.map(|z| (z - top).exp());
        let sum: f64 = exp.iter().sum();
        total -= (exp[*winner] / sum).ln();
        for p in 0..N_PLAYERS {
            let err = exp[p] / sum - f64::from(p == *winner);
            for k in 0..N {
                grad[k] += err * row[p][k];
            }
        }
    }
    let n = data.len() as f64;
    (total / n, grad.map(|g| g / n))
}

/// Full-batch Adam over columns scaled to unit spread. The problem is convex.
fn fit(data: &[(Row, usize)]) -> [f64; N] {
    let scale: [f64; N] = std::array::from_fn(|k| {
        let square: f64 = data
            .iter()
            .flat_map(|(r, _)| r.iter())
            .map(|x| x[k] * x[k])
            .sum();
        let rms = (square / (data.len() * N_PLAYERS) as f64).sqrt();
        if rms > 0.0 { rms } else { 1.0 }
    });
    let scaled: Vec<(Row, usize)> = data
        .iter()
        .map(|&(row, w)| (row.map(|x| std::array::from_fn(|k| x[k] / scale[k])), w))
        .collect();
    let (mut w, mut m, mut v) = ([0.0; N], [0.0; N], [0.0; N]);
    for step in 1..=600 {
        let (_, g) = loss(&scaled, &w);
        for k in 0..N {
            // A light ridge keeps terms the data says nothing about near zero.
            let g = g[k] + 1e-4 * w[k];
            m[k] = 0.9 * m[k] + 0.1 * g;
            v[k] = 0.999 * v[k] + 0.001 * g * g;
            let (m, v) = (
                m[k] / (1.0 - 0.9f64.powi(step)),
                v[k] / (1.0 - 0.999f64.powi(step)),
            );
            w[k] -= 0.02 * m / (v.sqrt() + 1e-8);
        }
    }
    std::array::from_fn(|k| w[k] / scale[k])
}

/// Win rate of one seat playing `new` against three playing `old`.
fn duel(kind: Kind, new: ValueWeights, old: ValueWeights, games: u64) -> f64 {
    let wins = parallel(games, |i| {
        let seat = (i % 4) as usize;
        // Boards and seeds the fit never saw.
        let board = Board::shuffled(1_000_000 + i / 4);
        let mut table: [_; N_PLAYERS] = std::array::from_fn(|p| {
            let weights = if p == seat { new } else { old };
            let eval = HeuristicEvaluator { weights };
            let seed = 1_000_000 + i * 4 + p as u64;
            Seated(match kind {
                Kind::Turn => AnyBot::Turn(TurnSearchBot::new(seed, eval)),
                _ => AnyBot::Mcts(SoIsmctsBot::new(seed, eval)),
            })
        });
        let outcome = play_game(1_000_000 + i, &board, &mut table, &mut Stats::default());
        u64::from(outcome.winner == Some(seat as u8))
    });
    wins.iter().sum::<u64>() as f64 / games as f64
}

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("a number"));
    let games: u64 = args.next().unwrap_or(8000);
    let matches: u64 = args.next().unwrap_or(1000);

    let played = parallel(games, sample);
    // Split by game, so no game is on both sides.
    let split = |held_out: bool| -> Vec<(Row, usize)> {
        played
            .iter()
            .enumerate()
            .filter(|(i, _)| i.is_multiple_of(5) == held_out)
            .flat_map(|(_, (rows, winner))| rows.iter().map(|&r| (r, *winner)))
            .collect()
    };
    let (train, test) = (split(false), split(true));
    let fitted = fit(&train);
    let old = ValueWeights::WIN_PROB;

    println!(
        "{games} games, {} positions to fit, {} held out",
        train.len(),
        test.len()
    );
    println!(
        "held-out log-loss: current {:.4}, fitted {:.4}, uniform {:.4}",
        loss(&test, &old.to_array()).0,
        loss(&test, &fitted).0,
        4f64.ln()
    );
    for (name, (was, is)) in ValueWeights::NAMES
        .iter()
        .zip(old.to_array().iter().zip(fitted))
    {
        println!("{name:>24} {was:>8.3} -> {is:>8.3}");
    }
    let fitted = ValueWeights::from_array(fitted);
    for kind in [Kind::Turn, Kind::Mcts] {
        let rate = duel(kind, fitted, old, matches);
        println!(
            "{} fitted vs 3x current: {:.1}% of {matches} (fair 25.0)",
            kind.name(),
            100.0 * rate
        );
    }
}
