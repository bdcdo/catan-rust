//! `cargo run --release -p catan-bots --bin ladder -- [--games N] [--seed S]
//! [--threads T] [--budget-ms B] [challenger:field ...]`
//!
//! With no pairs, every rung plays every rung below it. `--budget-ms` gives
//! alpha-beta and MCTS that much time per decision instead of their fixed depth
//! and iteration counts.

use std::time::Duration;

use catan_bots::bot::Kind;
use catan_bots::ladder;

fn kind(name: &str) -> Kind {
    Kind::ALL
        .into_iter()
        .find(|k| k.name() == name)
        .unwrap_or_else(|| panic!("unknown bot {name}; one of {:?}", Kind::ALL.map(Kind::name)))
}

fn main() {
    let (mut games, mut seed) = (400u64, 1u64);
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut pairs = Vec::new();
    let mut time_budget = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || {
            args.next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or_else(|| panic!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--games" => games = number(),
            "--seed" => seed = number(),
            "--budget-ms" => time_budget = Some(Duration::from_millis(number())),
            "--threads" => threads = number() as usize,
            pair => {
                let (a, b) = pair
                    .split_once(':')
                    .unwrap_or_else(|| panic!("expected challenger:field, got {pair}"));
                pairs.push((kind(a), kind(b)));
            }
        }
    }
    if pairs.is_empty() {
        for (i, &challenger) in Kind::ALL.iter().enumerate() {
            pairs.extend(Kind::ALL[..i].iter().map(|&field| (challenger, field)));
        }
    }

    println!(
        "| challenger | field (x3) | games | win % | Wilson 95% | decisions/game | ms/game | \
         challenger ms/decision | field ms/decision |"
    );
    println!("|---|---|---:|---:|---|---:|---:|---:|---:|");
    for (challenger, field) in pairs {
        let r = ladder::run(
            ladder::Match {
                challenger,
                field,
                seed,
                games,
                time_budget,
            },
            threads,
        );
        let (lo, hi) = r.wilson95();
        assert_eq!(r.stalemates, 0, "a game hit the action cap");
        println!(
            "| {} | {} | {} | {:.1} | {:.1}-{:.1} | {:.0} | {:.1} | {:.3} | {:.3} |",
            challenger.name(),
            field.name(),
            r.games,
            100.0 * r.win_rate(),
            100.0 * lo,
            100.0 * hi,
            r.decisions_per_game,
            r.per_game.as_secs_f64() * 1e3,
            r.challenger_per_decision.as_secs_f64() * 1e3,
            r.field_per_decision.as_secs_f64() * 1e3,
        );
    }
}
