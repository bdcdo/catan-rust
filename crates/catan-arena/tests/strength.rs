//! Coarse strength floors for the bots, with one challenger against three of
//! the field. A fair seat wins 25%. These catch a bot that stopped working;
//! comparing bots takes the `catan-arena` binary and far more games.

use catan_arena::board::BENCHMARK_PORTS;
use catan_arena::duel::{self, Config, Summary};
use catan_arena::game::GameOptions;
use catan_arena::policy::AgentSpec;
use catan_arena::runner::Settings;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn play(candidate: &str, baseline: &str, boards: u64, threads: usize) -> Summary {
    let config = Config {
        candidate: AgentSpec::parse(candidate).unwrap(),
        baseline: AgentSpec::parse(baseline).unwrap(),
        settings: Settings {
            seed: 11,
            boards,
            threads,
            ports: BENCHMARK_PORTS,
            game: GameOptions::default(),
        },
    };
    let run = duel::run(&config, None, |_| Ok(())).unwrap();
    duel::summarize(&run, config.settings.seed).expect("no board was dropped")
}

fn assert_beats(candidate: &str, baseline: &str, boards: u64, floor: f64) {
    let s = play(candidate, baseline, boards, threads());
    assert_eq!(s.truncated, 0);
    assert!(
        s.win_rate > floor,
        "{candidate} won {:.3} of {} games against {baseline}, floor {floor}",
        s.win_rate,
        s.games
    );
}

#[test]
fn the_value_function_bot_dominates_random() {
    assert_beats("value", "random", 20, 0.70);
}

#[test]
fn weighted_random_beats_random() {
    assert_beats("weighted", "random", 50, 0.40);
}

#[test]
fn the_searches_dominate_random() {
    for bot in ["alphabeta", "turn", "mcts"] {
        assert_beats(bot, "random", 4, 0.70);
    }
}

#[test]
fn searching_seats_do_not_depend_on_the_thread_count() {
    for bot in ["value", "mcts:iterations=16"] {
        let played = |threads| {
            let s = play(bot, "weighted", 4, threads);
            (s.wins_by_seat, s.decisions, s.mean_vp.to_bits())
        };
        assert_eq!(played(1), played(4), "{bot}");
    }
}
