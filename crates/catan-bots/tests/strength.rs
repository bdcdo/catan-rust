//! Coarse strength floors, with one challenger against three of the field. A
//! fair seat wins 25%. These catch a bot that stopped working; comparing bots
//! takes the `ladder` binary and far more games.

use catan_bots::bot::Kind;
use catan_bots::ladder::{self, Match};

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn untimed(challenger: Kind, field: Kind, seed: u64, games: u64) -> Match {
    Match {
        challenger,
        field,
        seed,
        games,
        time_budget: None,
    }
}

fn assert_beats(challenger: Kind, field: Kind, games: u64, floor: f64) {
    let r = ladder::run(untimed(challenger, field, 11, games), threads());
    assert_eq!(r.stalemates, 0);
    assert!(
        r.win_rate() > floor,
        "{} won {}/{} against {}, floor {floor}",
        challenger.name(),
        r.wins,
        r.games,
        field.name()
    );
}

#[test]
fn the_value_function_bot_dominates_random() {
    assert_beats(Kind::Value, Kind::Random, 80, 0.70);
}

#[test]
fn weighted_random_beats_random() {
    assert_beats(Kind::Weighted, Kind::Random, 200, 0.40);
}

#[test]
fn the_searches_dominate_random() {
    for kind in [Kind::AlphaBeta, Kind::Turn, Kind::Mcts] {
        assert_beats(kind, Kind::Random, 16, 0.70);
    }
}

#[test]
fn a_match_does_not_depend_on_the_thread_count() {
    let m = untimed(Kind::Value, Kind::Weighted, 3, 8);
    let (one, many) = (ladder::run(m, 1), ladder::run(m, 4));
    assert_eq!(one.wins, many.wins);
    assert_eq!(one.decisions_per_game, many.decisions_per_game);
}
