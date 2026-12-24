//! The reference opponent of docs/BENCHMARK.md is frozen, so its games are
//! pinned here. A change that moves them, in the bot, the rules or the boards,
//! makes a different reference: results from before it do not compare with
//! results after.

use catan_arena::board::BENCHMARK_PORTS;
use catan_arena::duel::{self, Config};
use catan_arena::game::GameOptions;
use catan_arena::policy::AgentSpec;
use catan_arena::runner::Settings;

const REFERENCE: &str = "alphabeta:depth=2";

/// Winner, victory points, turns and actions of the reference against itself,
/// one game per board.
const GAMES: [&str; 4] = [
    "3 [5,8,7,10] 75 296",
    "0 [10,5,2,5] 48 187",
    "2 [4,6,11,4] 62 245",
    "0 [10,5,5,4] 80 323",
];

#[test]
fn the_reference_opponent_plays_its_frozen_games() {
    let reference = AgentSpec::parse(REFERENCE).unwrap();
    let config = Config {
        candidate: reference.clone(),
        baseline: reference,
        settings: Settings {
            seed: 26,
            boards: GAMES.len() as u64,
            threads: 4,
            ports: BENCHMARK_PORTS,
            game: GameOptions::default(),
        },
    };
    let run = duel::run(&config, None, |_| Ok(())).unwrap();
    let played: Vec<String> = run
        .boards
        .iter()
        // The candidate is the baseline, so a board's four games are one.
        .map(|board| {
            let game = duel::game_lines(&config, board).swap_remove(0);
            format!(
                "{} {} {} {}",
                game["winner"], game["vp"], game["turns"], game["actions"]
            )
        })
        .collect();
    assert_eq!(played, GAMES);
}
