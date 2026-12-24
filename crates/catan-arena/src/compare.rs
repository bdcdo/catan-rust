//! Four different players at one table, in every seating order.
//!
//! Each board is played 24 times, once per assignment of the players to the
//! seats, on the same dice and development cards. Rotating alone would keep who
//! moves after whom; the 24 orders average that out too. As in a duel, policy
//! randomness belongs to the seat, so four copies of one agent score exactly
//! 25% each.
//!
//! A failed seat loses the game and is placed last; nobody is credited with the
//! win. Dropping the board instead would let an agent shed a bad position by
//! crashing.

use std::ops::ControlFlow;

use catan_core::policy::Policy;
use catan_core::state::N_PLAYERS;
use serde_json::{Value, json};

use crate::board::benchmark_board;
use crate::game::{GameRecord, Player};
use crate::policy::AgentSpec;
use crate::rating::{self, BoardRankings, Ranking, placements};
use crate::runner::{Settings, play_boards, play_table, player};
use crate::seed::{Stream, derive};
use crate::stats::{self, BOOTSTRAP_SAMPLES, Interval};

/// Refits of the ratings over resampled boards.
const RATING_SAMPLES: usize = 1_000;

/// Games per board: the ways to seat four players.
pub const N_ORDERS: usize = 24;

#[derive(Clone, Debug)]
pub struct Config {
    pub players: [AgentSpec; N_PLAYERS],
    pub settings: Settings,
}

/// Every seating order: `order[seat]` is the player in that seat.
pub fn orders() -> [[usize; N_PLAYERS]; N_ORDERS] {
    let mut out = [[0; N_PLAYERS]; N_ORDERS];
    let mut n = 0;
    for code in 0..256usize {
        let order: [usize; N_PLAYERS] = std::array::from_fn(|seat| (code >> (6 - 2 * seat)) & 3);
        if (0..N_PLAYERS).all(|p| order.contains(&p)) {
            out[n] = order;
            n += 1;
        }
    }
    out
}

/// The games of one board, in the order of [`orders`].
#[derive(Clone, Debug)]
pub struct BoardResult {
    pub index: u64,
    pub games: Vec<GameRecord>,
}

impl AsRef<[GameRecord]> for BoardResult {
    fn as_ref(&self) -> &[GameRecord] {
        &self.games
    }
}

/// Play the comparison between `config.players`. `each` is called after every
/// board with the boards so far.
pub fn run(
    config: &Config,
    each: impl FnMut(&[BoardResult]) -> Result<(), String>,
) -> Result<Vec<BoardResult>, String> {
    let seats = |p: usize, seed: u64| player(&config.players[p], seed);
    run_with(config, seats, each)
}

/// [`run`] with any policy type in the seats: `seats(player, seed)` builds
/// player `player`, and `config.players` is not read.
pub fn run_with<P: Policy>(
    config: &Config,
    seats: impl Fn(usize, u64) -> Result<Player<P>, String> + Sync,
    mut each: impl FnMut(&[BoardResult]) -> Result<(), String>,
) -> Result<Vec<BoardResult>, String> {
    let Settings {
        seed, ports, game, ..
    } = config.settings;
    let play = |index: u64| -> Result<BoardResult, String> {
        let board = benchmark_board(derive(seed, Stream::Board, index)).with_port_layout(ports);
        let game_seed = derive(seed, Stream::Game, index);
        let mut games = Vec::with_capacity(N_ORDERS);
        for (i, order) in orders().iter().enumerate() {
            let id = format!("b{index}-o{i}");
            games.push(play_table(&id, game_seed, &board, game, |seat, seed| {
                seats(order[seat], seed)
            })?);
        }
        Ok(BoardResult { index, games })
    };

    let mut boards = Vec::new();
    play_boards(&config.settings, &play, |board| {
        boards.push(board);
        each(&boards)?;
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(boards)
}

/// The finishing order of a game by player, or `None` for a game cut at the
/// turn limit. Failed seats share the last places.
fn ranking(game: &GameRecord, order: &[usize; N_PLAYERS]) -> Option<Ranking> {
    if game.failures.is_empty() {
        return Some(rating::finishing_order(game.winner?, &game.vp, order));
    }
    let failed = game.failed();
    let seats = 0..N_PLAYERS;
    let mut groups = rating::by_points(seats.clone().filter(|&s| !failed[s]), &game.vp, order);
    let mut last: Vec<usize> = seats.filter(|&s| failed[s]).map(|s| order[s]).collect();
    last.sort_unstable();
    groups.push(last);
    Some(groups)
}

#[derive(Clone, Debug)]
pub struct PlayerSummary {
    pub wins: u64,
    pub win_rate: f64,
    pub win_interval: Interval,
    /// Win rate minus the first player's, board by board.
    pub versus_first: f64,
    pub versus_first_interval: Interval,
    pub mean_vp: f64,
    /// Share of ranked games in each place, 1st to 4th.
    pub placements: [f64; N_PLAYERS],
    /// Plackett-Luce, with the first player at zero.
    pub rating: f64,
    pub rating_interval: Interval,
    pub forfeits: u64,
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub boards: u64,
    pub games: u64,
    pub truncated: u64,
    pub players: [PlayerSummary; N_PLAYERS],
}

/// The statistics of a run of at least one board.
pub fn summarize(boards: &[BoardResult], seed: u64) -> Summary {
    assert!(!boards.is_empty(), "nothing to summarize");
    let seating = orders();
    let mut wins = vec![[0.0; N_PLAYERS]; boards.len()];
    let mut vp = [0.0; N_PLAYERS];
    let mut places = [[0.0; N_PLAYERS]; N_PLAYERS];
    let mut forfeits = [0u64; N_PLAYERS];
    let (mut truncated, mut ranked, mut scored) = (0, 0u64, 0u64);
    let mut rankings = BoardRankings::default();

    for (b, board) in boards.iter().enumerate() {
        let mut mine = Vec::new();
        for (game, order) in board.games.iter().zip(&seating) {
            if let Some(winner) = game.winner {
                wins[b][order[winner as usize]] += 1.0;
            }
            if !game.failures.is_empty() {
                for (seat, failed) in game.failed().into_iter().enumerate() {
                    forfeits[order[seat]] += u64::from(failed);
                }
            } else {
                truncated += u64::from(game.truncated());
                scored += 1;
                for (seat, &player) in order.iter().enumerate() {
                    vp[player] += game.vp[seat] as f64;
                }
            }
            if let Some(result) = ranking(game, order) {
                ranked += 1;
                for (player, total) in places.iter_mut().enumerate() {
                    for (slot, share) in total.iter_mut().zip(placements(&result, player)) {
                        *slot += share;
                    }
                }
                mine.push(result);
            }
        }
        rankings.push(mine);
    }

    let games = (boards.len() * N_ORDERS) as u64;
    let boot = derive(seed, Stream::Bootstrap, 0);
    let ratings = |drawn: &[usize]| rankings.fit(N_PLAYERS, drawn, 0);
    let all: Vec<usize> = (0..boards.len()).collect();
    let fitted = ratings(&all);
    // One set of refits serves the four intervals: the same boards are drawn
    // for each player.
    let refits = stats::resample(boards.len(), RATING_SAMPLES, boot, ratings);

    let players = std::array::from_fn(|p| {
        let ratio = |value: &dyn Fn(&[f64; N_PLAYERS]) -> f64| {
            let clusters: Vec<(f64, f64)> =
                wins.iter().map(|w| (value(w), N_ORDERS as f64)).collect();
            stats::bootstrap_ratio(&clusters, BOOTSTRAP_SAMPLES, boot)
        };
        let total: f64 = wins.iter().map(|w| w[p]).sum();
        let first: f64 = wins.iter().map(|w| w[0]).sum();
        PlayerSummary {
            wins: total as u64,
            win_rate: total / games as f64,
            win_interval: ratio(&|w| w[p]),
            versus_first: (total - first) / games as f64,
            versus_first_interval: ratio(&|w| w[p] - w[0]),
            mean_vp: vp[p] / scored.max(1) as f64,
            placements: places[p].map(|x| x / ranked.max(1) as f64),
            rating: fitted[p],
            rating_interval: stats::percentile_interval(refits.iter().map(|r| r[p]).collect()),
            forfeits: forfeits[p],
        }
    });

    Summary {
        boards: boards.len() as u64,
        games,
        truncated,
        players,
    }
}

/// One line per game, for the record of a run.
pub fn game_lines(config: &Config, board: &BoardResult) -> Vec<Value> {
    board
        .games
        .iter()
        .zip(orders())
        .map(|(game, order)| {
            let mut line = game.to_json();
            line["board"] = json!(board.index);
            line["run_seed"] = json!(config.settings.seed);
            line["ports"] = json!(config.settings.ports.name());
            line["seats"] = json!(order);
            line
        })
        .collect()
}

/// A run with built-in players only, for the tests.
#[cfg(test)]
fn builtin(players: [crate::policy::BuiltinKind; N_PLAYERS], boards: u64) -> Summary {
    let config = Config {
        players: players.map(AgentSpec::Builtin),
        settings: Settings {
            seed: 11,
            boards,
            threads: 2,
            ports: catan_core::PortLayout::Classic,
            game: crate::game::GameOptions::default(),
        },
    };
    summarize(&run(&config, |_| Ok(())).unwrap(), config.settings.seed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::SeatFailure;
    use crate::policy::BuiltinKind::{Random, Weighted};

    #[test]
    fn the_orders_are_the_24_permutations() {
        let all = orders();
        for (i, order) in all.iter().enumerate() {
            let mut sorted = *order;
            sorted.sort_unstable();
            assert_eq!(sorted, [0, 1, 2, 3]);
            assert!(!all[..i].contains(order));
        }
    }

    #[test]
    fn four_copies_of_one_agent_split_exactly() {
        let summary = builtin([Random; N_PLAYERS], 6);
        assert_eq!(summary.games, 144);
        for player in &summary.players {
            assert_eq!(player.win_rate, 0.25);
            assert_eq!(player.versus_first, 0.0);
            assert!(player.rating.abs() < 1e-6);
        }
    }

    #[test]
    fn the_stronger_player_stands_out() {
        let summary = builtin([Random, Weighted, Random, Random], 12);
        let strong = &summary.players[1];
        assert!(strong.versus_first_interval.low > 0.0, "{strong:?}");
        assert!(strong.rating_interval.low > 0.0, "{strong:?}");
        assert!(strong.placements[0] > summary.players[0].placements[0]);
    }

    #[test]
    fn a_failed_seat_is_placed_last() {
        let game = GameRecord {
            winner: None,
            vp: [9, 4, 6, 4],
            turns: 1,
            moves: 1,
            actions: 1,
            failures: vec![SeatFailure {
                seat: 0,
                n: None,
                code: "ended".into(),
                by_agent: false,
                message: String::new(),
            }],
            timing: Default::default(),
            open_hand: [false; N_PLAYERS],
        };
        let order = ranking(&game, &[3, 2, 1, 0]).unwrap();
        assert_eq!(order, vec![vec![1], vec![0, 2], vec![3]]);
        // Two failures in one game: both are last.
        let mut two = game;
        two.failures.push(SeatFailure {
            seat: 2,
            ..two.failures[0].clone()
        });
        let order = ranking(&two, &[3, 2, 1, 0]).unwrap();
        assert_eq!(order, vec![vec![0, 2], vec![1, 3]]);
    }
}
