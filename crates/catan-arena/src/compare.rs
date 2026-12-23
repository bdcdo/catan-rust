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

use catan_core::policy::Policy;
use catan_core::state::N_PLAYERS;
use serde_json::{Value, json};

use crate::board::benchmark_board;
use crate::duel::{self, finishing_order, placements};
use crate::game::{self, GameOptions, GameRecord, Player};
use crate::policy::AgentSpec;
use crate::rating::{self, Ranking};
use crate::seed::{Stream, derive};
use crate::stats::{self, BOOTSTRAP_SAMPLES, Interval};

/// Refits of the ratings over resampled boards.
const RATING_SAMPLES: usize = 1_000;

/// Games per board: the ways to seat four players.
pub const N_ORDERS: usize = 24;

#[derive(Clone, Debug)]
pub struct Config {
    pub players: [AgentSpec; N_PLAYERS],
    pub seed: u64,
    pub boards: u64,
    pub threads: usize,
    pub game: GameOptions,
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

/// Play the comparison between `config.players`.
pub fn run(config: &Config, progress: impl FnMut(u64)) -> Result<Vec<BoardResult>, String> {
    let seats = |player: usize, seed: u64| duel::player(&config.players[player], seed);
    run_with(config, seats, progress)
}

/// [`run`] with any policy type in the seats: `seats(player, seed)` builds
/// player `player`, and `config.players` is not read.
pub fn run_with<P: Policy>(
    config: &Config,
    seats: impl Fn(usize, u64) -> Result<Player<P>, String> + Sync,
    mut progress: impl FnMut(u64),
) -> Result<Vec<BoardResult>, String> {
    let play = |index: u64| -> Result<BoardResult, String> {
        let board = benchmark_board(derive(config.seed, Stream::Board, index));
        let game_seed = derive(config.seed, Stream::Game, index);
        let mut games = Vec::with_capacity(N_ORDERS);
        for (i, order) in orders().iter().enumerate() {
            let mut table = Vec::with_capacity(N_PLAYERS);
            for (seat, &player) in order.iter().enumerate() {
                let seed = derive(game_seed, Stream::Policy, seat as u64);
                table.push(seats(player, seed)?);
            }
            let mut table: [Player<P>; N_PLAYERS] =
                table.try_into().ok().expect("four seats were pushed");
            let id = format!("b{index}-o{i}");
            games.push(game::play(&id, game_seed, &board, &mut table, config.game));
        }
        Ok(BoardResult { index, games })
    };

    let batch = (config.threads.max(1) * 2) as u64;
    let mut boards = Vec::new();
    let mut failed = 0;
    let mut from = 0;
    while from < config.boards {
        let to = config.boards.min(from + batch);
        for board in duel::play_range(config.threads, from, to, &play)? {
            failed += board
                .games
                .iter()
                .filter(|g| !g.failures.is_empty())
                .count() as u64;
            if failed > duel::max_failed((boards.len() as u64 + 1) * N_ORDERS as u64) {
                let last = board.games.iter().flat_map(|g| &g.failures).next();
                return Err(format!("too many failed games, the last: {last:?}"));
            }
            boards.push(board);
        }
        from = to;
        progress(from);
    }
    Ok(boards)
}

/// The finishing order of a game by player, or `None` for a game cut at the
/// turn limit.
fn ranking(game: &GameRecord, order: &[usize; N_PLAYERS]) -> Option<Ranking> {
    let Some(failure) = game.failures.first() else {
        return finishing_order(game.winner?, &game.vp, order);
    };
    let failed = failure.seat as usize;
    let mut rest: Vec<usize> = (0..N_PLAYERS).filter(|&s| s != failed).collect();
    rest.sort_by_key(|&s| std::cmp::Reverse(game.vp[s]));
    let mut groups: Ranking = rest
        .chunk_by(|&a, &b| game.vp[a] == game.vp[b])
        .map(|tie| tie.iter().map(|&s| order[s]).collect())
        .collect();
    groups.push(vec![order[failed]]);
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
    // Distinct finishing orders, and how often each board produced them.
    let mut patterns: Vec<Ranking> = Vec::new();
    let mut board_patterns: Vec<Vec<usize>> = vec![Vec::new(); boards.len()];

    for (b, board) in boards.iter().enumerate() {
        for (game, order) in board.games.iter().zip(&seating) {
            if let Some(winner) = game.winner {
                wins[b][order[winner as usize]] += 1.0;
            }
            if let Some(failure) = game.failures.first() {
                forfeits[order[failure.seat as usize]] += 1;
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
                let at = patterns
                    .iter()
                    .position(|p| *p == result)
                    .unwrap_or_else(|| {
                        patterns.push(result);
                        patterns.len() - 1
                    });
                board_patterns[b].push(at);
            }
        }
    }

    let games = (boards.len() * N_ORDERS) as u64;
    let boot = derive(seed, Stream::Bootstrap, 0);
    let ratings = |drawn: &[usize]| {
        let mut weight = vec![0.0; patterns.len()];
        for &b in drawn {
            for &p in &board_patterns[b] {
                weight[p] += 1.0;
            }
        }
        let games: Vec<(Ranking, f64)> = patterns
            .iter()
            .cloned()
            .zip(weight)
            .filter(|g| g.1 > 0.0)
            .collect();
        rating::fit(N_PLAYERS, &games, 0)
    };
    let all: Vec<usize> = (0..boards.len()).collect();
    let fitted = ratings(&all);
    // One set of refits serves the four intervals: the same boards are drawn
    // for each player.
    let mut refits: Vec<Vec<f64>> = Vec::with_capacity(RATING_SAMPLES);
    stats::cluster_bootstrap(boards.len(), RATING_SAMPLES, boot, |drawn| {
        refits.push(ratings(drawn));
        0.0
    });

    let players = std::array::from_fn(|p| {
        let ratio = |value: &dyn Fn(&[f64; N_PLAYERS]) -> f64| {
            let clusters: Vec<(f64, f64)> =
                wins.iter().map(|w| (value(w), N_ORDERS as f64)).collect();
            stats::bootstrap_ratio(&clusters, BOOTSTRAP_SAMPLES, boot)
        };
        let total: f64 = wins.iter().map(|w| w[p]).sum();
        let first: f64 = wins.iter().map(|w| w[0]).sum();
        let mut samples: Vec<f64> = refits.iter().map(|r| r[p]).collect();
        samples.sort_by(f64::total_cmp);
        PlayerSummary {
            wins: total as u64,
            win_rate: total / games as f64,
            win_interval: ratio(&|w| w[p]),
            versus_first: (total - first) / games as f64,
            versus_first_interval: ratio(&|w| w[p] - w[0]),
            mean_vp: vp[p] / scored.max(1) as f64,
            placements: places[p].map(|x| x / ranked.max(1) as f64),
            rating: fitted[p],
            rating_interval: stats::percentile_interval(&samples),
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
            let failures: Vec<Value> = game
                .failures
                .iter()
                .map(|f| json!({"seat": f.seat, "n": f.n, "code": f.code, "message": f.message}))
                .collect();
            json!({
                "board": board.index,
                "run_seed": config.seed,
                "seats": order,
                "winner": game.winner,
                "vp": game.vp,
                "turns": game.turns,
                "moves": game.moves,
                "actions": game.actions,
                "failures": failures,
            })
        })
        .collect()
}

/// A run with built-in players only, for the tests.
#[cfg(test)]
fn builtin(players: [crate::policy::BuiltinKind; N_PLAYERS], boards: u64) -> Summary {
    let config = Config {
        players: players.map(AgentSpec::Builtin),
        seed: 11,
        boards,
        threads: 2,
        game: GameOptions::default(),
    };
    summarize(&run(&config, |_| {}).unwrap(), config.seed)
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
        };
        let order = ranking(&game, &[3, 2, 1, 0]).unwrap();
        assert_eq!(order, vec![vec![1], vec![2, 0], vec![3]]);
    }
}
