//! Candidate against three copies of a baseline, on paired boards.
//!
//! For board `i` of a run, the four games share the board, the dice and the
//! development-card seed; the candidate takes seat 0, 1, 2 and 3 in turn. Policy
//! randomness belongs to the **seat**, so a candidate that is the baseline plays
//! the same game four times and scores exactly 25%.
//!
//! A failed seat (only external agents can fail):
//! - the candidate's: the game counts as a loss, so crashing in a bad position
//!   buys nothing;
//! - a baseline's: the whole board is dropped, since the game says nothing about
//!   the candidate.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use catan_core::policy::Policy;
use catan_core::state::N_PLAYERS;
use serde_json::{Value, json};

use crate::board::benchmark_board;
use crate::game::{self, GameOptions, GameRecord, Player};
use crate::osp::{ProcessChannel, Remote};
use crate::policy::{AgentSpec, Builtin};
use crate::rating::{self, Ranking};
use crate::seed::{Stream, derive};
use crate::sprt::{Sprt, Verdict, elo_of};
use crate::stats::{self, BOOTSTRAP_SAMPLES, Interval, Z95};

/// Refits of the rating over resampled boards.
const RATING_SAMPLES: usize = 2_000;

#[derive(Clone, Debug)]
pub struct Config {
    pub candidate: AgentSpec,
    pub baseline: AgentSpec,
    pub seed: u64,
    /// Boards to play; with an SPRT, the most to play.
    pub boards: u64,
    pub threads: usize,
    pub game: GameOptions,
}

/// The four games of one board, indexed by the candidate's seat.
#[derive(Clone, Debug)]
pub struct BoardResult {
    pub index: u64,
    pub games: [GameRecord; N_PLAYERS],
}

impl BoardResult {
    /// Whether a baseline seat failed, which drops the board.
    pub fn dropped(&self) -> bool {
        self.games
            .iter()
            .enumerate()
            .any(|(seat, g)| g.failures.iter().any(|f| f.seat as usize != seat))
    }

    pub fn candidate_wins(&self) -> usize {
        self.games
            .iter()
            .enumerate()
            .filter(|(seat, g)| g.winner == Some(*seat as u8))
            .count()
    }
}

/// The seat a built-in name or an `osp:` command stands for.
pub fn player(spec: &AgentSpec, seed: u64) -> Result<Player<Builtin>, String> {
    match spec {
        AgentSpec::Builtin(kind) => Ok(Player::Local(kind.build(seed))),
        AgentSpec::Osp(command) => {
            let channel = ProcessChannel::spawn(command)
                .map_err(|e| format!("cannot start {command:?}: {e}"))?;
            Ok(Player::Remote(Box::new(Remote::connect(Box::new(channel)))))
        }
    }
}

/// Who to seat: `seats(true, seed)` is the candidate, `seats(false, seed)` a
/// baseline. Called once per seat per game; `seed` is for the policy's own
/// randomness.
pub trait Seats<P: Policy>: Sync {
    fn seat(&self, candidate: bool, seed: u64) -> Result<Player<P>, String>;
}

impl<P: Policy, F> Seats<P> for F
where
    F: Fn(bool, u64) -> Result<Player<P>, String> + Sync,
{
    fn seat(&self, candidate: bool, seed: u64) -> Result<Player<P>, String> {
        self(candidate, seed)
    }
}

/// Play board `index` of the run in all four rotations.
pub fn play_board<P: Policy>(
    config: &Config,
    seats: &impl Seats<P>,
    index: u64,
) -> Result<BoardResult, String> {
    let board = benchmark_board(derive(config.seed, Stream::Board, index));
    let game_seed = derive(config.seed, Stream::Game, index);
    let mut games = Vec::with_capacity(N_PLAYERS);
    for rotation in 0..N_PLAYERS {
        let mut table = Vec::with_capacity(N_PLAYERS);
        for seat in 0..N_PLAYERS {
            let seed = derive(game_seed, Stream::Policy, seat as u64);
            table.push(seats.seat(seat == rotation, seed)?);
        }
        let mut table: [Player<P>; N_PLAYERS] =
            table.try_into().ok().expect("four seats were pushed");
        let id = format!("b{index}-r{rotation}");
        games.push(game::play(&id, game_seed, &board, &mut table, config.game));
    }
    Ok(BoardResult {
        index,
        games: games.try_into().expect("four rotations"),
    })
}

/// Play boards `from..to` on `threads` threads, returned in order.
pub(crate) fn play_range<T: Send>(
    threads: usize,
    from: u64,
    to: u64,
    play: &(impl Fn(u64) -> Result<T, String> + Sync),
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let count = (to - from) as usize;
    let mut results: Vec<(usize, Result<T, String>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.clamp(1, count.max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            return done;
                        }
                        done.push((i, play(from + i as u64)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a game thread panicked"))
            .collect()
    });
    results.sort_by_key(|r| r.0);
    results.into_iter().map(|r| r.1).collect()
}

/// Failed games a run tolerates before it stops: a broken setup, not bad luck.
pub(crate) fn max_failed(games: u64) -> u64 {
    (games / 100).max(3)
}

#[derive(Clone, Debug)]
pub struct Run {
    pub boards: Vec<BoardResult>,
    /// `boards[w]` kept boards on which the candidate won `w` games.
    pub tally: [u64; 5],
    pub verdict: Option<Verdict>,
}

/// Play the run between `config.candidate` and `config.baseline`.
pub fn run(
    config: &Config,
    sprt: Option<Sprt>,
    progress: impl FnMut(u64, &[u64; 5]),
) -> Result<Run, String> {
    let seats = |candidate: bool, seed: u64| {
        let spec = if candidate {
            &config.candidate
        } else {
            &config.baseline
        };
        player(spec, seed)
    };
    run_with(config, &seats, sprt, progress)
}

/// [`run`] with any policy type in the seats; `config.candidate` and
/// `config.baseline` are not read. With `sprt`, stop at the first board that
/// decides it; the boards used are the same whatever the number of threads.
///
/// `progress` is called after each batch with the boards played and the tally.
pub fn run_with<P: Policy>(
    config: &Config,
    seats: &impl Seats<P>,
    sprt: Option<Sprt>,
    mut progress: impl FnMut(u64, &[u64; 5]),
) -> Result<Run, String> {
    let mut run = Run {
        boards: Vec::new(),
        tally: [0; 5],
        verdict: sprt.map(|_| Verdict::Continue),
    };
    let batch = (config.threads.max(1) * 4) as u64;
    let mut from = 0;
    let mut failed = 0;
    while from < config.boards {
        let to = config.boards.min(from + batch);
        let play = |index| play_board(config, seats, index);
        for board in play_range(config.threads, from, to, &play)? {
            failed += board
                .games
                .iter()
                .filter(|g| !g.failures.is_empty())
                .count() as u64;
            if failed > max_failed((run.boards.len() as u64 + 1) * N_PLAYERS as u64) {
                let first = board.games.iter().flat_map(|g| &g.failures).next();
                return Err(format!("too many failed games, the last: {first:?}"));
            }
            let dropped = board.dropped();
            if !dropped {
                run.tally[board.candidate_wins()] += 1;
            }
            run.boards.push(board);
            if let Some(sprt) = sprt
                && !dropped
            {
                let verdict = sprt.verdict(&run.tally);
                run.verdict = Some(verdict);
                if verdict != Verdict::Continue {
                    return Ok(run);
                }
            }
        }
        from = to;
        progress(from, &run.tally);
    }
    Ok(run)
}

/// The winner, then the others by victory points; `player[seat]` names who sat
/// where.
pub(crate) fn finishing_order(
    winner: u8,
    vp: &[u8; N_PLAYERS],
    player: &[usize; N_PLAYERS],
) -> Option<Ranking> {
    let winner = winner as usize;
    let mut rest: Vec<usize> = (0..N_PLAYERS).filter(|&s| s != winner).collect();
    rest.sort_by_key(|&s| std::cmp::Reverse(vp[s]));
    let mut groups = vec![vec![player[winner]]];
    for tie in rest.chunk_by(|&a, &b| vp[a] == vp[b]) {
        let mut group: Vec<usize> = tie.iter().map(|&s| player[s]).collect();
        group.sort_unstable();
        groups.push(group);
    }
    Some(groups)
}

/// The order of one duel game. Player 0 is the candidate, player 1 the baseline.
fn ranking(game: &GameRecord, candidate: usize) -> Option<Ranking> {
    let player = std::array::from_fn(|seat| usize::from(seat != candidate));
    finishing_order(game.winner?, &game.vp, &player)
}

/// `player`'s share of each place, ties splitting the places they cover.
pub(crate) fn placements(ranking: &Ranking, player: usize) -> [f64; N_PLAYERS] {
    let mut out = [0.0; N_PLAYERS];
    let mut place = 0;
    for group in ranking {
        let mine = group.iter().filter(|&&p| p == player).count();
        for slot in &mut out[place..place + group.len()] {
            *slot += mine as f64 / group.len() as f64;
        }
        place += group.len();
    }
    out
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub boards: u64,
    pub dropped_boards: u64,
    pub games: u64,
    pub wins: u64,
    /// Candidate games lost to the candidate's own failure.
    pub forfeits: u64,
    pub truncated: u64,
    pub win_rate: f64,
    pub wilson: Interval,
    pub bootstrap: Interval,
    pub elo: f64,
    pub elo_interval: Interval,
    pub rating: f64,
    pub rating_interval: Interval,
    pub mean_vp: f64,
    pub vp_interval: Interval,
    /// Share of finished games in each place, 1st to 4th.
    pub placements: [f64; N_PLAYERS],
    pub wins_by_seat: [u64; N_PLAYERS],
    pub decisions: u64,
    pub mean_decision: Duration,
    pub max_decision: Duration,
}

/// The statistics of the kept boards; `None` when every board was dropped.
pub fn summarize(run: &Run, seed: u64) -> Option<Summary> {
    let kept: Vec<&BoardResult> = run.boards.iter().filter(|b| !b.dropped()).collect();
    if kept.is_empty() {
        return None;
    }
    let mut wins_by_seat = [0u64; N_PLAYERS];
    let (mut forfeits, mut truncated, mut decisions) = (0, 0, 0u64);
    let (mut total_time, mut max_time) = (Duration::ZERO, Duration::ZERO);
    let mut places = [0.0; N_PLAYERS];
    let mut finished = 0u64;
    let mut win_clusters = Vec::new();
    let mut vp_clusters = Vec::new();
    // Distinct finishing orders, and how often each board produced them.
    let mut patterns: Vec<Ranking> = Vec::new();
    let mut board_patterns: Vec<Vec<usize>> = Vec::new();

    for board in &kept {
        let mut vp = (0.0, 0.0);
        let mut mine = Vec::new();
        for (seat, game) in board.games.iter().enumerate() {
            if game.winner == Some(seat as u8) {
                wins_by_seat[seat] += 1;
            }
            let timing = &game.timing[seat];
            decisions += timing.decisions as u64;
            total_time += timing.total;
            max_time = max_time.max(timing.max);
            if !game.failures.is_empty() {
                forfeits += 1;
                continue;
            }
            truncated += u64::from(game.truncated());
            vp.0 += game.vp[seat] as f64;
            vp.1 += 1.0;
            if let Some(order) = ranking(game, seat) {
                finished += 1;
                for (total, share) in places.iter_mut().zip(placements(&order, 0)) {
                    *total += share;
                }
                let at = patterns
                    .iter()
                    .position(|p| *p == order)
                    .unwrap_or_else(|| {
                        patterns.push(order);
                        patterns.len() - 1
                    });
                mine.push(at);
            }
        }
        win_clusters.push((board.candidate_wins() as f64, N_PLAYERS as f64));
        vp_clusters.push(vp);
        board_patterns.push(mine);
    }

    let games = (kept.len() * N_PLAYERS) as u64;
    let wins: u64 = wins_by_seat.iter().sum();
    let win_rate = wins as f64 / games as f64;
    let boot = derive(seed, Stream::Bootstrap, 0);
    let bootstrap = stats::bootstrap_ratio(&win_clusters, BOOTSTRAP_SAMPLES, boot);
    let rate = |drawn: &mut dyn Iterator<Item = usize>| {
        let mut weight = vec![0.0; patterns.len()];
        for board in drawn {
            for &p in &board_patterns[board] {
                weight[p] += 1.0;
            }
        }
        let games: Vec<(Ranking, f64)> = patterns
            .iter()
            .cloned()
            .zip(weight)
            .filter(|g| g.1 > 0.0)
            .collect();
        rating::fit(2, &games, 1)[0]
    };
    let rating = rate(&mut (0..kept.len()));
    let rating_interval = stats::cluster_bootstrap(kept.len(), RATING_SAMPLES, boot, |drawn| {
        rate(&mut drawn.iter().copied())
    });
    let vp_total: (f64, f64) = vp_clusters
        .iter()
        .fold((0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1));

    Some(Summary {
        boards: kept.len() as u64,
        dropped_boards: (run.boards.len() - kept.len()) as u64,
        games,
        wins,
        forfeits,
        truncated,
        win_rate,
        wilson: stats::wilson(wins, games, Z95),
        bootstrap,
        elo: elo_of(win_rate),
        elo_interval: Interval {
            low: elo_of(bootstrap.low),
            high: elo_of(bootstrap.high),
        },
        rating,
        rating_interval,
        mean_vp: vp_total.0 / vp_total.1.max(1.0),
        vp_interval: stats::bootstrap_ratio(&vp_clusters, BOOTSTRAP_SAMPLES, boot),
        placements: places.map(|p| p / finished.max(1) as f64),
        wins_by_seat,
        decisions,
        mean_decision: total_time / decisions.max(1) as u32,
        max_decision: max_time,
    })
}

/// One line per game, for the record of a run.
pub fn game_lines(config: &Config, board: &BoardResult) -> Vec<Value> {
    board
        .games
        .iter()
        .enumerate()
        .map(|(seat, game)| {
            let failures: Vec<Value> = game
                .failures
                .iter()
                .map(|f| json!({"seat": f.seat, "n": f.n, "code": f.code, "message": f.message}))
                .collect();
            json!({
                "board": board.index,
                "run_seed": config.seed,
                "candidate_seat": seat,
                "winner": game.winner,
                "vp": game.vp,
                "turns": game.turns,
                "moves": game.moves,
                "actions": game.actions,
                "dropped_board": board.dropped(),
                "failures": failures,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::SeatFailure;
    use crate::policy::BuiltinKind;

    fn config(candidate: BuiltinKind, boards: u64, threads: usize) -> Config {
        Config {
            candidate: AgentSpec::Builtin(candidate),
            baseline: AgentSpec::Builtin(BuiltinKind::Random),
            seed: 11,
            boards,
            threads,
            game: GameOptions::default(),
        }
    }

    /// The pairing, end to end: an agent against itself is exactly even, board
    /// by board, because the four rotations are the same game.
    #[test]
    fn an_agent_against_itself_scores_exactly_a_quarter() {
        let run = run(&config(BuiltinKind::Random, 25, 2), None, |_, _| {}).unwrap();
        assert_eq!(run.tally, [0, 25, 0, 0, 0]);
        let summary = summarize(&run, 11).unwrap();
        assert_eq!(summary.win_rate, 0.25);
        assert_eq!(
            summary.bootstrap,
            Interval {
                low: 0.25,
                high: 0.25
            }
        );
        assert!(summary.rating.abs() < 1e-6, "{}", summary.rating);
        assert!((summary.placements.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        for place in summary.placements {
            assert!((place - 0.25).abs() < 1e-9, "{:?}", summary.placements);
        }
        assert_eq!(summary.wins_by_seat.iter().sum::<u64>(), 25);
    }

    #[test]
    fn a_stronger_agent_passes_the_sprt_and_threads_do_not_matter() {
        let sprt = Sprt::default();
        let one = run(
            &config(BuiltinKind::Weighted, 400, 1),
            Some(sprt),
            |_, _| {},
        )
        .unwrap();
        let four = run(
            &config(BuiltinKind::Weighted, 400, 4),
            Some(sprt),
            |_, _| {},
        )
        .unwrap();
        assert_eq!(one.verdict, Some(Verdict::AcceptH1));
        assert_eq!(one.tally, four.tally);
        assert_eq!(one.boards.len(), four.boards.len());
        let summary = summarize(&one, 11).unwrap();
        assert!(summary.bootstrap.low > 0.3, "{:?}", summary.bootstrap);
        assert!(summary.rating > 30.0 && summary.elo > 30.0);
        assert!(summary.placements[0] > 0.3);
    }

    #[test]
    fn a_failure_is_a_loss_for_the_candidate_and_drops_the_board_otherwise() {
        let config = config(BuiltinKind::Random, 1, 1);
        let seats = |_: bool, seed: u64| player(&config.baseline, seed);
        let mut board = play_board(&config, &seats, 0).unwrap();
        let fail = |seat| SeatFailure {
            seat,
            n: None,
            code: "ended".into(),
            by_agent: false,
            message: String::new(),
        };
        // Candidate of rotation 2 crashes.
        board.games[2].failures.push(fail(2));
        board.games[2].winner = None;
        assert!(!board.dropped());
        let run_of = |board: BoardResult| Run {
            boards: vec![board],
            tally: [0; 5],
            verdict: None,
        };
        let summary = summarize(&run_of(board.clone()), 1).unwrap();
        assert_eq!((summary.games, summary.forfeits), (4, 1));
        // A baseline seat crashes.
        board.games[1].failures.push(fail(3));
        assert!(board.dropped());
        assert!(summarize(&run_of(board), 1).is_none());
    }

    #[test]
    fn ties_split_their_places() {
        let game = GameRecord {
            winner: Some(1),
            vp: [6, 10, 6, 3],
            turns: 1,
            moves: 1,
            actions: 1,
            failures: Vec::new(),
            timing: Default::default(),
        };
        let order = ranking(&game, 2).unwrap();
        assert_eq!(order, vec![vec![1], vec![0, 1], vec![1]]);
        assert_eq!(placements(&order, 0), [0.0, 0.5, 0.5, 0.0]);
    }
}
