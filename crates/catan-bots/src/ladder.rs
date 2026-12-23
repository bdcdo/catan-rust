//! One challenger against three copies of an opponent, with seats and boards
//! rotated, so a fair share is 25%.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use catan_core::policy::Policy;
use catan_core::sim::{Stats, play_game};
use catan_core::{Board, GameState, LegalActions, N_PLAYERS};

use crate::bot::{AnyBot, Kind, Seated};

#[derive(Clone, Copy, Debug)]
pub struct Result {
    pub games: u64,
    pub wins: u64,
    /// Games abandoned at the engine's action cap. They count as losses.
    pub stalemates: u64,
    /// Both seats' sides together.
    pub decisions_per_game: f64,
    /// Time spent playing one game on one thread.
    pub per_game: Duration,
    /// Mean time of the challenger's choices among two or more actions.
    pub challenger_per_decision: Duration,
    /// The same for the three field seats.
    pub field_per_decision: Duration,
}

impl Result {
    pub fn win_rate(&self) -> f64 {
        self.wins as f64 / self.games.max(1) as f64
    }

    /// The 95% Wilson score interval of the win rate.
    pub fn wilson95(&self) -> (f64, f64) {
        let n = self.games.max(1) as f64;
        let p = self.win_rate();
        let z = 1.959_964_f64;
        let denom = 1.0 + z * z / n;
        let centre = (p + z * z / (2.0 * n)) / denom;
        let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / denom;
        ((centre - half).max(0.0), (centre + half).min(1.0))
    }
}

/// One side's choices among two or more actions, and the time they took.
#[derive(Clone, Copy, Default)]
struct Clock {
    decisions: u64,
    busy: Duration,
}

impl Clock {
    fn add(&mut self, other: Clock) {
        self.decisions += other.decisions;
        self.busy += other.busy;
    }

    fn mean(self) -> Duration {
        let nanos = self.busy.as_nanos() / u128::from(self.decisions.max(1));
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

struct Timed {
    bot: Seated<AnyBot>,
    clock: Clock,
}

impl Policy for Timed {
    fn choose(&mut self, s: &GameState, board: &Board, la: &LegalActions, n: u32) -> u32 {
        if la.count() == 1 {
            return self.bot.choose(s, board, la, n);
        }
        let start = Instant::now();
        let choice = self.bot.choose(s, board, la, n);
        self.clock.busy += start.elapsed();
        self.clock.decisions += 1;
        choice
    }
}

/// What one thread has played so far.
#[derive(Default)]
struct Tally {
    stats: Stats,
    wins: u64,
    busy: Duration,
    challenger: Clock,
    field: Clock,
}

/// Game `i` of a match: the challenger takes seat `i % 4`, and each board is
/// played from all four seats. Without a time budget, a game is a function of
/// `seed` and `i` only.
fn play(m: &Match, i: u64, tally: &mut Tally) {
    let game_seed = m.seed.wrapping_add(i);
    let seat = (i % N_PLAYERS as u64) as usize;
    let board = Board::shuffled(m.seed.wrapping_add(i / N_PLAYERS as u64));
    let mut table: [_; N_PLAYERS] = std::array::from_fn(|p| {
        let kind = if p == seat { m.challenger } else { m.field };
        let mut bot = kind.build(game_seed ^ 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(p as u64 + 1));
        if let Some(budget) = m.time_budget {
            bot.set_time_budget(budget);
        }
        Timed {
            bot: Seated(bot),
            clock: Clock::default(),
        }
    });
    let start = Instant::now();
    let outcome = play_game(game_seed, &board, &mut table, &mut tally.stats);
    tally.busy += start.elapsed();
    tally.wins += u64::from(outcome.winner == Some(seat as u8));
    for (p, player) in table.iter().enumerate() {
        let side = if p == seat {
            &mut tally.challenger
        } else {
            &mut tally.field
        };
        side.add(player.clock);
    }
}

/// Who plays whom, and under what conditions.
#[derive(Clone, Copy, Debug)]
pub struct Match {
    pub challenger: Kind,
    pub field: Kind,
    pub seed: u64,
    pub games: u64,
    /// See [`AnyBot::set_time_budget`].
    pub time_budget: Option<Duration>,
}

/// Play a match on `threads` threads. Without a time budget the results do not
/// depend on the number of threads.
pub fn run(m: Match, threads: usize) -> Result {
    let next = AtomicU64::new(0);
    let total = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                scope.spawn(|| {
                    let mut tally = Tally::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= m.games {
                            break tally;
                        }
                        play(&m, i, &mut tally);
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("a game panicked"))
            .fold(Tally::default(), |mut a, b| {
                a.stats.decisions += b.stats.decisions;
                a.stats.stalemates += b.stats.stalemates;
                a.wins += b.wins;
                a.busy += b.busy;
                a.challenger.add(b.challenger);
                a.field.add(b.field);
                a
            })
    });
    let n = m.games.max(1);
    Result {
        games: m.games,
        wins: total.wins,
        stalemates: total.stats.stalemates,
        decisions_per_game: total.stats.decisions as f64 / n as f64,
        per_game: total.busy / u32::try_from(n).unwrap_or(u32::MAX),
        challenger_per_decision: total.challenger.mean(),
        field_per_decision: total.field.mean(),
    }
}
