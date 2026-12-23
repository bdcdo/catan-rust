//! One challenger against three copies of an opponent, with seats and boards
//! rotated, so a fair share is 25%.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use catan_core::sim::{Stats, play_game};
use catan_core::{Board, N_PLAYERS};

use crate::bot::{Kind, Seated};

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

/// Game `i` of a match: the challenger takes seat `i % 4`, and each board is
/// played from all four seats. A game is a function of `seed` and `i` only.
fn play(challenger: Kind, field: Kind, seed: u64, i: u64, stats: &mut Stats) -> bool {
    let game_seed = seed.wrapping_add(i);
    let seat = (i % N_PLAYERS as u64) as usize;
    let board = Board::shuffled(seed.wrapping_add(i / N_PLAYERS as u64));
    let mut table: [_; N_PLAYERS] = std::array::from_fn(|p| {
        let kind = if p == seat { challenger } else { field };
        Seated(kind.build(game_seed ^ 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(p as u64 + 1)))
    });
    play_game(game_seed, &board, &mut table, stats).winner == Some(seat as u8)
}

/// Play `games` games on `threads` threads. The results do not depend on the
/// number of threads.
pub fn run(challenger: Kind, field: Kind, seed: u64, games: u64, threads: usize) -> Result {
    let next = AtomicU64::new(0);
    let totals = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                scope.spawn(|| {
                    let (mut stats, mut wins, mut busy) = (Stats::default(), 0u64, Duration::ZERO);
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= games {
                            break (stats.decisions, wins, busy, stats.stalemates);
                        }
                        let start = Instant::now();
                        wins += u64::from(play(challenger, field, seed, i, &mut stats));
                        busy += start.elapsed();
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("a game panicked"))
            .fold((0, 0, Duration::ZERO, 0), |a, b| {
                (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
            })
    });
    let n = games.max(1);
    Result {
        games,
        wins: totals.1,
        stalemates: totals.3,
        decisions_per_game: totals.0 as f64 / n as f64,
        per_game: totals.2 / u32::try_from(n).unwrap_or(u32::MAX),
    }
}
