//! What a duel and a comparison share: the settings of a run, seating a game,
//! and playing the boards.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};

use catan_core::policy::Policy;
use catan_core::state::N_PLAYERS;
use catan_core::{Board, PortLayout};

use crate::board::benchmark_board;
use crate::game::{self, GameOptions, GameRecord, Player};
use crate::osp::{ProcessChannel, Remote};
use crate::policy::{AgentSpec, SeatedBot};
use crate::seed::{Stream, derive};
use catan_bots::Seated;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub seed: u64,
    /// Boards to play; with an SPRT, the most to play.
    pub boards: u64,
    pub threads: usize,
    /// Where the harbors sit; the benchmark protocol has them classic.
    pub ports: PortLayout,
    pub game: GameOptions,
}

impl Settings {
    /// Board `index` of the run.
    pub(crate) fn board(&self, index: u64) -> Board {
        benchmark_board(derive(self.seed, Stream::Board, index)).with_port_layout(self.ports)
    }
}

/// The seat a bot's name or an `osp:` command stands for.
pub fn player(spec: &AgentSpec, seed: u64) -> Result<Player<SeatedBot>, String> {
    match spec {
        AgentSpec::Bot { spec, .. } => Ok(Player::Local(Seated(spec.build(seed)))),
        AgentSpec::Osp(command) => {
            let channel = ProcessChannel::spawn(command)
                .map_err(|e| format!("cannot start {command:?}: {e}"))?;
            Ok(Player::Remote(Box::new(Remote::connect(Box::new(channel)))))
        }
    }
}

/// Play one game, with `seat(s, seed)` saying who sits in seat `s`. The seed is
/// for the policy's own randomness and belongs to the seat, whoever takes it.
pub(crate) fn play_table<P: Policy>(
    id: &str,
    game_seed: u64,
    board: &Board,
    options: GameOptions,
    mut seat: impl FnMut(usize, u64) -> Result<Player<P>, String>,
) -> Result<GameRecord, String> {
    let mut table = Vec::with_capacity(N_PLAYERS);
    for s in 0..N_PLAYERS {
        table.push(seat(s, derive(game_seed, Stream::Policy, s as u64))?);
    }
    let mut table: [Player<P>; N_PLAYERS] = table.try_into().ok().expect("four seats were pushed");
    Ok(game::play(id, game_seed, board, &mut table, options))
}

/// Play boards `from..to` on `threads` threads, returned in order.
fn play_range<T: Send>(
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
fn max_failed(games: u64) -> u64 {
    (games / 100).max(3)
}

/// Play the run's boards in batches, handing each to `keep` in board order
/// until it breaks. A board goes to `keep` before its failures are counted
/// against the run, so that the game that stops a run is on record.
pub(crate) fn play_boards<B: Send + AsRef<[GameRecord]>>(
    settings: &Settings,
    play: &(impl Fn(u64) -> Result<B, String> + Sync),
    mut keep: impl FnMut(B) -> Result<ControlFlow<()>, String>,
) -> Result<(), String> {
    let batch = (settings.threads.max(1) * 4) as u64;
    let (mut from, mut games, mut failed) = (0, 0u64, 0u64);
    while from < settings.boards {
        let to = settings.boards.min(from + batch);
        for board in play_range(settings.threads, from, to, play)? {
            let played = board.as_ref();
            games += played.len() as u64;
            failed += played.iter().filter(|g| !g.failures.is_empty()).count() as u64;
            let failure = played.iter().flat_map(|g| &g.failures).next().cloned();
            let flow = keep(board)?;
            if failed > max_failed(games) {
                return Err(format!("too many failed games, the last: {failure:?}"));
            }
            if flow.is_break() {
                return Ok(());
            }
        }
        from = to;
    }
    Ok(())
}
