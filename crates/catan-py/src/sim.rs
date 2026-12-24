//! Whole games in parallel, nothing crossing into Python until they are done.

use catan_core::policy::Policies;
use catan_core::sim::{Stats, play_game};
use catan_core::{Board, N_PLAYERS};
use rayon::prelude::*;

use crate::table::{Lineup, Seat, Settings, Table};

fn merged(mut a: Stats, b: Stats) -> Stats {
    a.merge(&b);
    a
}

/// [`catan_core::sim::play_many`] over rayon.
///
/// Each game is a function of its own seed and every field of [`Stats`] is a
/// sum, so the result does not depend on the thread count.
pub fn par_play_many<P, F>(seed: u64, n: u64, board: &Board, make: F) -> Stats
where
    P: Policies,
    F: Fn(u64) -> P + Sync,
{
    (0..n)
        .into_par_iter()
        .fold(Stats::default, |mut stats, i| {
            let game_seed = seed.wrapping_add(i);
            play_game(game_seed, board, &mut make(game_seed), &mut stats);
            stats
        })
        .reduce(Stats::default, merged)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    /// Indexed by absolute seat, as the engine's own playouts report.
    pub stats: Stats,
    /// Wins by lineup index, which is what an A/B compares when seats rotate.
    pub player_wins: [u64; N_PLAYERS],
}

/// Play `n` games between the four players of `lineup`, game `i` seeded with
/// `seed + i`. With `rotate_seats`, player `p` sits at seat `(p + i) % 4`.
///
/// # Panics
/// If a player is [`Seat::Agent`]: nothing would ever move for it.
pub fn simulate_batch(
    lineup: &Lineup,
    n: u64,
    seed: u64,
    rotate_seats: bool,
    settings: &Settings,
) -> Batch {
    assert!(
        !lineup.iter().any(|s| matches!(s, Seat::Agent)),
        "simulate_batch has nobody to ask for an agent's moves"
    );
    (0..n)
        .into_par_iter()
        .fold(Batch::default, |mut batch, i| {
            let shift = if rotate_seats { (i % 4) as u8 } else { 0 };
            let players = std::array::from_fn(|s| (s as u8 + 4 - shift) % 4);
            let mut table = Table::new(seed.wrapping_add(i), lineup, players, settings);
            table.advance(settings, Some(&mut batch.stats));
            batch.stats.record_end(&table.state, table.actions);
            if let Some(w) = table.winner() {
                batch.player_wins[table.players[w as usize] as usize] += 1;
            }
            batch
        })
        .reduce(Batch::default, |mut a, b| {
            a.stats.merge(&b.stats);
            for (x, y) in a.player_wins.iter_mut().zip(b.player_wins) {
                *x += y;
            }
            a
        })
}
