//! The playout loop, and the statistics that make its speed interpretable.

use crate::board::Board;
use crate::legal;
use crate::policy::Policies;
use crate::rules;
use crate::state::{GameState, N_PHASES, N_PLAYERS, Phase};

/// A game is abandoned after this many decisions. Random play finishes in a few
/// thousand; anything near this bound is a rules bug, not a long game.
pub const MAX_DECISIONS: u32 = 100_000;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub games: u64,
    /// The headline denominator. Never report games/s without this.
    pub decisions: u64,
    pub turns: u64,
    /// Games abandoned at [`MAX_DECISIONS`].
    pub stalemates: u64,
    pub winners: [u64; N_PLAYERS],
    /// Final victory points, bucketed 0..=12.
    pub vp_hist: [[u64; 13]; N_PLAYERS],
    /// Decisions spent in each phase.
    ///
    /// This diagnostic pays for itself: if `Main` dominates ten to one, the
    /// policy is thrashing maritime trades and the throughput is being spent on
    /// nothing interesting.
    pub phase_decisions: [u64; N_PHASES],
}

impl Stats {
    pub fn decisions_per_game(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.decisions as f64 / self.games as f64
        }
    }

    pub fn turns_per_game(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.turns as f64 / self.games as f64
        }
    }

    pub fn win_rates(&self) -> [f64; N_PLAYERS] {
        let total = self.games.max(1) as f64;
        std::array::from_fn(|p| self.winners[p] as f64 / total)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub winner: Option<u8>,
    pub decisions: u32,
    pub turns: u16,
}

/// Play one game to completion, recording into `stats`.
///
/// The state is mutated in place: there is not a single `GameState` copy in
/// this loop. The 304-byte `Copy` matters at M4, in search, not here.
pub fn play_game<P: Policies>(
    seed: u64,
    board: &Board,
    policies: &mut P,
    stats: &mut Stats,
) -> Outcome {
    let mut s = GameState::new(seed, board);
    let mut decisions: u32 = 0;

    loop {
        if s.phase == Phase::GameOver {
            break;
        }
        // Exactly once per decision. Calling it twice — once to count, once to
        // select — would quietly turn decisions/s into a different number.
        let la = rules::generate(&s);
        // Once, not twice: `count()` and `select()` do the same six popcounts,
        // and this loop needs both at every decision.
        let counts = la.counts();
        let n = legal::total(&counts);
        debug_assert!(n > 0, "no legal action in {:?}", s.phase);

        stats.phase_decisions[s.phase.index()] += 1;
        // Nothing to choose means nothing to ask. Here rather than inside
        // `RandomPolicy` so it holds for every `Policies` implementation by
        // construction: a policy that consumed randomness on a forced state
        // would make its stream depend on how many forced states it was shown,
        // which is exactly what the next commit changes.
        let k = if n == 1 {
            0
        } else {
            policies.choose(s.current, &s, board, &la, n)
        };
        debug_assert!(k < n, "policy chose index {k} of {n}");
        rules::apply(&mut s, board, la.select_with(&counts, k));

        decisions += 1;
        if decisions >= MAX_DECISIONS {
            stats.stalemates += 1;
            break;
        }
    }

    let winner = rules::victory::winner(&s);
    stats.games += 1;
    stats.decisions += decisions as u64;
    stats.turns += s.turn as u64;
    if let Some(w) = winner {
        stats.winners[w as usize] += 1;
    }
    for p in 0..N_PLAYERS {
        stats.vp_hist[p][(s.players[p].vps as usize).min(12)] += 1;
    }

    Outcome {
        winner,
        decisions,
        turns: s.turn,
    }
}

/// Play `n` games with seeds `seed..seed + n`.
pub fn play_many<P: Policies>(seed: u64, n: u64, board: &Board, policies: &mut P) -> Stats {
    let mut stats = Stats::default();
    for i in 0..n {
        play_game(seed.wrapping_add(i), board, policies, &mut stats);
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::RandomPolicy;

    #[test]
    fn random_games_finish() {
        let board = Board::standard();
        let mut pol = RandomPolicy::seats(1);
        let stats = play_many(1, 40, &board, &mut pol);
        assert_eq!(stats.games, 40);
        assert_eq!(stats.stalemates, 0, "no game should hit the decision cap");
        assert_eq!(
            stats.winners.iter().sum::<u64>(),
            40,
            "every game must have a winner"
        );
        assert!(
            stats.decisions_per_game() > 100.0,
            "suspiciously short games: {}",
            stats.decisions_per_game()
        );
    }

    #[test]
    fn the_same_seed_replays_exactly() {
        let board = Board::standard();
        let a = play_many(7, 5, &board, &mut RandomPolicy::seats(3));
        let b = play_many(7, 5, &board, &mut RandomPolicy::seats(3));
        assert_eq!(a, b);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn generate_is_called_once_per_decision() {
        // If this ever fails, decisions/s stops meaning what the README says.
        crate::counters::reset();
        let board = Board::standard();
        let mut stats = Stats::default();
        let out = play_game(11, &board, &mut RandomPolicy::seats(11), &mut stats);
        assert_eq!(crate::counters::generate_calls(), out.decisions as u64);
    }
}
