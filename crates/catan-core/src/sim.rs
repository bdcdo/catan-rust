//! The playout loop, and the statistics that make its speed interpretable.

use crate::board::Board;
use crate::legal;
use crate::policy::Policies;
use crate::rules;
use crate::state::{GameState, N_PHASES, N_PLAYERS, Phase};

/// A game is abandoned after this many *actions*. Random play finishes in a few
/// thousand; anything near this bound is a rules bug, not a long game.
///
/// Counted in actions rather than decisions because a forced state does not
/// produce a decision (see [`play_game`]), so a chain of them would advance for
/// ever against a decision-based bound.
pub const MAX_ACTIONS: u32 = 100_000;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub games: u64,
    /// Positions a search would have to branch at — see [`is_decision`] for
    /// what counts and why `Discard` is carved out of the rule.
    ///
    /// This is the denominator for search work, and it is *not* the denominator
    /// for engine work: forced states cost `generate` and `apply` like any
    /// other, they just do not ask anybody anything. Report [`Stats::actions`]
    /// alongside it, or a change that only elides forced states looks like a
    /// throughput regression.
    pub decisions: u64,
    /// Every action applied, forced or chosen. The engine-work denominator.
    pub actions: u64,
    pub turns: u64,
    /// Games abandoned at [`MAX_ACTIONS`].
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
    /// Actions spent in each phase, forced or chosen.
    ///
    /// Paired with `phase_decisions` this is where "how much of this game is
    /// forced" is read off, per phase. Kept in the engine rather than derived in
    /// a one-off script because it is the table PERF.md's account of the
    /// decision model rests on, and a number in a document that nothing can
    /// regenerate is a number nobody can check.
    pub phase_actions: [u64; N_PHASES],
}

impl Stats {
    pub fn decisions_per_game(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.decisions as f64 / self.games as f64
        }
    }

    /// The one to check when a game length looks wrong: it does not move when
    /// forced states stop being counted as decisions.
    pub fn actions_per_game(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.actions as f64 / self.games as f64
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
    pub actions: u32,
    pub turns: u16,
}

/// Whether a position with `n` legal actions is a decision at all.
///
/// One legal action is not a choice — applying it is the only thing that can
/// happen — so it is not shown to the policy and not counted. Rolling is the
/// bulk of it: about a third of all actions, and forced whenever the owner has
/// no playable development card.
///
/// `Discard` used to be exempt from this rule, because which cards went was
/// decided inside `apply` and counting the position as forced would have hidden
/// that the player never got the choice. It is a genuine choice now — one action
/// per card, one flag per resource still held — so the carve-out is gone and the
/// rule is uniform again. A discard down to a single resource is forced like
/// anything else.
#[inline]
fn is_decision(n: u32) -> bool {
    n > 1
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
    let mut actions: u32 = 0;

    loop {
        if s.phase == Phase::GameOver {
            break;
        }
        // Exactly once per action. Calling it twice — once to count, once to
        // select — would quietly turn the throughput figures into different
        // numbers. Note that it runs for forced states too: there is no way to
        // know a state is forced without generating it.
        let la = rules::generate(&s);
        // Once, not twice: `count()` and `select()` do the same six popcounts,
        // and this loop needs both at every action.
        let counts = la.counts();
        let n = legal::total(&counts);
        debug_assert!(n > 0, "no legal action in {:?}", s.phase);

        stats.phase_actions[s.phase.index()] += 1;
        let k = if is_decision(n) {
            stats.phase_decisions[s.phase.index()] += 1;
            decisions += 1;
            // Nothing to choose means nothing to ask. Outside the policy so it
            // holds for every `Policies` implementation by construction: one
            // that consumed randomness on a forced state would make its stream
            // depend on how many forced states it was shown, and eliding them
            // would then change the games.
            if n == 1 {
                0
            } else {
                policies.choose(s.current, &s, board, &la, n)
            }
        } else {
            0
        };
        debug_assert!(k < n, "policy chose index {k} of {n}");
        rules::apply(&mut s, board, la.select_with(&counts, k));

        actions += 1;
        if actions >= MAX_ACTIONS {
            stats.stalemates += 1;
            break;
        }
    }

    let winner = rules::victory::winner(&s);
    stats.games += 1;
    stats.decisions += decisions as u64;
    stats.actions += actions as u64;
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
        actions,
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
        assert_eq!(stats.stalemates, 0, "no game should hit the action cap");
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
    fn the_phase_histograms_add_up_to_the_totals() {
        let board = Board::standard();
        let stats = play_many(1, 40, &board, &mut RandomPolicy::seats(1));
        assert_eq!(stats.phase_actions.iter().sum::<u64>(), stats.actions);
        assert_eq!(stats.phase_decisions.iter().sum::<u64>(), stats.decisions);
        for p in 0..N_PHASES {
            assert!(
                stats.phase_decisions[p] <= stats.phase_actions[p],
                "phase {p} recorded more decisions than actions"
            );
        }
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
    fn generate_is_called_once_per_action() {
        // Once per *action*, not per decision: a forced state still has to be
        // generated to be discovered as forced. If this ever fails, the
        // throughput denominators stop meaning what PERF.md says.
        crate::counters::reset();
        let board = Board::standard();
        let mut stats = Stats::default();
        let out = play_game(11, &board, &mut RandomPolicy::seats(11), &mut stats);
        assert_eq!(crate::counters::generate_calls(), out.actions as u64);
    }

    #[test]
    fn forced_states_are_actions_but_not_decisions() {
        let board = Board::standard();
        let mut stats = Stats::default();
        let out = play_game(11, &board, &mut RandomPolicy::seats(11), &mut stats);
        assert!(
            out.decisions < out.actions,
            "no forced state was elided: {} decisions of {} actions",
            out.decisions,
            out.actions
        );
        // Rolling is the bulk of what gets elided, and it is roughly one per
        // turn, so the gap should be substantial rather than incidental.
        assert!(
            (out.actions - out.decisions) > out.turns as u32,
            "fewer elisions than turns, which cannot be right if rolls are forced"
        );
    }
}
