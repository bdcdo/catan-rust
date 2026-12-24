//! The playout loop, and the statistics that make its speed interpretable.

use crate::board::Board;
use crate::legal;
use crate::policy::Policies;
use crate::rules;
use crate::state::{GameState, N_PHASES, N_PLAYERS, Phase};
use crate::view::PlayerView;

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
    /// Add another batch into this one. Every field is a sum, so the order in
    /// which parallel batches are merged cannot change the result.
    pub fn merge(&mut self, other: &Stats) {
        // Destructured so that a new field is a compile error here rather than a
        // total that silently stays at one thread's share.
        let Stats {
            games,
            decisions,
            actions,
            turns,
            stalemates,
            winners,
            vp_hist,
            phase_decisions,
            phase_actions,
        } = other;
        self.games += games;
        self.decisions += decisions;
        self.actions += actions;
        self.turns += turns;
        self.stalemates += stalemates;
        for (a, b) in self.winners.iter_mut().zip(winners) {
            *a += b;
        }
        for (a, b) in self
            .vp_hist
            .iter_mut()
            .flatten()
            .zip(vp_hist.iter().flatten())
        {
            *a += b;
        }
        for (a, b) in self.phase_decisions.iter_mut().zip(phase_decisions) {
            *a += b;
        }
        for (a, b) in self.phase_actions.iter_mut().zip(phase_actions) {
            *a += b;
        }
    }

    /// Count one action about to be applied in `phase`, which offered
    /// `n_legal` choices. Every playout loop records through this and
    /// [`Stats::record_end`], so that their counters mean the same thing.
    #[inline]
    pub fn record_action(&mut self, phase: Phase, n_legal: u32) {
        self.phase_actions[phase.index()] += 1;
        if is_decision(n_legal) {
            self.phase_decisions[phase.index()] += 1;
            self.decisions += 1;
        }
    }

    /// Count the game that ended in `s`, or was abandoned there, after
    /// `actions` actions.
    pub fn record_end(&mut self, s: &GameState, actions: u32) {
        self.games += 1;
        self.actions += u64::from(actions);
        self.turns += u64::from(s.turn);
        // A game whose final action is also the capped one is a win, not a
        // stalemate: the two tallies are mutually exclusive.
        if s.phase != Phase::GameOver {
            self.stalemates += 1;
        }
        if let Some(w) = rules::victory::winner(s) {
            self.winners[w as usize] += 1;
        }
        for (hist, p) in self.vp_hist.iter_mut().zip(&s.players) {
            hist[(p.vps as usize).min(12)] += 1;
        }
    }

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
    play_game_capped(seed, board, policies, stats, MAX_ACTIONS)
}

/// [`play_game`] with the action bound as a parameter.
///
/// The bound exists to catch a rules bug that stalls a game, and a constant makes
/// that path untestable: reaching 100 000 actions needs the very bug the bound is
/// there to survive. So the increment, the early break, and the `winner == None`
/// that follows were dead code as far as the suite was concerned — every test
/// asserts `stalemates == 0`, which is exactly the assertion a broken counter
/// would also satisfy.
///
/// A small `cap` reaches all three in a few microseconds.
pub fn play_game_capped<P: Policies>(
    seed: u64,
    board: &Board,
    policies: &mut P,
    stats: &mut Stats,
    cap: u32,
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

        stats.record_action(s.phase, n);
        let k = if is_decision(n) {
            decisions += 1;
            // Nothing to choose means nothing to ask. Outside the policy so it
            // holds for every `Policies` implementation by construction: one
            // that consumed randomness on a forced state would make its stream
            // depend on how many forced states it was shown, and eliding them
            // would then change the games.
            if n == 1 {
                0
            } else {
                policies.choose(PlayerView::new(&s, s.current), board, &la, n)
            }
        } else {
            0
        };
        debug_assert!(k < n, "policy chose index {k} of {n}");
        rules::apply(&mut s, board, la.select_with(&counts, k));

        actions += 1;
        if actions >= cap {
            break;
        }
    }

    stats.record_end(&s, actions);
    let winner = rules::victory::winner(&s);

    Outcome {
        winner,
        decisions,
        actions,
        turns: s.turn,
    }
}

/// Play `n` games with seeds `seed..seed + n`, building fresh policies for each.
///
/// The factory, rather than one `&mut P` reused across the batch, is what makes a
/// failure replayable. With a shared policy the generator carried over, so game
/// *i* of a batch was not the same game as `play_game(seed + i)` on its own —
/// game 4237 of a 10 000-game run could only be reproduced by running the 4236
/// games in front of it. Now each game is a function of its own seed, and
/// `play_game(seed + i, board, &mut make(seed + i), ..)` reproduces it exactly.
///
/// `RandomPolicy::seats` is itself an `FnMut(u64) -> [RandomPolicy; 4]`, so the
/// call site is `play_many(seed, n, &board, RandomPolicy::seats)`.
pub fn play_many<P: Policies, F: FnMut(u64) -> P>(
    seed: u64,
    n: u64,
    board: &Board,
    mut make: F,
) -> Stats {
    let mut stats = Stats::default();
    for i in 0..n {
        let game_seed = seed.wrapping_add(i);
        play_game(game_seed, board, &mut make(game_seed), &mut stats);
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::RandomPolicy;

    #[test]
    fn merged_halves_equal_the_whole_batch() {
        let board = Board::standard();
        let mut merged = play_many(1, 5, &board, RandomPolicy::seats);
        merged.merge(&play_many(6, 7, &board, RandomPolicy::seats));
        assert_eq!(merged, play_many(1, 12, &board, RandomPolicy::seats));
    }

    #[test]
    fn a_mixed_table_asks_each_seat_its_own_policy() {
        let board = Board::standard();
        let mixed = play_many(3, 4, &board, |seed| {
            let [a, b, c, d] = RandomPolicy::seats(seed);
            (a, b, c, d)
        });
        assert_eq!(mixed, play_many(3, 4, &board, RandomPolicy::seats));
    }

    #[test]
    fn random_games_finish() {
        let board = Board::standard();
        let stats = play_many(1, 40, &board, RandomPolicy::seats);
        assert_eq!(stats.games, 40);
        assert_eq!(stats.stalemates, 0, "no game should hit the action cap");
        assert_eq!(
            stats.winners.iter().sum::<u64>(),
            40,
            "every game must have a winner"
        );
        // Bound to a local so the message argument is evaluated on the happy path
        // too: a call that only runs when an assertion fails is a call nothing
        // exercises.
        let dpg = stats.decisions_per_game();
        assert!(dpg > 100.0, "suspiciously short games: {dpg}");
    }

    /// Every game in a batch is the game its own seed produces on its own.
    ///
    /// This is what the policy factory buys. Before it, the generator carried
    /// over between games, so reproducing game *i* of a batch meant replaying the
    /// *i* games in front of it.
    #[test]
    fn a_game_in_a_batch_is_the_same_game_on_its_own() {
        let board = Board::standard();
        let batch = play_many(500, 6, &board, RandomPolicy::seats);

        let mut alone = Stats::default();
        for i in 0..6u64 {
            let seed = 500 + i;
            play_game(seed, &board, &mut RandomPolicy::seats(seed), &mut alone);
        }
        assert_eq!(batch, alone, "a batch is not its games run one at a time");
    }

    #[test]
    fn the_phase_histograms_add_up_to_the_totals() {
        let board = Board::standard();
        let stats = play_many(1, 40, &board, RandomPolicy::seats);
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
        let a = play_many(7, 5, &board, RandomPolicy::seats);
        let b = play_many(7, 5, &board, RandomPolicy::seats);
        assert_eq!(a, b);
    }

    /// The action bound, and the two tallies that hang off it.
    ///
    /// Every other test in the suite asserts `stalemates == 0`, which a counter
    /// that never incremented would also satisfy. Capping a real game part-way
    /// through is the only way to see the branch run.
    #[test]
    fn a_capped_game_is_a_stalemate_with_no_winner() {
        let board = Board::standard();
        let mut stats = Stats::default();
        let out = play_game_capped(1, &board, &mut RandomPolicy::seats(1), &mut stats, 50);

        assert_eq!(out.actions, 50, "the cap is the number of actions applied");
        assert_eq!(out.winner, None, "an abandoned game has no winner");
        assert_eq!(stats.stalemates, 1);
        assert_eq!(stats.games, 1);
        assert_eq!(
            stats.winners.iter().sum::<u64>(),
            0,
            "an abandoned game must not be credited to any seat"
        );
    }

    /// A game whose last action is also the capped one is a win, not both.
    ///
    /// The bound used to be checked without asking whether the game had just
    /// ended, so such a game incremented `stalemates` *and* was returned with a
    /// winner — one game in two mutually exclusive tallies.
    #[test]
    fn a_game_that_ends_on_the_capped_action_is_not_a_stalemate() {
        let board = Board::standard();

        // Find the exact length of a real game, then cap at precisely that.
        let mut probe = Stats::default();
        let full = play_game(1, &board, &mut RandomPolicy::seats(1), &mut probe);
        assert_eq!(probe.stalemates, 0);

        let mut stats = Stats::default();
        let out = play_game_capped(
            1,
            &board,
            &mut RandomPolicy::seats(1),
            &mut stats,
            full.actions,
        );
        assert_eq!(out.winner, full.winner, "same game, same winner");
        assert_eq!(
            stats.stalemates, 0,
            "a game that finished on the capped action is not abandoned"
        );
        assert_eq!(stats.winners.iter().sum::<u64>(), 1);
    }

    /// The `games == 0` guards in the three ratio methods.
    ///
    /// They are there so a caller cannot divide by zero; nothing reached them,
    /// because every other test measures a batch that ran.
    #[test]
    fn an_empty_stats_reports_zero_rather_than_dividing_by_zero() {
        let empty = Stats::default();
        assert_eq!(empty.games, 0);
        assert_eq!(empty.decisions_per_game(), 0.0);
        assert_eq!(empty.actions_per_game(), 0.0);
        assert_eq!(empty.turns_per_game(), 0.0);
        assert_eq!(empty.win_rates(), [0.0; N_PLAYERS]);
    }

    /// `actions_per_game` and `turns_per_game` on a batch that ran.
    ///
    /// Both were reachable only from the `#[ignore]`d throughput gate and from
    /// the CLI, so a normal test run never called either — including the one the
    /// README calls "the number that survives every change to the decision
    /// model".
    #[test]
    fn the_per_game_ratios_agree_with_their_totals() {
        let board = Board::standard();
        let stats = play_many(1, 8, &board, RandomPolicy::seats);
        assert_eq!(stats.games, 8);
        assert!((stats.actions_per_game() - stats.actions as f64 / 8.0).abs() < 1e-9);
        assert!((stats.turns_per_game() - stats.turns as f64 / 8.0).abs() < 1e-9);
        assert!((stats.decisions_per_game() - stats.decisions as f64 / 8.0).abs() < 1e-9);
        // Actions exceed decisions because forced positions are elided from one
        // and not the other, and turns are far fewer than either.
        assert!(stats.actions_per_game() > stats.decisions_per_game());
        assert!(stats.decisions_per_game() > stats.turns_per_game());
        assert!((stats.win_rates().iter().sum::<f64>() - 1.0).abs() < 1e-9);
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
