//! Alpha-beta with chance nodes, after Catanatron's `AlphaBetaPlayer`.
//!
//! Paranoid: the searching seat maximises its own score and every other seat
//! minimises it. A ply is one of Catanatron's actions (`docs/M3-adapter.md` §9):
//! forced actions use up depth, and a two-position play is one edge.

use catan_core::{Action, Board, GameState, LegalActions, Phase, rules};

use super::Search;
use crate::chance::{candidates, index_of, is_continuation, outcomes, resolve_discards};
use crate::eval::{Score, ValueWeights};
use crate::view::{PlayerView, UniformDeterminizer};

#[derive(Clone, Debug)]
pub struct ExpectiAlphaBetaBot<S = ValueWeights> {
    pub scorer: S,
    pub depth: u32,
    /// Catanatron passes the alpha-beta window into the children of a chance
    /// node, which can cut a branch whose expectation was not yet settled. Set
    /// this to reproduce that; by default the window is reopened there.
    pub catanatron_pruning: bool,
    rng: u64,
}

impl ExpectiAlphaBetaBot {
    /// Depth 2 with Catanatron's default weights.
    pub fn new(seed: u64) -> ExpectiAlphaBetaBot {
        ExpectiAlphaBetaBot::with_scorer(seed, ValueWeights::CATANATRON)
    }
}

impl<S: Score> ExpectiAlphaBetaBot<S> {
    /// Depth 2, judging leaves with `scorer`.
    pub fn with_scorer(seed: u64, scorer: S) -> ExpectiAlphaBetaBot<S> {
        ExpectiAlphaBetaBot {
            scorer,
            depth: 2,
            catanatron_pruning: false,
            rng: catan_core::rng::seed_state(seed),
        }
    }

    fn leaf(&mut self, s: &GameState, board: &Board, me: u8) -> f64 {
        self.scorer.score(&PlayerView::new(s, me), board)
    }

    fn node(
        &mut self,
        s: &GameState,
        board: &Board,
        me: u8,
        depth: u32,
        alpha: f64,
        beta: f64,
    ) -> f64 {
        if depth == 0 || s.phase == Phase::GameOver {
            return self.leaf(s, board, me);
        }
        let actions = candidates(s, &rules::generate(s));
        self.best(s, board, me, &actions, depth, alpha, beta).0
    }

    /// The best of `actions` for whoever is to move, and its value.
    #[allow(clippy::too_many_arguments)]
    fn best(
        &mut self,
        s: &GameState,
        board: &Board,
        me: u8,
        actions: &[Action],
        depth: u32,
        mut alpha: f64,
        mut beta: f64,
    ) -> (f64, Action) {
        let maximizing = s.current == me;
        let mut best = (
            if maximizing {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            actions[0],
        );
        for &a in actions {
            let v = self.edge(s, board, me, a, depth, alpha, beta);
            if maximizing {
                if v > best.0 {
                    best = (v, a);
                }
                alpha = alpha.max(best.0);
            } else {
                if v < best.0 {
                    best = (v, a);
                }
                beta = beta.min(best.0);
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }

    /// Expected value of one action.
    #[allow(clippy::too_many_arguments)]
    fn edge(
        &mut self,
        s: &GameState,
        board: &Board,
        me: u8,
        a: Action,
        depth: u32,
        alpha: f64,
        beta: f64,
    ) -> f64 {
        let children = outcomes(s, board, a, me);
        let (alpha, beta) = if children.len() == 1 || self.catanatron_pruning {
            (alpha, beta)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let mut total = 0.0;
        for (p, mut next) in children {
            resolve_discards(&mut next, board);
            let v = if is_continuation(next.phase) {
                let actions = candidates(&next, &rules::generate(&next));
                self.best(&next, board, me, &actions, depth, alpha, beta).0
            } else {
                self.node(&next, board, me, depth - 1, alpha, beta)
            };
            total += p * v;
        }
        total
    }
}

impl<S: Score> Search for ExpectiAlphaBetaBot<S> {
    fn decide(&mut self, view: &PlayerView<'_>, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        let s = super::sample_world(&mut UniformDeterminizer, view, board, &mut self.rng);
        let actions = candidates(&s, la);
        let (_, a) = self.best(
            &s,
            board,
            view.seat(),
            &actions,
            self.depth.max(1),
            f64::NEG_INFINITY,
            f64::INFINITY,
        );
        index_of(la, a)
    }
}
