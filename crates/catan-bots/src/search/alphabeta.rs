//! Alpha-beta with chance nodes, after Catanatron's `AlphaBetaPlayer`.
//!
//! Paranoid: the searching seat maximises its own score and every other seat
//! minimises it. A ply is one of Catanatron's actions (`docs/M3-adapter.md` §9):
//! forced actions use up depth, and a two-position play is one edge.

use std::time::{Duration, Instant};

use catan_core::{Action, Board, GameState, LegalActions, Phase, rules};
use catan_obs::ObserverView;

use super::{Determinizer, FromView, Search};
use crate::chance::{candidates, index_of, is_continuation, outcomes, resolve_discards};
use crate::eval::{Score, ValueWeights};

/// Deepest iteration tried under a time budget.
const MAX_DEPTH: u32 = 16;

#[derive(Clone, Debug)]
pub struct ExpectiAlphaBetaBot<S = ValueWeights> {
    pub scorer: S,
    pub depth: u32,
    /// Deepen one ply at a time until this much time has passed, ignoring
    /// `depth`. An iteration cut short is thrown away; depth 1 always finishes.
    /// The choice then depends on the machine's speed.
    pub time_budget: Option<Duration>,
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
            time_budget: None,
            catanatron_pruning: false,
            rng: catan_core::rng::seed_state(seed),
        }
    }
}

/// One decision: the tree under a sampled world.
struct Tree<'a, S> {
    board: &'a Board,
    scorer: &'a mut S,
    me: u8,
    catanatron_pruning: bool,
    /// Past this, every position is a leaf.
    deadline: Option<Instant>,
}

impl<S: Score> Tree<'_, S> {
    fn expired(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    fn node(&mut self, s: &GameState, depth: u32, alpha: f64, beta: f64) -> f64 {
        if depth == 0 || s.phase == Phase::GameOver || self.expired() {
            return self.scorer.score(&ObserverView::of(s, self.me), self.board);
        }
        let actions = candidates(s, &rules::generate(s));
        self.best(s, &actions, depth, alpha, beta).0
    }

    /// The best of `actions` for whoever is to move, and its value.
    fn best(
        &mut self,
        s: &GameState,
        actions: &[Action],
        depth: u32,
        mut alpha: f64,
        mut beta: f64,
    ) -> (f64, Action) {
        let maximizing = s.current == self.me;
        let mut best = (
            if maximizing {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            actions[0],
        );
        for &a in actions {
            let v = self.edge(s, a, depth, alpha, beta);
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
    fn edge(&mut self, s: &GameState, a: Action, depth: u32, alpha: f64, beta: f64) -> f64 {
        let children = outcomes(s, self.board, a, self.me);
        let (alpha, beta) = if children.len() == 1 || self.catanatron_pruning {
            (alpha, beta)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let mut total = 0.0;
        for (p, mut next) in children {
            resolve_discards(&mut next, self.board);
            let v = if is_continuation(next.phase) {
                let actions = candidates(&next, &rules::generate(&next));
                self.best(&next, &actions, depth, alpha, beta).0
            } else {
                self.node(&next, depth - 1, alpha, beta)
            };
            total += p * v;
        }
        total
    }
}

impl<S: Score> Search for ExpectiAlphaBetaBot<S> {
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        let s = FromView.sample(view, board, &mut self.rng);
        let actions = candidates(&s, la);
        let mut tree = Tree {
            board,
            scorer: &mut self.scorer,
            me: view.seat,
            catanatron_pruning: self.catanatron_pruning,
            deadline: None,
        };
        let search = |tree: &mut Tree<S>, depth| {
            let (lo, hi) = (f64::NEG_INFINITY, f64::INFINITY);
            tree.best(&s, &actions, depth, lo, hi).1
        };
        let Some(budget) = self.time_budget else {
            return index_of(la, search(&mut tree, self.depth.max(1)));
        };
        let deadline = Instant::now() + budget;
        let mut a = search(&mut tree, 1);
        tree.deadline = Some(deadline);
        for depth in 2..=MAX_DEPTH {
            let deeper = search(&mut tree, depth);
            if tree.expired() {
                break;
            }
            a = deeper;
        }
        index_of(la, a)
    }
}
