//! Greedy one-ply play on the value function (Catanatron's
//! `ValueFunctionPlayer`).
//!
//! Where theirs executes a chance action once and scores whatever came out,
//! this one takes the expectation.

use catan_core::{Action, Board, GameState, LegalActions};

use super::Search;
use crate::chance::{candidates, index_of, is_continuation, outcomes};
use crate::eval::{Score, ValueWeights};
use crate::view::{PlayerView, UniformDeterminizer};

#[derive(Clone, Debug)]
pub struct ValueFunctionBot<S = ValueWeights> {
    pub scorer: S,
    rng: u64,
}

impl<S: Score> ValueFunctionBot<S> {
    pub fn new(seed: u64, scorer: S) -> ValueFunctionBot<S> {
        ValueFunctionBot {
            scorer,
            rng: catan_core::rng::seed_state(seed),
        }
    }

    /// Expected score of playing `a`, following through the rest of the play.
    fn expected(&mut self, s: &GameState, board: &Board, a: Action, me: u8) -> f64 {
        let mut total = 0.0;
        for (p, next) in outcomes(s, board, a, me) {
            let v = if is_continuation(next.phase) && next.current == me {
                let mut best = f64::NEG_INFINITY;
                for b in candidates(&next, &catan_core::rules::generate(&next)) {
                    best = best.max(self.expected(&next, board, b, me));
                }
                best
            } else {
                self.scorer.score(&PlayerView::new(&next, me), board)
            };
            total += p * v;
        }
        total
    }
}

impl<S: Score> Search for ValueFunctionBot<S> {
    fn decide(&mut self, view: &PlayerView<'_>, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        let s = super::sample_world(&mut UniformDeterminizer, view, board, &mut self.rng);
        let mut best: Option<(f64, Action)> = None;
        for a in candidates(&s, la) {
            let v = self.expected(&s, board, a, view.seat());
            // Strictly greater: ties go to the first in canonical order.
            if best.is_none_or(|(b, _)| v > b) {
                best = Some((v, a));
            }
        }
        index_of(la, best.expect("no candidate").1)
    }
}
