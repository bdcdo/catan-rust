//! System 1: judging a position without looking ahead.
//!
//! An [`Evaluator`] is what a policy/value network would implement. Search code
//! is generic over it, so swapping the heuristic for a network changes no
//! search.

mod features;
mod priors;
mod value;

pub use features::{Features, extract};
pub use value::{ValueWeights, score};

use catan_core::{Board, LegalActions, N_PLAYERS, Phase};
use catan_obs::{BeliefTracker, ObserverView, absolute_seat};

/// What an evaluator says about a position.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// One weight per legal action, in `LegalActions` order, summing to one.
    pub priors: Vec<f32>,
    /// Each seat's probability of winning. All four, summing to one: this is a
    /// four-player game and no seat's value is the negation of another's.
    ///
    /// Indexed by **absolute** seat, not relative to the viewer: a network that
    /// answers in `(me, +1, +2, +3)` order has to be rotated to fit.
    pub value: [f32; N_PLAYERS],
}

pub trait Evaluator {
    /// Priors over `la`, the actions of the seat to move, and the value
    /// vector, both from what `view.seat` knows. Priors are only meaningful
    /// when the two are the same seat.
    fn evaluate(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Evaluation;

    /// The priors alone, for expanding a node.
    fn priors(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Vec<f32> {
        self.evaluate(view, board, la).priors
    }

    /// The value vector alone, for leaves.
    fn value(&mut self, view: &ObserverView, board: &Board) -> [f32; N_PLAYERS] {
        self.evaluate(view, board, &LegalActions::EMPTY).value
    }

    /// Whether judging reads card counting, as a network trained on it does.
    ///
    /// [`SoIsmctsBot`](crate::search::SoIsmctsBot) then keeps a
    /// [`BeliefTracker`] per seat along each line it simulates and calls only
    /// [`evaluate_counted`](Evaluator::evaluate_counted), always from the seat
    /// to move and once for a new node, keeping the priors of that call for
    /// when the node is expanded.
    fn counts_cards(&self) -> bool {
        false
    }

    /// [`evaluate`](Evaluator::evaluate) with `view.seat`'s card counting.
    fn evaluate_counted(
        &mut self,
        view: &ObserverView,
        counts: &BeliefTracker,
        board: &Board,
        la: &LegalActions,
    ) -> Evaluation {
        let _ = counts;
        self.evaluate(view, board, la)
    }
}

/// One number for `view.seat`, for the searches that rank positions by a
/// scalar. [`ValueWeights`] scores on Catanatron's own scale, which a
/// probability cannot hold; any [`Evaluator`] scores by its value head.
pub trait Score {
    fn score(&mut self, view: &ObserverView, board: &Board) -> f64;
}

impl Score for ValueWeights {
    fn score(&mut self, view: &ObserverView, board: &Board) -> f64 {
        value::score(&extract(view, board, view.seat as usize), self)
    }
}

impl<E: Evaluator> Score for E {
    fn score(&mut self, view: &ObserverView, board: &Board) -> f64 {
        f64::from(self.value(view, board)[view.seat as usize])
    }
}

/// The hand-written evaluator: the value function's features for the value head
/// and a few rules of thumb for the priors.
#[derive(Clone, Copy, Debug)]
pub struct HeuristicEvaluator {
    /// Weights in log-odds units: the value vector is a softmax over the seats'
    /// scores, so a difference of 1.0 means `e` times the odds.
    pub weights: ValueWeights,
}

impl Default for HeuristicEvaluator {
    fn default() -> Self {
        HeuristicEvaluator {
            weights: ValueWeights::WIN_PROB,
        }
    }
}

impl Evaluator for HeuristicEvaluator {
    fn evaluate(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Evaluation {
        Evaluation {
            priors: priors::priors(view, board, la),
            value: self.value(view, board),
        }
    }

    fn priors(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Vec<f32> {
        priors::priors(view, board, la)
    }

    fn value(&mut self, view: &ObserverView, board: &Board) -> [f32; N_PLAYERS] {
        if let Some(won) = winner_value(view) {
            return won;
        }
        let z = std::array::from_fn(|p| score(&extract(view, board, p), &self.weights));
        softmax(z).map(|x| x as f32)
    }
}

/// The value of a finished game, which has a winner and no estimate; `None`
/// while it runs. Only the turn owner can win.
pub fn winner_value(view: &ObserverView) -> Option<[f32; N_PLAYERS]> {
    (view.phase == Phase::GameOver).then(|| {
        let winner = absolute_seat(view.seat, view.turn_owner) as usize;
        std::array::from_fn(|p| if p == winner { 1.0 } else { 0.0 })
    })
}

/// Logits to probabilities, as a policy head's last step.
pub fn softmax_in_place(logits: &mut [f32]) {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in logits.iter_mut() {
        *x = (*x - top).exp();
    }
    let sum: f32 = logits.iter().sum();
    for x in logits {
        *x /= sum;
    }
}

/// The value head's last step: the seats' scores, in log-odds, as
/// probabilities of winning.
pub fn softmax(z: [f64; N_PLAYERS]) -> [f64; N_PLAYERS] {
    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp = z.map(|x| (x - top).exp());
    let sum: f64 = exp.iter().sum();
    exp.map(|x| x / sum)
}
