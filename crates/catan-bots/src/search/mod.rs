//! System 2: looking ahead. Every search runs in worlds sampled by a
//! [`Determinizer`].

mod alphabeta;
mod mcts;
mod turn;
mod value_bot;

pub use alphabeta::ExpectiAlphaBetaBot;
pub use mcts::{MctsConfig, SoIsmctsBot};
pub use turn::{TurnConfig, TurnSearchBot};
pub use value_bot::ValueFunctionBot;

use catan_core::{Board, GameState, LegalActions};
use catan_obs::{BeliefTracker, ObserverView};

/// System 2, or the lack of it: anything that picks a move from what its seat
/// may see. The baselines that do not look ahead implement it too.
pub trait Search {
    /// The index into `la` of the chosen action. `la` may offer fewer actions
    /// than the rules allow, since a referee can rule one out, so choose only
    /// from it.
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32;
}

/// The plug for a belief model: propose a full state the observer cannot tell
/// from the real one, with dice seeded from `rng`. It receives only the view,
/// so an implementation cannot peek.
pub trait Determinizer {
    fn sample(&mut self, view: &ObserverView, board: &Board, rng: &mut u64) -> GameState;

    /// The card counting behind the samples, for an evaluator that reads it.
    fn counts(&self, view: &ObserverView) -> BeliefTracker {
        BeliefTracker::from_view(view)
    }
}

/// A tracker fed with the game's events samples by counting cards.
impl Determinizer for BeliefTracker {
    fn sample(&mut self, view: &ObserverView, board: &Board, rng: &mut u64) -> GameState {
        self.determinize(view, board, rng)
    }

    fn counts(&self, _view: &ObserverView) -> BeliefTracker {
        *self
    }
}

/// Sampling with no history, which is all a
/// [`Policy`](catan_core::policy::Policy) has: it is not handed the events.
#[derive(Clone, Copy, Debug, Default)]
pub struct FromView;

impl Determinizer for FromView {
    fn sample(&mut self, view: &ObserverView, board: &Board, rng: &mut u64) -> GameState {
        BeliefTracker::from_view(view).determinize(view, board, rng)
    }
}
