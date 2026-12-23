//! Bots for `catan-core`, split into what judges a position ([`eval`]) and what
//! looks ahead ([`search`]).
//!
//! # The information boundary
//!
//! A [`Search`] is handed a [`PlayerView`], never a `GameState`. The view
//! exposes what a player at the table knows: the board, everybody's card
//! *counts*, and their own cards. Searching needs a full state to apply actions
//! to, so [`PlayerView::world`] builds one from the view plus a *guess* about
//! the hidden cards, with a generator the caller seeds. The real state's cards
//! and dice never reach a search.

pub mod bot;
pub mod chance;
pub mod eval;
pub mod ladder;
pub mod search;
pub mod view;

pub use bot::{AnyBot, Seated};
pub use eval::{Evaluation, Evaluator, HeuristicEvaluator, Score, ValueWeights};
pub use search::Search;
pub use view::{Determinizer, Hidden, PlayerView, UniformDeterminizer};
