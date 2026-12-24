//! Bots for `catan-core`, split into what judges a position ([`eval`]) and what
//! looks ahead ([`search`]).
//!
//! # The information boundary
//!
//! A [`Search`] is handed [`catan_obs`]'s [`ObserverView`](catan_obs::ObserverView),
//! never a `GameState`: the board, everybody's card *counts*, and its own cards.
//! Searching needs a full state to apply actions to, so a
//! [`Determinizer`] samples one the observer cannot tell from the real one. The
//! real state's cards and dice never reach a search.

pub mod bot;
pub mod chance;
pub mod eval;
pub mod ladder;
pub mod search;
pub mod spec;

pub use bot::{AnyBot, Seated};
pub use eval::{Evaluation, Evaluator, HeuristicEvaluator, Score, ValueWeights};
pub use search::{Determinizer, FromView, Search};
pub use spec::BotSpec;
