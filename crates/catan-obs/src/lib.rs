//! What one seat at the table can know, and nothing else.
//!
//! The information in a game of Catan splits three ways:
//!
//! - **Public** — on the board, the bank, hand sizes, how many development
//!   cards each seat holds, the cards already played, public victory points.
//! - **Derivable** — inferable from the public event log: which resources an
//!   opponent probably (or certainly) holds, how long they have been sitting on
//!   a development card. Counting cards is playing well, not cheating.
//! - **Hidden** — the identity of held cards and the composition of the
//!   remaining development deck.
//!
//! [`ObserverView`] is the public column plus the seat's own cards.
//! [`BeliefTracker`] is the derivable one. [`encode`] turns both into graph
//! features, and takes no `GameState`, so hidden information has no path into a
//! tensor. [`BeliefTracker::determinize`] fills the hidden column back in with
//! a sample, for search.
//!
//! Every per-seat array in an observation is **egocentric**: index 0 is the
//! observer, then the seats in turn order, `(me, +1, +2, +3)`.
//!
//! Nothing here allocates.

pub mod belief;
mod determinize;
pub mod graph;
pub mod policy;
pub mod view;

pub use belief::{BeliefTracker, HandBelief};
pub use graph::{
    EncodeOptions, F_E, F_G, F_H, F_V, GraphObs, GraphObsMut, action_from_index, action_index,
    encode,
};
pub use policy::{Hygienic, ObservedPolicy};
pub use view::{ObserverView, SeatView, absolute_seat, relative_seat};

pub use catan_core::action::ACTION_SPACE;

/// Version of what the features and the action mask **mean**. Bump it whenever
/// a channel is added, moved, rescaled or redefined, so that weights trained on
/// one layout are never fed another.
pub const OBS_SCHEMA: u32 = 1;
