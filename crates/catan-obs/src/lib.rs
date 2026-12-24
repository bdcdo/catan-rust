//! What one seat at the table can know, and nothing else.
//!
//! [`PlayerView`] draws the line between the public, the derivable and the
//! hidden, and lends a seat the public part and its own cards; it is what a
//! [`Policy`](catan_core::policy::Policy) is handed. [`ObserverView`] is the
//! same thing as a value. [`BeliefTracker`] is the derivable part. [`encode`]
//! turns both into graph features, and takes no `GameState`, so hidden
//! information has no path into a tensor. [`BeliefTracker::determinize`] fills
//! the hidden part back in with a sample, for search.
//!
//! Every per-seat array in an observation is **egocentric**: index 0 is the
//! observer, then the seats in turn order, `(me, +1, +2, +3)`.
//!
//! Nothing here allocates.

pub mod belief;
mod determinize;
pub mod graph;
pub mod view;

pub use belief::{BeliefTracker, HandBelief};
pub use graph::{
    EncodeOptions, F_E, F_G, F_H, F_V, GraphObs, GraphObsMut, action_from_index, action_index,
    encode,
};
pub use catan_core::view::PlayerView;
pub use view::{ObserverView, SeatView, absolute_seat, relative_seat};

pub use catan_core::action::ACTION_SPACE;

/// Version of what the features and the action mask **mean**. Bump it whenever
/// a channel is added, moved, rescaled or redefined, so that weights trained on
/// one layout are never fed another.
pub const OBS_SCHEMA: u32 = 1;
