//! System 2: looking ahead. Every search runs in worlds built by
//! [`crate::view::PlayerView::world`].

mod alphabeta;
mod mcts;
mod turn;
mod value_bot;

pub use alphabeta::ExpectiAlphaBetaBot;
pub use mcts::{MctsConfig, SoIsmctsBot};
pub use turn::{TurnConfig, TurnSearchBot};
pub use value_bot::ValueFunctionBot;

use catan_core::{Board, GameState, LegalActions};

use crate::view::{Determinizer, PlayerView};

/// System 2, or the lack of it: anything that picks a move from what its seat
/// may see. The baselines that do not look ahead implement it too.
pub trait Search {
    /// The index into `la` of the chosen action.
    fn decide(&mut self, view: &PlayerView<'_>, board: &Board, la: &LegalActions) -> u32;
}

/// Sample one world consistent with `view`, seeding it from the bot's stream.
fn sample_world<D: Determinizer>(
    determinizer: &mut D,
    view: &PlayerView<'_>,
    board: &Board,
    rng: &mut u64,
) -> GameState {
    let hidden = determinizer.sample(view, rng);
    let seed = (u64::from(catan_core::rng::next_u32(rng)) << 32)
        | u64::from(catan_core::rng::next_u32(rng));
    view.world(board, &hidden, seed)
}
