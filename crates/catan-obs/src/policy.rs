//! Policies that are only ever shown an [`ObserverView`].

use catan_core::board::Board;
use catan_core::legal::LegalActions;
use catan_core::policy::Policy;
use catan_core::state::GameState;

use crate::view::ObserverView;

/// [`Policy`] without the hidden information: the signature has no
/// `GameState` in it.
pub trait ObservedPolicy {
    /// Return an index `< n` into `legal`'s canonical order.
    fn choose(&mut self, view: &ObserverView, board: &Board, legal: &LegalActions, n: u32) -> u32;
}

/// Run an [`ObservedPolicy`] anywhere the engine wants a [`Policy`].
#[derive(Clone, Debug, Default)]
pub struct Hygienic<P>(pub P);

impl<P: ObservedPolicy> Policy for Hygienic<P> {
    #[inline]
    fn choose(&mut self, s: &GameState, board: &Board, legal: &LegalActions, n: u32) -> u32 {
        self.0
            .choose(&ObserverView::of(s, s.current), board, legal, n)
    }
}
