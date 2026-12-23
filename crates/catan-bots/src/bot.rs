//! The two baselines that do not look ahead, the adapter
//! to the engine, and the enum that seats different bots at one table.

use catan_core::action::*;
use catan_core::policy::Policy;
use catan_core::{Board, GameState, LegalActions};

use crate::eval::{HeuristicEvaluator, ValueWeights};
use crate::search::{ExpectiAlphaBetaBot, Search, SoIsmctsBot, TurnSearchBot, ValueFunctionBot};
use crate::view::PlayerView;

/// Adapts a [`Search`] to the engine's `Policy`, which hands out the whole state.
/// This is where the state is narrowed to a view.
#[derive(Clone)]
pub struct Seated<B>(pub B);

impl<B: Search> Policy for Seated<B> {
    fn choose(&mut self, s: &GameState, board: &Board, la: &LegalActions, _n: u32) -> u32 {
        self.0.decide(&PlayerView::new(s, s.current), board, la)
    }
}

/// Uniform random over the legal actions.
#[derive(Clone, Debug)]
pub struct RandomBot {
    rng: u64,
}

impl RandomBot {
    pub fn new(seed: u64) -> RandomBot {
        RandomBot {
            rng: catan_core::rng::seed_state(seed),
        }
    }
}

impl Search for RandomBot {
    fn decide(&mut self, _view: &PlayerView<'_>, _board: &Board, la: &LegalActions) -> u32 {
        catan_core::rng::below(&mut self.rng, la.count())
    }
}

/// Relative odds of each action, by kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionWeights(pub [u32; N_KINDS]);

impl ActionWeights {
    /// Catanatron's `WeightedRandomPlayer`: city 10000, settlement 1000,
    /// development card 100, everything else 1.
    pub const CATANATRON: ActionWeights = {
        let mut w = [1; N_KINDS];
        w[K_BUILD_CITY as usize] = 10_000;
        w[K_BUILD_SETTLEMENT as usize] = 1_000;
        w[K_BUY_DEV as usize] = 100;
        ActionWeights(w)
    };

    /// The same, with roads also preferred to ending the turn.
    pub const WITH_ROADS: ActionWeights = {
        let mut w = Self::CATANATRON.0;
        w[K_BUILD_ROAD as usize] = 10;
        ActionWeights(w)
    };
}

#[derive(Clone, Debug)]
pub struct WeightedRandomBot {
    pub weights: ActionWeights,
    rng: u64,
}

impl WeightedRandomBot {
    pub fn new(seed: u64) -> WeightedRandomBot {
        WeightedRandomBot {
            weights: ActionWeights::WITH_ROADS,
            rng: catan_core::rng::seed_state(seed),
        }
    }
}

impl Search for WeightedRandomBot {
    fn decide(&mut self, _view: &PlayerView<'_>, _board: &Board, la: &LegalActions) -> u32 {
        let n = la.count();
        let weight = |k| self.weights.0[la.select(k).kind() as usize];
        let total: u32 = (0..n).map(weight).sum();
        if total == 0 {
            return catan_core::rng::below(&mut self.rng, n);
        }
        let mut pick = catan_core::rng::below(&mut self.rng, total);
        let mut k = 0;
        while pick >= weight(k) {
            pick -= weight(k);
            k += 1;
        }
        k
    }
}

/// Every bot in the ladder, so a mixed table stays statically dispatched.
#[derive(Clone)]
pub enum AnyBot {
    Random(RandomBot),
    Weighted(WeightedRandomBot),
    Value(ValueFunctionBot),
    AlphaBeta(ExpectiAlphaBetaBot),
    Turn(TurnSearchBot<HeuristicEvaluator>),
    Mcts(SoIsmctsBot<HeuristicEvaluator>),
}

/// The ladder, weakest rung first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Random,
    Weighted,
    Value,
    AlphaBeta,
    Turn,
    Mcts,
}

impl Kind {
    pub const ALL: [Kind; 6] = [
        Kind::Random,
        Kind::Weighted,
        Kind::Value,
        Kind::AlphaBeta,
        Kind::Turn,
        Kind::Mcts,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Random => "random",
            Kind::Weighted => "weighted",
            Kind::Value => "value",
            Kind::AlphaBeta => "alphabeta",
            Kind::Turn => "turn",
            Kind::Mcts => "mcts",
        }
    }

    /// The bot with its default settings.
    pub fn build(self, seed: u64) -> AnyBot {
        match self {
            Kind::Random => AnyBot::Random(RandomBot::new(seed)),
            Kind::Weighted => AnyBot::Weighted(WeightedRandomBot::new(seed)),
            Kind::Value => AnyBot::Value(ValueFunctionBot::new(seed, ValueWeights::CATANATRON)),
            Kind::AlphaBeta => AnyBot::AlphaBeta(ExpectiAlphaBetaBot::new(seed)),
            Kind::Turn => AnyBot::Turn(TurnSearchBot::new(seed, HeuristicEvaluator::default())),
            Kind::Mcts => AnyBot::Mcts(SoIsmctsBot::new(seed, HeuristicEvaluator::default())),
        }
    }
}

impl Search for AnyBot {
    fn decide(&mut self, view: &PlayerView<'_>, board: &Board, la: &LegalActions) -> u32 {
        match self {
            AnyBot::Random(b) => b.decide(view, board, la),
            AnyBot::Weighted(b) => b.decide(view, board, la),
            AnyBot::Value(b) => b.decide(view, board, la),
            AnyBot::AlphaBeta(b) => b.decide(view, board, la),
            AnyBot::Turn(b) => b.decide(view, board, la),
            AnyBot::Mcts(b) => b.decide(view, board, la),
        }
    }
}
