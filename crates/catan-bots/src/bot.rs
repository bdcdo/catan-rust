//! The baselines that do not look ahead, the adapter
//! to the engine, and the enum that seats different bots at one table.

use std::time::Duration;

use catan_core::action::*;
use catan_core::policy::Policy;
use catan_core::{Board, LegalActions, PlayerView};
use catan_obs::ObserverView;

use crate::eval::{HeuristicEvaluator, ValueWeights};
use crate::search::{ExpectiAlphaBetaBot, Search, SoIsmctsBot, TurnSearchBot, ValueFunctionBot};

/// Adapts a [`Search`] to the engine's `Policy`: the borrowed view is copied
/// into the value a search keeps.
#[derive(Clone)]
pub struct Seated<B>(pub B);

impl<B: Search> Policy for Seated<B> {
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, _n: u32) -> u32 {
        self.0.decide(&view.into(), board, la)
    }
}

/// Always the first legal action. The same position always gets the same move,
/// which is what makes a replay bug obvious.
#[derive(Clone, Copy, Debug, Default)]
pub struct FirstBot;

impl Search for FirstBot {
    fn decide(&mut self, _view: &ObserverView, _board: &Board, _la: &LegalActions) -> u32 {
        0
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
    fn decide(&mut self, _view: &ObserverView, _board: &Board, la: &LegalActions) -> u32 {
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
    fn decide(&mut self, _view: &ObserverView, _board: &Board, la: &LegalActions) -> u32 {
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
    First(FirstBot),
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
    First,
    Random,
    Weighted,
    Value,
    AlphaBeta,
    Turn,
    Mcts,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::First,
        Kind::Random,
        Kind::Weighted,
        Kind::Value,
        Kind::AlphaBeta,
        Kind::Turn,
        Kind::Mcts,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::First => "first",
            Kind::Random => "random",
            Kind::Weighted => "weighted",
            Kind::Value => "value",
            Kind::AlphaBeta => "alphabeta",
            Kind::Turn => "turn",
            Kind::Mcts => "mcts",
        }
    }

    pub fn parse(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The bot with its default settings.
    pub fn build(self, seed: u64) -> AnyBot {
        match self {
            Kind::First => AnyBot::First(FirstBot),
            Kind::Random => AnyBot::Random(RandomBot::new(seed)),
            Kind::Weighted => AnyBot::Weighted(WeightedRandomBot::new(seed)),
            Kind::Value => AnyBot::Value(ValueFunctionBot::new(seed, ValueWeights::CATANATRON)),
            Kind::AlphaBeta => AnyBot::AlphaBeta(ExpectiAlphaBetaBot::new(seed)),
            Kind::Turn => AnyBot::Turn(TurnSearchBot::new(seed, HeuristicEvaluator::default())),
            Kind::Mcts => AnyBot::Mcts(SoIsmctsBot::new(seed, HeuristicEvaluator::default())),
        }
    }
}

impl AnyBot {
    pub fn kind(&self) -> Kind {
        match self {
            AnyBot::First(_) => Kind::First,
            AnyBot::Random(_) => Kind::Random,
            AnyBot::Weighted(_) => Kind::Weighted,
            AnyBot::Value(_) => Kind::Value,
            AnyBot::AlphaBeta(_) => Kind::AlphaBeta,
            AnyBot::Turn(_) => Kind::Turn,
            AnyBot::Mcts(_) => Kind::Mcts,
        }
    }

    /// Gives each decision of alpha-beta and MCTS this much wall-clock. The
    /// other bots do not search against a clock and are left as they are.
    pub fn set_time_budget(&mut self, budget: Duration) {
        match self {
            AnyBot::AlphaBeta(b) => b.time_budget = Some(budget),
            AnyBot::Mcts(b) => b.config.time_budget = Some(budget),
            _ => {}
        }
    }
}

impl Search for AnyBot {
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32 {
        match self {
            AnyBot::First(b) => b.decide(view, board, la),
            AnyBot::Random(b) => b.decide(view, board, la),
            AnyBot::Weighted(b) => b.decide(view, board, la),
            AnyBot::Value(b) => b.decide(view, board, la),
            AnyBot::AlphaBeta(b) => b.decide(view, board, la),
            AnyBot::Turn(b) => b.decide(view, board, la),
            AnyBot::Mcts(b) => b.decide(view, board, la),
        }
    }
}
