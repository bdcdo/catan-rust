//! The baselines that do not look ahead, the adapter
//! to the engine, and the enum that seats different bots at one table.

use catan_core::action::*;
use catan_core::policy::Policy;
use catan_core::{Board, LegalActions, PlayerView};
use catan_obs::ObserverView;

use crate::eval::HeuristicEvaluator;
use crate::search::{ExpectiAlphaBetaBot, Search, SoIsmctsBot, TurnSearchBot, ValueFunctionBot};
use crate::spec::BotSpec;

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
}

#[derive(Clone, Debug)]
pub struct WeightedRandomBot {
    pub weights: ActionWeights,
    rng: u64,
}

impl WeightedRandomBot {
    pub fn new(seed: u64) -> WeightedRandomBot {
        WeightedRandomBot {
            weights: ActionWeights::CATANATRON,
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
        BotSpec::from(self).build(seed)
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

#[cfg(test)]
mod tests {
    use super::*;
    use catan_core::GameState;
    use catan_core::legal::flag;

    /// The weights are the whole policy, so measure them.
    #[test]
    fn weighted_random_picks_in_proportion_to_its_weights() {
        let la = LegalActions {
            settlements: 0b1,
            cities: 0b10,
            flags: (1 << flag::BUY_DEV) | (1 << flag::END_TURN),
            ..LegalActions::EMPTY
        };
        let board = Board::standard();
        let view = ObserverView::of(&GameState::new(1, &board), 0);
        let mut bot = WeightedRandomBot::new(7);
        let mut seen = [0u32; 4];
        let draws = 200_000;
        for _ in 0..draws {
            seen[bot.decide(&view, &board, &la) as usize] += 1;
        }
        // Canonical order: settlement, city, end_turn (flag 1), buy_dev (flag 2).
        let weights = [1000.0, 10000.0, 1.0, 100.0];
        for (count, weight) in seen.iter().zip(weights) {
            let expected = weight / 11101.0 * draws as f64;
            assert!(
                (*count as f64 - expected).abs() < 5.0 * expected.sqrt() + 5.0,
                "{seen:?}"
            );
        }
    }
}
