//! The built-in policies, and how a seat is named on the command line.

use catan_core::action::K_BUY_DEV;
use catan_core::legal::{LegalActions, flag};
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::{Board, PlayerView};

/// Random choice skewed towards building, with the weights of Catanatron's
/// `WeightedRandomPlayer`: city 10000, settlement 1000, development card 100,
/// everything else 1.
#[derive(Clone)]
pub struct WeightedRandom {
    rng: u64,
}

const CITY: u32 = 10_000;
const SETTLEMENT: u32 = 1_000;
const DEVELOPMENT: u32 = 100;

impl WeightedRandom {
    pub fn new(seed: u64) -> WeightedRandom {
        WeightedRandom {
            rng: catan_core::rng::seed_state(seed),
        }
    }
}

impl Policy for WeightedRandom {
    fn choose(&mut self, _: PlayerView<'_>, _: &Board, la: &LegalActions, n: u32) -> u32 {
        // Canonical order puts settlements first, then cities.
        let settlements = la.settlements.count_ones();
        let cities = la.cities.count_ones();
        let buy = (la.flags >> flag::BUY_DEV) & 1;
        let rest = n - settlements - cities;
        let total = settlements * SETTLEMENT + cities * CITY + rest + buy * (DEVELOPMENT - 1);
        let mut r = catan_core::rng::below(&mut self.rng, total);
        if r < settlements * SETTLEMENT {
            return r / SETTLEMENT;
        }
        r -= settlements * SETTLEMENT;
        if r < cities * CITY {
            return settlements + r / CITY;
        }
        r -= cities * CITY;
        let mut k = settlements + cities;
        loop {
            let weight = if la.select(k).kind() == K_BUY_DEV {
                DEVELOPMENT
            } else {
                1
            };
            if r < weight {
                return k;
            }
            r -= weight;
            k += 1;
        }
    }
}

#[derive(Clone)]
pub enum Builtin {
    Random(RandomPolicy),
    Weighted(WeightedRandom),
}

impl Policy for Builtin {
    fn choose(&mut self, view: PlayerView<'_>, board: &Board, la: &LegalActions, n: u32) -> u32 {
        match self {
            Builtin::Random(p) => p.choose(view, board, la, n),
            Builtin::Weighted(p) => p.choose(view, board, la, n),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuiltinKind {
    Random,
    Weighted,
}

impl BuiltinKind {
    pub const ALL: [BuiltinKind; 2] = [BuiltinKind::Random, BuiltinKind::Weighted];

    pub fn parse(name: &str) -> Option<BuiltinKind> {
        BuiltinKind::ALL.into_iter().find(|k| k.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            BuiltinKind::Random => "random",
            BuiltinKind::Weighted => "weighted",
        }
    }

    pub fn build(self, seed: u64) -> Builtin {
        match self {
            BuiltinKind::Random => Builtin::Random(RandomPolicy::new(seed)),
            BuiltinKind::Weighted => Builtin::Weighted(WeightedRandom::new(seed)),
        }
    }
}

/// Who sits in a seat: `random`, `weighted`, or `osp:<command>`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AgentSpec {
    Builtin(BuiltinKind),
    Osp(String),
}

impl AgentSpec {
    pub fn parse(text: &str) -> Result<AgentSpec, String> {
        if let Some(command) = text.strip_prefix("osp:") {
            if command.trim().is_empty() {
                return Err("osp: needs a command".into());
            }
            return Ok(AgentSpec::Osp(command.to_string()));
        }
        BuiltinKind::parse(text)
            .map(AgentSpec::Builtin)
            .ok_or_else(|| format!("unknown agent {text:?}: use random, weighted or osp:<command>"))
    }
}

impl std::fmt::Display for AgentSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            AgentSpec::Builtin(kind) => f.write_str(kind.name()),
            AgentSpec::Osp(command) => write!(f, "osp:{command}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;
    use catan_core::{GameState, Phase, rules};
    use catan_obs::{BeliefTracker, ObserverView};

    /// The gate of issue #20 for the built-ins.
    #[test]
    fn built_ins_ignore_hidden_cards() {
        let (mut positions, mut changed, mut rng) = (0, 0, 7);
        for seed in 0..8 {
            let board = benchmark_board(seed);
            let mut s = GameState::new(seed, &board);
            let mut driver = RandomPolicy::new(seed);
            for ply in 0..600u32 {
                if s.phase == Phase::GameOver {
                    break;
                }
                let la = rules::generate(&s);
                let n = la.count();
                let seen = ObserverView::of(&s, s.current);
                if n > 1 && ply.is_multiple_of(13) {
                    let other =
                        BeliefTracker::from_view(&seen).determinize(&seen, &board, &mut rng);
                    positions += 1;
                    changed += u32::from(
                        other.players.map(|p| (p.hand, p.devs))
                            != s.players.map(|p| (p.hand, p.devs)),
                    );
                    for kind in BuiltinKind::ALL {
                        let choose = |state| {
                            let view = PlayerView::new(state, s.current);
                            kind.build(seed).choose(view, &board, &la, n)
                        };
                        assert_eq!(choose(&s), choose(&other), "{}", kind.name());
                    }
                }
                let k = driver.choose(PlayerView::to_act(&s), &board, &la, n);
                rules::apply(&mut s, &board, la.select(k));
            }
        }
        assert!(
            changed > positions / 3,
            "only {changed} of {positions} positions were actually reshuffled"
        );
    }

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
        let state = GameState::new(1, &board);
        let mut policy = WeightedRandom::new(7);
        let mut seen = [0u32; 4];
        let draws = 200_000;
        for _ in 0..draws {
            let view = PlayerView::new(&state, 0);
            seen[policy.choose(view, &board, &la, 4) as usize] += 1;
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
