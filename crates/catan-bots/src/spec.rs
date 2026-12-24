//! A bot by name and parameters: what every table seats bots from.
//!
//! The text is a [`Kind`]'s name, optionally followed by `:` and
//! `key=value` pairs separated by commas:
//!
//! | name | keys |
//! |---|---|
//! | `first`, `random`, `weighted`, `value` | none |
//! | `alphabeta` | `depth` or `time_ms` |
//! | `turn` | `top_k`, `max_depth`, `node_budget`, `worlds` |
//! | `mcts` | `iterations` or `time_ms`, `c_puct` |
//!
//! `time_ms` is wall-clock per decision, so what the bot plays then depends on
//! the machine; see [`BotSpec::wall_clock`].

use std::str::FromStr;
use std::time::Duration;

use crate::bot::{AnyBot, FirstBot, Kind, RandomBot, WeightedRandomBot};
use crate::eval::{HeuristicEvaluator, ValueWeights};
use crate::search::{
    ExpectiAlphaBetaBot, MctsConfig, SoIsmctsBot, TurnConfig, TurnSearchBot, ValueFunctionBot,
};

/// Which bot, and how much it may search.
#[derive(Clone, Copy, Debug)]
pub enum BotSpec {
    First,
    Random,
    Weighted,
    Value,
    AlphaBeta {
        depth: u32,
        time_budget: Option<Duration>,
    },
    Turn(TurnConfig),
    Mcts(MctsConfig),
}

impl From<Kind> for BotSpec {
    /// The bot with its default settings.
    fn from(kind: Kind) -> BotSpec {
        match kind {
            Kind::First => BotSpec::First,
            Kind::Random => BotSpec::Random,
            Kind::Weighted => BotSpec::Weighted,
            Kind::Value => BotSpec::Value,
            Kind::AlphaBeta => {
                let default = ExpectiAlphaBetaBot::new(0);
                BotSpec::AlphaBeta {
                    depth: default.depth,
                    time_budget: default.time_budget,
                }
            }
            Kind::Turn => BotSpec::Turn(TurnConfig::default()),
            Kind::Mcts => BotSpec::Mcts(MctsConfig::default()),
        }
    }
}

impl FromStr for BotSpec {
    type Err = String;

    fn from_str(text: &str) -> Result<BotSpec, String> {
        BotSpec::parse(text, MctsConfig::default())
    }
}

/// A whole number of at least one.
fn count<T: FromStr + PartialOrd + From<u8>>(key: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .ok()
        .filter(|n| *n >= T::from(1))
        .ok_or_else(|| format!("{key} must be a whole number of at least 1, not {value:?}"))
}

impl BotSpec {
    /// [`from_str`](BotSpec::from_str), with `mcts` as the settings `mcts`
    /// starts from: an evaluator other than the heuristic wants its own
    /// `c_puct` unless the text says otherwise.
    pub fn parse(text: &str, mcts: MctsConfig) -> Result<BotSpec, String> {
        let (name, params) = match text.split_once(':') {
            Some((name, params)) => (name, Some(params)),
            None => (text, None),
        };
        let kind = Kind::parse(name).ok_or_else(|| {
            let names = Kind::ALL.map(Kind::name).join(", ");
            format!("unknown bot {name:?}: one of {names}")
        })?;
        let mut spec = match kind {
            Kind::Mcts => BotSpec::Mcts(mcts),
            _ => BotSpec::from(kind),
        };
        let mut seen: Vec<&str> = Vec::new();
        for pair in params.into_iter().flat_map(|p| p.split(',')) {
            let (key, value) = pair
                .split_once('=')
                .ok_or_else(|| format!("{name}: expected key=value, not {pair:?}"))?;
            if seen.contains(&key) {
                return Err(format!("{name}: {key} is given twice"));
            }
            seen.push(key);
            spec.set(key, value).map_err(|e| format!("{name}: {e}"))?;
        }
        // A time budget replaces the other limit, which would then be ignored.
        for limit in ["depth", "iterations"] {
            if seen.contains(&limit) && seen.contains(&"time_ms") {
                return Err(format!("{name}: give {limit} or time_ms, not both"));
            }
        }
        Ok(spec)
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let millis = || count(key, value).map(|ms: u64| Some(Duration::from_millis(ms)));
        match (self, key) {
            (BotSpec::AlphaBeta { depth, .. }, "depth") => *depth = count(key, value)?,
            (BotSpec::AlphaBeta { time_budget, .. }, "time_ms") => *time_budget = millis()?,
            (BotSpec::Turn(c), "top_k") => c.top_k = count(key, value)?,
            (BotSpec::Turn(c), "max_depth") => c.max_depth = count(key, value)?,
            (BotSpec::Turn(c), "node_budget") => c.node_budget = count(key, value)?,
            (BotSpec::Turn(c), "worlds") => c.worlds = count(key, value)?,
            (BotSpec::Mcts(c), "iterations") => c.iterations = count(key, value)?,
            (BotSpec::Mcts(c), "time_ms") => c.time_budget = millis()?,
            (BotSpec::Mcts(c), "c_puct") => {
                c.c_puct = value
                    .parse()
                    .ok()
                    .filter(|c: &f32| c.is_finite() && *c >= 0.0)
                    .ok_or_else(|| format!("c_puct must be finite and >= 0, not {value:?}"))?;
            }
            _ => return Err(format!("no parameter {key:?}")),
        }
        Ok(())
    }

    pub fn kind(&self) -> Kind {
        match self {
            BotSpec::First => Kind::First,
            BotSpec::Random => Kind::Random,
            BotSpec::Weighted => Kind::Weighted,
            BotSpec::Value => Kind::Value,
            BotSpec::AlphaBeta { .. } => Kind::AlphaBeta,
            BotSpec::Turn(_) => Kind::Turn,
            BotSpec::Mcts(_) => Kind::Mcts,
        }
    }

    /// Whether the bot searches against a clock, so that the same seed need
    /// not give the same game.
    pub fn wall_clock(&self) -> bool {
        match self {
            BotSpec::AlphaBeta { time_budget, .. } => time_budget.is_some(),
            BotSpec::Mcts(c) => c.time_budget.is_some(),
            _ => false,
        }
    }

    /// The bot, drawing on its own generator seeded with `seed`.
    pub fn build(&self, seed: u64) -> AnyBot {
        let heuristic = HeuristicEvaluator::default;
        match *self {
            BotSpec::First => AnyBot::First(FirstBot),
            BotSpec::Random => AnyBot::Random(RandomBot::new(seed)),
            BotSpec::Weighted => AnyBot::Weighted(WeightedRandomBot::new(seed)),
            BotSpec::Value => AnyBot::Value(ValueFunctionBot::new(seed, ValueWeights::CATANATRON)),
            BotSpec::AlphaBeta { depth, time_budget } => {
                let mut bot = ExpectiAlphaBetaBot::new(seed);
                bot.depth = depth;
                bot.time_budget = time_budget;
                AnyBot::AlphaBeta(bot)
            }
            BotSpec::Turn(config) => {
                let mut bot = TurnSearchBot::new(seed, heuristic());
                bot.config = config;
                AnyBot::Turn(bot)
            }
            BotSpec::Mcts(config) => {
                let mut bot = SoIsmctsBot::new(seed, heuristic());
                bot.config = config;
                AnyBot::Mcts(bot)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_parses_to_its_own_kind() {
        for kind in Kind::ALL {
            let spec: BotSpec = kind.name().parse().unwrap();
            assert_eq!(spec.kind(), kind);
            assert!(!spec.wall_clock());
        }
    }

    #[test]
    fn parameters_reach_the_bot() {
        let build = |text: &str| text.parse::<BotSpec>().unwrap().build(1);
        let AnyBot::AlphaBeta(b) = build("alphabeta:depth=3") else {
            panic!("alphabeta")
        };
        assert_eq!((b.depth, b.time_budget), (3, None));
        let AnyBot::Turn(b) = build("turn:top_k=4,max_depth=3,node_budget=50,worlds=2") else {
            panic!("turn")
        };
        let c = b.config;
        assert_eq!(
            (c.top_k, c.max_depth, c.node_budget, c.worlds),
            (4, 3, 50, 2)
        );
        let AnyBot::Mcts(b) = build("mcts:iterations=7,c_puct=1.25") else {
            panic!("mcts")
        };
        assert_eq!((b.config.iterations, b.config.c_puct), (7, 1.25));
        let timed: BotSpec = "mcts:time_ms=5".parse().unwrap();
        assert!(timed.wall_clock());
        assert!(
            "alphabeta:time_ms=5"
                .parse::<BotSpec>()
                .unwrap()
                .wall_clock()
        );
    }

    #[test]
    fn the_callers_mcts_settings_are_only_a_default() {
        let base = MctsConfig {
            c_puct: 1.5,
            ..MctsConfig::default()
        };
        let c_puct = |text| match BotSpec::parse(text, base).unwrap() {
            BotSpec::Mcts(c) => c.c_puct,
            other => panic!("{other:?}"),
        };
        assert_eq!(c_puct("mcts"), 1.5);
        assert_eq!(c_puct("mcts:c_puct=0.3"), 0.3);
    }

    #[test]
    fn what_does_not_parse_says_why() {
        for (text, why) in [
            ("minimax", "unknown bot"),
            ("value:depth=2", "no parameter"),
            ("mcts:", "expected key=value"),
            ("mcts:iterations", "expected key=value"),
            ("mcts:iterations=0", "at least 1"),
            ("mcts:iterations=-1", "at least 1"),
            ("mcts:c_puct=nan", "finite"),
            ("mcts:iterations=1,iterations=2", "twice"),
            ("mcts:iterations=1,time_ms=2", "not both"),
            ("alphabeta:depth=1,time_ms=2", "not both"),
        ] {
            let error = text.parse::<BotSpec>().unwrap_err();
            assert!(error.contains(why), "{text}: {error}");
        }
    }
}
