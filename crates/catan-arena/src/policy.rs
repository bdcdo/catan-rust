//! How a seat is named on the command line, and the bots that sit in one.

use catan_bots::{AnyBot, BotSpec, Seated};

/// A `catan-bots` bot in a seat. It is handed the seat's `PlayerView` and no
/// event log, so it does not count cards.
pub type SeatedBot = Seated<AnyBot>;

/// Who sits in a seat: a `catan-bots` bot, as [`BotSpec`] reads it, or
/// `osp:<command>`.
#[derive(Clone, Debug)]
pub enum AgentSpec {
    /// `text` is what named the bot, parameters and all.
    Bot {
        text: String,
        spec: BotSpec,
    },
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
        let spec = text
            .parse()
            .map_err(|e| format!("{e} (a seat is a bot or osp:<command>)"))?;
        Ok(AgentSpec::Bot {
            text: text.to_string(),
            spec,
        })
    }

    /// Whether the seat decides against a clock, so that the same seed need not
    /// give the same game.
    pub fn wall_clock(&self) -> bool {
        matches!(self, AgentSpec::Bot { spec, .. } if spec.wall_clock())
    }
}

impl std::fmt::Display for AgentSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            AgentSpec::Bot { text, .. } => f.write_str(text),
            AgentSpec::Osp(command) => write!(f, "osp:{command}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;
    use crate::game::legal;
    use catan_bots::bot::Kind;
    use catan_bots::{Determinizer, FromView};
    use catan_core::policy::{Policy, RandomPolicy};
    use catan_core::{GameState, Phase, PlayerView, rules};
    use catan_obs::ObserverView;

    /// The gate of issue #20 for every bot the arena can seat, with the searches
    /// cut down to run in a test.
    #[test]
    fn seated_bots_ignore_hidden_cards() {
        let bots = Kind::ALL.map(|kind| {
            let budget = match kind {
                Kind::AlphaBeta => ":depth=1",
                Kind::Turn => ":node_budget=20,worlds=1",
                Kind::Mcts => ":iterations=32",
                _ => "",
            };
            let text = format!("{}{budget}", kind.name());
            let spec: BotSpec = text.parse().unwrap();
            (text, spec)
        });
        let (mut positions, mut changed, mut rng) = (0, 0, 7);
        for seed in 0..8 {
            let board = benchmark_board(seed);
            let mut s = GameState::new(seed, &board);
            let mut driver = RandomPolicy::new(seed);
            for ply in 0..600u32 {
                if s.phase == Phase::GameOver {
                    break;
                }
                let la = legal(&s);
                let n = la.count();
                let seen = ObserverView::of(&s, s.current);
                if n > 1 && ply.is_multiple_of(13) {
                    let other = FromView.sample(&seen, &board, &mut rng);
                    positions += 1;
                    changed += u32::from(
                        other.players.map(|p| (p.hand, p.devs))
                            != s.players.map(|p| (p.hand, p.devs)),
                    );
                    for (text, spec) in &bots {
                        let choose = |state| {
                            let view = PlayerView::new(state, s.current);
                            Seated(spec.build(seed)).choose(view, &board, &la, n)
                        };
                        assert_eq!(choose(&s), choose(&other), "{text}");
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

    #[test]
    fn a_seat_is_named_by_bot_or_command() {
        for text in ["value", "mcts:iterations=8,c_puct=0.5", "osp:cat"] {
            assert_eq!(AgentSpec::parse(text).unwrap().to_string(), text);
        }
        assert!(AgentSpec::parse("mcts:time_ms=1").unwrap().wall_clock());
        assert!(!AgentSpec::parse("mcts").unwrap().wall_clock());
        let unknown = AgentSpec::parse("nobody").unwrap_err();
        assert!(unknown.contains("osp:<command>"), "{unknown}");
    }
}
