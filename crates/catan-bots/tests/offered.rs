//! A bot chooses among the actions it is offered, which may be fewer than the
//! rules allow: the arena's referee rules some out.

mod common;

use catan_bots::BotSpec;
use catan_bots::bot::Kind;
use catan_bots::eval::HeuristicEvaluator;
use catan_bots::search::{Search, SoIsmctsBot};
use catan_core::legal::flag;
use catan_core::rules;
use catan_obs::ObserverView;

#[test]
fn every_bot_keeps_to_what_it_is_offered() {
    let end_turn = 1 << flag::END_TURN;
    let mut positions = common::positions(1, 1);
    positions.retain(|(_, s)| {
        let la = rules::generate(s);
        la.flags & end_turn != 0 && la.count() > 2
    });
    positions.truncate(20);
    assert_eq!(positions.len(), 20);
    for (seed, (board, s)) in (0..).zip(&positions) {
        let mut offered = rules::generate(s);
        offered.flags &= !end_turn;
        let view = ObserverView::of(s, s.current);
        for kind in Kind::ALL {
            let budget = match kind {
                Kind::AlphaBeta => ":depth=1",
                Kind::Turn => ":node_budget=20,worlds=1",
                Kind::Mcts => ":iterations=64",
                _ => "",
            };
            let text = format!("{}{budget}", kind.name());
            let mut bot = text.parse::<BotSpec>().unwrap().build(seed);
            let k = bot.decide(&view, board, &offered);
            assert!(k < offered.count(), "{text} chose {k}");
        }
        // The other way into MCTS, which Expert Iteration takes.
        let mut mcts = SoIsmctsBot::new(seed, HeuristicEvaluator::default());
        mcts.config.iterations = 64;
        let visits = mcts.visits(&view, board, &offered);
        assert_eq!(visits.len(), offered.count() as usize);
    }
}
