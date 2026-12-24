//! A bot chooses among the actions it is offered, which may be fewer than the
//! rules allow: the arena's referee rules some out.

use catan_bots::BotSpec;
use catan_bots::search::Search;
use catan_core::legal::flag;
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::{Board, GameState, Phase, PlayerView, rules};
use catan_obs::ObserverView;

#[test]
fn every_bot_keeps_to_what_it_is_offered() {
    let bots = [
        "first",
        "random",
        "weighted",
        "value",
        "alphabeta:depth=1",
        "turn:node_budget=20,worlds=1",
        "mcts:iterations=64",
    ];
    let board = Board::standard();
    let mut s = GameState::new(3, &board);
    let mut driver = RandomPolicy::new(3);
    let mut positions = 0;
    while s.phase != Phase::GameOver && positions < 20 {
        let la = rules::generate(&s);
        let end_turn = 1 << flag::END_TURN;
        if la.flags & end_turn != 0 && la.count() > 2 {
            positions += 1;
            let mut offered = la;
            offered.flags &= !end_turn;
            let view = ObserverView::of(&s, s.current);
            for text in bots {
                let mut bot = text.parse::<BotSpec>().unwrap().build(positions);
                let k = bot.decide(&view, &board, &offered);
                assert!(k < offered.count(), "{text} chose {k}");
            }
        }
        let k = driver.choose(PlayerView::to_act(&s), &board, &la, la.count());
        rules::apply(&mut s, &board, la.select(k));
    }
    assert_eq!(positions, 20);
}
