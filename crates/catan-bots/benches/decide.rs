//! Time per decision of each bot, on one mid-game position.

use catan_bots::Search;
use catan_bots::bot::Kind;
use catan_core::policy::RandomPolicy;
use catan_core::{Board, GameState, Phase, PlayerView, policy::Policy, rules};
use catan_obs::ObserverView;
use criterion::{Criterion, criterion_group, criterion_main};

/// The first `Main` position after turn 60 of a fixed random game with plenty
/// to choose from.
fn midgame(board: &Board) -> GameState {
    let mut s = GameState::new(5, board);
    let mut policy = RandomPolicy::new(5);
    loop {
        let la = rules::generate(&s);
        let n = la.count();
        assert!(s.phase != Phase::GameOver, "the game ended too early");
        if s.turn >= 60 && s.phase == Phase::Main && n >= 6 {
            return s;
        }
        let k = if n > 1 {
            policy.choose(PlayerView::new(&s, s.current), board, &la, n)
        } else {
            0
        };
        rules::apply(&mut s, board, la.select(k));
    }
}

fn decide(c: &mut Criterion) {
    let board = Board::standard();
    let s = midgame(&board);
    let la = rules::generate(&s);
    let view = ObserverView::of(&s, s.current);
    for kind in Kind::ALL {
        let bot = kind.build(1);
        c.bench_function(&format!("decide/{}", kind.name()), |b| {
            b.iter(|| bot.clone().decide(&view, &board, &la));
        });
    }
}

criterion_group!(benches, decide);
criterion_main!(benches);
