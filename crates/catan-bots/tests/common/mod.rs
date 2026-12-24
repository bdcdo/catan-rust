//! Positions drawn from real games.

use catan_core::policy::{Policy, RandomPolicy};
use catan_core::{Board, GameState, Phase, PlayerView, rules};

/// Decision positions from random games on shuffled boards: every `stride`-th
/// one, from `games` games.
pub fn positions(games: u64, stride: usize) -> Vec<(Board, GameState)> {
    let mut out = Vec::new();
    for seed in 0..games {
        let board = Board::shuffled(seed);
        let mut s = GameState::new(seed, &board);
        let mut policy = RandomPolicy::new(seed);
        let mut decisions = 0usize;
        while s.phase != Phase::GameOver {
            let la = rules::generate(&s);
            let n = la.count();
            let mut k = 0;
            if n > 1 {
                if decisions.is_multiple_of(stride) {
                    out.push((board.clone(), s));
                }
                decisions += 1;
                k = policy.choose(PlayerView::new(&s, s.current), &board, &la, n);
            }
            rules::apply(&mut s, &board, la.select(k));
        }
    }
    out
}
