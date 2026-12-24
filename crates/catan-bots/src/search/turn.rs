//! Search over the rest of one's own turn (after CatanGRIP).
//!
//! The policy head prunes what to try and the value head ranks where the turn
//! can end. No rival move is modelled, so the depth goes into sequences such as
//! trade, road, settlement. Rolling the dice ends the lookahead: the roll is
//! averaged over and judged by the value head alone.

use std::collections::HashMap;

use catan_core::action::{K_END_TURN, K_ROLL};
use catan_core::{Action, Board, GameState, LegalActions, Phase, rules};
use catan_obs::ObserverView;

use super::{Determinizer, FromView, Search};
use crate::chance::{candidates, index_of, outcomes, resolve_discards};
use crate::eval::{Evaluator, Score};

#[derive(Clone, Copy, Debug)]
pub struct TurnConfig {
    /// Actions kept at each position, by prior. Ending the turn is always kept.
    pub top_k: usize,
    /// Actions looked ahead.
    pub max_depth: u32,
    /// Positions per root action and world, after which the rest are leaves.
    pub node_budget: u32,
    /// Worlds to average over.
    pub worlds: u32,
}

impl Default for TurnConfig {
    fn default() -> Self {
        TurnConfig {
            top_k: 6,
            max_depth: 6,
            node_budget: 600,
            worlds: 1,
        }
    }
}

#[derive(Clone)]
pub struct TurnSearchBot<E, D = FromView> {
    pub config: TurnConfig,
    pub evaluator: E,
    pub determinizer: D,
    rng: u64,
}

impl<E: Evaluator> TurnSearchBot<E> {
    pub fn new(seed: u64, evaluator: E) -> TurnSearchBot<E> {
        TurnSearchBot {
            config: TurnConfig::default(),
            evaluator,
            determinizer: FromView,
            rng: catan_core::rng::seed_state(seed),
        }
    }
}

impl<E: Evaluator, D: Determinizer> TurnSearchBot<E, D> {
    /// The same bot, sampling its worlds with `determinizer`: a
    /// [`BeliefTracker`](catan_obs::BeliefTracker) fed the game's events, say.
    pub fn with_determinizer<T: Determinizer>(self, determinizer: T) -> TurnSearchBot<E, T> {
        TurnSearchBot {
            config: self.config,
            evaluator: self.evaluator,
            determinizer,
            rng: self.rng,
        }
    }
}

/// One decision in one world.
struct Lookahead<'a, E> {
    board: &'a Board,
    evaluator: &'a mut E,
    config: TurnConfig,
    me: u8,
    turn: u16,
    nodes: u32,
    /// Positions already valued, with the depth they were searched to. Turns
    /// are full of transpositions: the same builds in another order.
    seen: HashMap<(u64, [u8; 5]), (u32, f64)>,
}

impl<E: Evaluator> Lookahead<'_, E> {
    fn leaf(&mut self, s: &GameState) -> f64 {
        self.evaluator
            .score(&ObserverView::of(s, self.me), self.board)
    }

    /// The candidates worth trying, best prior first.
    fn shortlist(&mut self, s: &GameState, la: &LegalActions) -> Vec<Action> {
        let view = ObserverView::of(s, self.me);
        let priors = self.evaluator.priors(&view, self.board, la);
        let mut ranked: Vec<(f32, Action)> = candidates(s, la)
            .into_iter()
            .map(|a| (priors[index_of(la, a) as usize], a))
            .collect();
        // Stable, so equal priors keep canonical order.
        ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
        ranked
            .into_iter()
            .enumerate()
            .filter(|(i, (_, a))| *i < self.config.top_k || a.kind() == K_END_TURN)
            .map(|(_, (_, a))| a)
            .collect()
    }

    /// The best this turn can still reach from `s`.
    fn position(&mut self, s: &GameState, depth: u32) -> f64 {
        // A discard can be decided on a rival's turn; what that rival then
        // does is not this seat's to choose.
        if s.phase == Phase::GameOver
            || s.turn != self.turn
            || s.current != self.me
            || depth == 0
            || self.nodes >= self.config.node_budget
        {
            return self.leaf(s);
        }
        let key = (s.fingerprint(), s.bought_this_turn);
        if let Some(&(searched, v)) = self.seen.get(&key)
            && searched >= depth
        {
            return v;
        }
        self.nodes += 1;
        let la = rules::generate(s);
        let v = self
            .shortlist(s, &la)
            .into_iter()
            .map(|a| self.action(s, a, depth))
            .fold(f64::NEG_INFINITY, f64::max);
        // With the budget spent, part of the subtree may have been judged as
        // leaves, and the next root action has a budget of its own.
        if self.nodes < self.config.node_budget {
            self.seen.insert(key, (depth, v));
        }
        v
    }

    fn action(&mut self, s: &GameState, a: Action, depth: u32) -> f64 {
        outcomes(s, self.board, a, self.me)
            .into_iter()
            .map(|(p, mut next)| {
                resolve_discards(&mut next, self.board);
                let v = if a.kind() == K_ROLL {
                    self.leaf(&next)
                } else {
                    self.position(&next, depth - 1)
                };
                p * v
            })
            .sum()
    }
}

impl<E: Evaluator, D: Determinizer> Search for TurnSearchBot<E, D> {
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        let mut totals: Vec<(Action, f64)> = Vec::new();
        for _ in 0..self.config.worlds.max(1) {
            let s = self.determinizer.sample(view, board, &mut self.rng);
            let mut search = Lookahead {
                board,
                evaluator: &mut self.evaluator,
                config: self.config,
                me: view.seat,
                turn: s.turn,
                nodes: 0,
                seen: HashMap::new(),
            };
            let depth = self.config.max_depth.max(1);
            // The viewer's own actions are the same in every world, and so is
            // their order.
            if totals.is_empty() {
                totals = search
                    .shortlist(&s, la)
                    .into_iter()
                    .map(|a| (a, 0.0))
                    .collect();
            }
            for (a, total) in &mut totals {
                // A fresh budget per root action, so that the last one tried
                // is searched as deeply as the first.
                search.nodes = 0;
                *total += search.action(&s, *a, depth);
            }
        }
        let mut best = totals[0];
        for &(a, v) in &totals[1..] {
            if v > best.1 {
                best = (a, v);
            }
        }
        index_of(la, best.0)
    }
}
