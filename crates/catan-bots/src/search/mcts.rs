//! Single-observer information-set MCTS for four players.
//!
//! One tree, keyed by actions from the root seat's point of view. Every
//! iteration samples a fresh world at the root and walks the tree inside it, so
//! dice, draws and steals are sampled too (open loop) and a node's statistics
//! average over them. Selection is PUCT with availability counts in place of the
//! parent's visits, and it is `max^n`: whoever moves at a node maximises their
//! own component of the value vector.

use std::time::{Duration, Instant};

use catan_core::{Action, Board, GameState, LegalActions, N_PLAYERS, Phase, rules};
use catan_obs::ObserverView;

use super::{Determinizer, FromView, Search};
use crate::chance::{candidates, index_of, resolve_discards};
use crate::eval::Evaluator;

/// "No node" in the arena's links.
const NIL: u32 = u32::MAX;
/// Longest path walked before settling for the value head.
const MAX_PATH: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct MctsConfig {
    pub iterations: u32,
    /// Iterate until this much time has passed, ignoring `iterations`. The
    /// choice then depends on the machine's speed.
    pub time_budget: Option<Duration>,
    /// Exploration constant of PUCT.
    pub c_puct: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        MctsConfig {
            iterations: 600,
            time_budget: None,
            c_puct: 0.6,
        }
    }
}

/// A node is the action that led to it. Children form a linked list through
/// the arena, because which actions exist depends on the sampled world and new
/// ones turn up late.
#[derive(Clone, Copy)]
struct Node {
    action: Action,
    /// The seat that chose `action`.
    actor: u8,
    first_child: u32,
    next_sibling: u32,
    visits: u32,
    /// Iterations in which this action was legal when its parent chose.
    available: u32,
    prior: f32,
    total: [f32; N_PLAYERS],
}

impl Node {
    fn new(action: Action, actor: u8, prior: f32) -> Node {
        Node {
            action,
            actor,
            first_child: NIL,
            next_sibling: NIL,
            visits: 0,
            available: 0,
            prior,
            total: [0.0; N_PLAYERS],
        }
    }
}

#[derive(Clone)]
pub struct SoIsmctsBot<E, D = FromView> {
    pub config: MctsConfig,
    pub evaluator: E,
    pub determinizer: D,
    rng: u64,
    /// Kept between decisions only to reuse its allocation.
    arena: Vec<Node>,
}

impl<E: Evaluator> SoIsmctsBot<E> {
    pub fn new(seed: u64, evaluator: E) -> SoIsmctsBot<E> {
        SoIsmctsBot {
            config: MctsConfig::default(),
            evaluator,
            determinizer: FromView,
            rng: catan_core::rng::seed_state(seed),
            arena: Vec::new(),
        }
    }
}

impl<E: Evaluator, D: Determinizer> SoIsmctsBot<E, D> {
    /// The same bot, sampling its worlds with `determinizer`: a
    /// [`BeliefTracker`](catan_obs::BeliefTracker) fed the game's events, say.
    pub fn with_determinizer<T: Determinizer>(self, determinizer: T) -> SoIsmctsBot<E, T> {
        SoIsmctsBot {
            config: self.config,
            evaluator: self.evaluator,
            determinizer,
            rng: self.rng,
            arena: self.arena,
        }
    }

    /// The child of `parent` for each of `actions`, adding any that are missing
    /// with priors from the point of view of the seat to move.
    fn children(
        &mut self,
        parent: u32,
        s: &GameState,
        board: &Board,
        la: &LegalActions,
        actions: &[Action],
    ) -> Vec<u32> {
        let mut found = vec![NIL; actions.len()];
        let mut child = self.arena[parent as usize].first_child;
        while child != NIL {
            let node = &self.arena[child as usize];
            if let Some(i) = actions.iter().position(|&a| a == node.action) {
                found[i] = child;
            }
            child = node.next_sibling;
        }
        if found.contains(&NIL) {
            let priors = if actions.len() == 1 {
                None
            } else {
                let view = ObserverView::of(s, s.current);
                Some(self.evaluator.priors(&view, board, la))
            };
            for (slot, &a) in found.iter_mut().zip(actions) {
                if *slot != NIL {
                    continue;
                }
                let prior = priors.as_ref().map_or(1.0, |p| p[index_of(la, a) as usize]);
                let mut node = Node::new(a, s.current, prior);
                node.next_sibling = self.arena[parent as usize].first_child;
                *slot = u32::try_from(self.arena.len()).expect("arena index");
                self.arena.push(node);
                self.arena[parent as usize].first_child = *slot;
            }
        }
        found
    }

    /// The child PUCT picks. `fallback` stands in for unvisited children.
    fn select(&self, children: &[u32], fallback: [f32; N_PLAYERS]) -> u32 {
        let mut best = (f32::NEG_INFINITY, children[0]);
        for &c in children {
            let n = &self.arena[c as usize];
            let actor = n.actor as usize;
            let q = if n.visits == 0 {
                fallback[actor]
            } else {
                n.total[actor] / n.visits as f32
            };
            let explore =
                self.config.c_puct * n.prior * (n.available as f32).sqrt() / (1 + n.visits) as f32;
            if q + explore > best.0 {
                best = (q + explore, c);
            }
        }
        best.1
    }

    fn iterate(&mut self, mut s: GameState, board: &Board, observer: u8, path: &mut Vec<u32>) {
        path.clear();
        path.push(0);
        let mut at = 0u32;
        loop {
            if at != 0 {
                resolve_discards(&mut s, board);
            }
            if s.phase == Phase::GameOver || path.len() >= MAX_PATH {
                break;
            }
            let la = rules::generate(&s);
            let actions = candidates(&s, &la);
            // A forced position is stepped through, not stopped at.
            let forced = actions.len() == 1;
            if !forced && at != 0 && self.arena[at as usize].visits == 0 {
                break;
            }
            let children = self.children(at, &s, board, &la, &actions);
            for &c in &children {
                self.arena[c as usize].available += 1;
            }
            let parent = &self.arena[at as usize];
            let fallback = parent.total.map(|t| t / parent.visits.max(1) as f32);
            at = self.select(&children, fallback);
            path.push(at);
            // Chance is resolved by the world's own generator.
            rules::apply(&mut s, board, self.arena[at as usize].action);
        }
        let value = self.evaluator.value(&ObserverView::of(&s, observer), board);
        for &i in path.iter() {
            let node = &mut self.arena[i as usize];
            node.visits += 1;
            for (total, v) in node.total.iter_mut().zip(value) {
                *total += v;
            }
        }
    }
}

impl<E: Evaluator, D: Determinizer> Search for SoIsmctsBot<E, D> {
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        let observer = view.seat;
        self.arena.clear();
        self.arena.push(Node::new(Action::new(0, 0), observer, 1.0));
        let mut path = Vec::new();
        let start = Instant::now();
        let mut done = 0u32;
        loop {
            let s = self.determinizer.sample(view, board, &mut self.rng);
            self.iterate(s, board, observer, &mut path);
            done += 1;
            let spent = match self.config.time_budget {
                Some(budget) => start.elapsed() >= budget,
                None => done >= self.config.iterations,
            };
            if spent {
                break;
            }
        }

        // Most visited; then better valued; then first in canonical order.
        let mut best: Option<(u32, f32, u32)> = None;
        let mut child = self.arena[0].first_child;
        while child != NIL {
            let n = &self.arena[child as usize];
            let q = n.total[observer as usize] / n.visits.max(1) as f32;
            let k = index_of(la, n.action);
            if best.is_none_or(|(v, bq, bk)| (n.visits, q, bk) > (v, bq, k)) {
                best = Some((n.visits, q, k));
            }
            child = n.next_sibling;
        }
        best.expect("the root has a child after one iteration").2
    }
}
