//! Single-observer information-set MCTS for four players.
//!
//! One tree, keyed by actions from the root seat's point of view. Every
//! iteration samples a fresh world at the root and walks the tree inside it, so
//! dice, draws and steals are sampled too (open loop) and a node's statistics
//! average over them. Selection is PUCT with availability counts in place of the
//! parent's visits, and it is `max^n`: whoever moves at a node maximises their
//! own component of the value vector.
//!
//! An evaluator that [counts cards](Evaluator::counts_cards) gets a counter per
//! seat: the observer's is the determinizer's, and the rivals' start from the
//! sampled world, never from their real ones, which hold their real cards.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use catan_core::event::apply_observed;
use catan_core::{Action, Board, GameState, LegalActions, N_PLAYERS, Phase, rules};
use catan_obs::{BeliefTracker, ObserverView};

use super::{Determinizer, FromView, Search};
use crate::chance::{candidates, index_of, resolve_discards_with};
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

/// The card counters of one simulated line, one per seat.
type Counts = [BeliefTracker; N_PLAYERS];

/// Apply a simulated action, showing it to the counters if the line has them.
fn play(s: &mut GameState, board: &Board, a: Action, counts: &mut Option<Counts>) {
    match counts {
        None => rules::apply(s, board, a),
        Some(counts) => apply_observed(s, board, a, &mut |event| {
            for tracker in counts.iter_mut() {
                tracker.observe(&event);
            }
        }),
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
    /// The priors each node's evaluations have given, for an evaluator that
    /// answers both heads at once.
    judged: HashMap<u32, Vec<(Action, f32)>>,
}

impl<E: Evaluator> SoIsmctsBot<E> {
    pub fn new(seed: u64, evaluator: E) -> SoIsmctsBot<E> {
        SoIsmctsBot {
            config: MctsConfig::default(),
            evaluator,
            determinizer: FromView,
            rng: catan_core::rng::seed_state(seed),
            arena: Vec::new(),
            judged: HashMap::new(),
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
            judged: self.judged,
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
        counts: Option<&Counts>,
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
            } else if let Some(counts) = counts {
                let missing: Vec<Action> = actions
                    .iter()
                    .zip(&found)
                    .filter(|&(_, &node)| node == NIL)
                    .map(|(&a, _)| a)
                    .collect();
                Some(self.judged_priors(parent, s, board, la, &missing, counts))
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

    /// Evaluate `s` for the seat to move and remember the priors under `node`.
    fn judge(
        &mut self,
        node: u32,
        s: &GameState,
        board: &Board,
        la: &LegalActions,
        counts: &Counts,
    ) -> [f32; N_PLAYERS] {
        let view = ObserverView::of(s, s.current);
        let counts = &counts[s.current as usize];
        let e = self.evaluator.evaluate_counted(&view, counts, board, la);
        let known = self.judged.entry(node).or_default();
        for (k, p) in e.priors.into_iter().enumerate() {
            let a = la.select(k as u32);
            if !known.iter().any(|&(b, _)| b == a) {
                known.push((a, p));
            }
        }
        e.value
    }

    /// Priors in `la` order for the `missing` actions, which lack a node,
    /// evaluating again only if this world offers one no earlier evaluation of
    /// `parent` saw.
    fn judged_priors(
        &mut self,
        parent: u32,
        s: &GameState,
        board: &Board,
        la: &LegalActions,
        missing: &[Action],
        counts: &Counts,
    ) -> Vec<f32> {
        let covered = self
            .judged
            .get(&parent)
            .is_some_and(|known| missing.iter().all(|&a| known.iter().any(|&(b, _)| b == a)));
        if !covered {
            self.judge(parent, s, board, la, counts);
        }
        let mut priors = vec![0.0; la.count() as usize];
        for &a in missing {
            let known = &self.judged[&parent];
            let (_, p) = known.iter().find(|&&(b, _)| b == a).expect("just judged");
            priors[index_of(la, a) as usize] = *p;
        }
        priors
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

    fn iterate(
        &mut self,
        mut s: GameState,
        mut counts: Option<Counts>,
        board: &Board,
        observer: u8,
        path: &mut Vec<u32>,
        offered: &LegalActions,
    ) {
        path.clear();
        path.push(0);
        let mut at = 0u32;
        loop {
            if at != 0 {
                resolve_discards_with(&mut s, |s, a| play(s, board, a, &mut counts));
            }
            if s.phase == Phase::GameOver || path.len() >= MAX_PATH {
                break;
            }
            // At the root the choice is among what the caller offers, which may
            // be less than the rules allow: a referee can rule an action out.
            let la = if at == 0 {
                *offered
            } else {
                rules::generate(&s)
            };
            let actions = candidates(&s, &la);
            // A forced position is stepped through, not stopped at.
            let forced = actions.len() == 1;
            if !forced && at != 0 && self.arena[at as usize].visits == 0 {
                break;
            }
            let children = self.children(at, &s, board, &la, &actions, counts.as_ref());
            for &c in &children {
                self.arena[c as usize].available += 1;
            }
            let parent = &self.arena[at as usize];
            let fallback = parent.total.map(|t| t / parent.visits.max(1) as f32);
            at = self.select(&children, fallback);
            path.push(at);
            // Chance is resolved by the world's own generator.
            play(&mut s, board, self.arena[at as usize].action, &mut counts);
        }
        let value = match &counts {
            Some(counts) => {
                let la = rules::generate(&s);
                self.judge(at, &s, board, &la, counts)
            }
            None => self.evaluator.value(&ObserverView::of(&s, observer), board),
        };
        for &i in path.iter() {
            let node = &mut self.arena[i as usize];
            node.visits += 1;
            for (total, v) in node.total.iter_mut().zip(value) {
                *total += v;
            }
        }
    }

    /// Build the tree for `view`'s decision among the actions of `la`.
    fn grow(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) {
        let observer = view.seat;
        self.arena.clear();
        self.judged.clear();
        self.arena.push(Node::new(Action::new(0, 0), observer, 1.0));
        let counted = self
            .evaluator
            .counts_cards()
            .then(|| self.determinizer.counts(view));
        let mut path = Vec::new();
        let start = Instant::now();
        let mut done = 0u32;
        loop {
            let s = self.determinizer.sample(view, board, &mut self.rng);
            let counts = counted.map(|own| {
                std::array::from_fn(|seat| {
                    if seat == observer as usize {
                        own
                    } else {
                        BeliefTracker::from_view(&ObserverView::of(&s, seat as u8))
                    }
                })
            });
            self.iterate(s, counts, board, observer, &mut path, la);
            done += 1;
            let spent = match self.config.time_budget {
                Some(budget) => start.elapsed() >= budget,
                None => done >= self.config.iterations,
            };
            if spent {
                break;
            }
        }
    }

    /// The nodes under the root: one per action of the decision that was tried.
    fn root_children(&self) -> impl Iterator<Item = &Node> {
        let mut next = self.arena[0].first_child;
        std::iter::from_fn(move || {
            let node = (next != NIL).then(|| &self.arena[next as usize])?;
            next = node.next_sibling;
            Some(node)
        })
    }

    /// How often the search tried each action of `la`, in `la`'s order: the
    /// target Expert Iteration trains a policy on. The counts add up to the
    /// iterations run; a forced decision is not searched and gets all of
    /// `config.iterations`.
    pub fn visits(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Vec<u32> {
        if la.count() == 1 {
            return vec![self.config.iterations.max(1)];
        }
        self.grow(view, board, la);
        let mut visits = vec![0; la.count() as usize];
        for n in self.root_children() {
            visits[index_of(la, n.action) as usize] = n.visits;
        }
        visits
    }
}

impl<E: Evaluator, D: Determinizer> Search for SoIsmctsBot<E, D> {
    fn decide(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> u32 {
        if la.count() == 1 {
            return 0;
        }
        self.grow(view, board, la);
        let observer = view.seat;

        // Most visited; then better valued; then first in canonical order.
        let mut best: Option<(u32, f32, u32)> = None;
        for n in self.root_children() {
            let q = n.total[observer as usize] / n.visits.max(1) as f32;
            let k = index_of(la, n.action);
            if best.is_none_or(|(v, bq, bk)| (n.visits, q, bk) > (v, bq, k)) {
                best = Some((n.visits, q, k));
            }
        }
        best.expect("the root has a child after one iteration").2
    }
}
