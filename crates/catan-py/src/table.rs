//! One game with four heterogeneous seats, advanced until somebody outside Rust
//! has to decide.

use std::cell::RefCell;
use std::sync::Arc;

use catan_bots::search::{MctsConfig, SoIsmctsBot};
use catan_bots::{AnyBot, BotSpec, Evaluator, Search};
use catan_core::action::{ACTION_SPACE, Action};
use catan_core::event::apply_observed;
use catan_core::policy::{Policy, RandomPolicy};
use catan_core::sim::{MAX_ACTIONS, Stats};
use catan_core::topology::{N_EDGES, N_HEXES, N_INTERSECTIONS};
use catan_core::{Board, GameState, LegalActions, N_PLAYERS, Phase, PlayerView, rng, rules};
use catan_nn::{Arch, Header, Network, Observation, Output, Scratch};
use catan_obs::{
    BeliefTracker, EncodeOptions, F_E, F_G, F_H, F_V, GraphObsMut, OBS_SCHEMA, ObserverView,
    action_from_index, action_index, encode,
};

use crate::search::{Local, NetEvaluator};

pub const HEX_LEN: usize = N_HEXES * F_H;
pub const VERTEX_LEN: usize = N_INTERSECTIONS * F_V;
pub const EDGE_LEN: usize = N_EDGES * F_E;
/// Width of one flat observation: hex, vertex, edge, global, in that order.
pub const FLAT_DIM: usize = HEX_LEN + VERTEX_LEN + EDGE_LEN + F_G;

/// Fewest actions a game may be capped at: every seat has had a decision by
/// then, so a capped game still reaches any agent.
pub const MIN_MAX_ACTIONS: u32 = 16;

/// Who sits somewhere.
#[derive(Clone)]
pub enum Seat {
    /// Decided outside Rust.
    Agent,
    /// Uniform over the legal actions.
    Random,
    /// One of `catan-bots`' bots. It samples what it cannot see from its view
    /// alone, without card counting, as it does at any other table. A
    /// [`wall-clock`](BotSpec::wall_clock) budget would make the games depend
    /// on the machine.
    Bot(BotSpec),
    /// A `.ctnn` checkpoint. `temperature == 0` plays the argmax; above it, a
    /// sample from the softmax of the masked logits at that temperature.
    Net { net: Arc<Network>, temperature: f32 },
    /// IS-MCTS judged by a checkpoint, counting cards as the checkpoint's
    /// observations do. It plays the most visited action.
    NetSearch {
        net: Arc<Network>,
        config: MctsConfig,
    },
}

/// The four players of a lineup, in the order they were configured. Which
/// absolute seat each one takes is decided per game.
pub type Lineup = [Seat; N_PLAYERS];

/// The header of a checkpoint for the encoder this build has.
pub fn encoder_header(arch: Arch, width: u32, layers: u32, aux_dim: u32) -> Header {
    Header {
        arch,
        obs_schema: OBS_SCHEMA,
        f_hex: F_H as u32,
        f_vertex: F_V as u32,
        f_edge: F_E as u32,
        f_global: F_G as u32,
        width,
        layers,
        aux_dim,
    }
}

/// Whether `net` was trained on the encoder this build has.
pub fn check_network(net: &Network) -> Result<(), String> {
    let h = net.header();
    let ours = encoder_header(h.arch, h.width, h.layers, h.aux_dim);
    let dims = |h: &Header| (h.obs_schema, h.f_hex, h.f_vertex, h.f_edge, h.f_global);
    let (got, want) = (dims(h), dims(&ours));
    if got != want {
        return Err(format!(
            "checkpoint expects (obs_schema, f_hex, f_vertex, f_edge, f_global) = {got:?}, \
             this build encodes {want:?}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardMode {
    /// A different board every game, [`Board::shuffled`]: resources and ports
    /// permuted, number tokens in their printed order.
    Shuffled,
    /// [`Board::random_spiral`]: the spiral's corner and direction vary too.
    RandomSpiral,
    /// [`Board::random_tokens`]: the number tokens are shuffled as well.
    RandomTokens,
    /// [`Board::standard`], for comparisons with the engine's own playouts.
    Standard,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub board: BoardMode,
    /// Mask maritime trades that a better rate for the same cards makes
    /// wasteful. They stay legal if submitted.
    pub best_rate_only: bool,
    pub max_actions: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            board: BoardMode::Shuffled,
            best_rate_only: false,
            max_actions: MAX_ACTIONS,
        }
    }
}

/// SplitMix64 over the combination, for independent streams from one seed.
pub(crate) fn mix(a: u64, b: u64) -> u64 {
    rng::seed_state(a.wrapping_add(b.wrapping_mul(0xd1b5_4a32_d192_ed03)))
}

pub struct Table {
    pub board: Board,
    pub state: GameState,
    /// The legal set of the pending agent decision.
    pub legal: LegalActions,
    pub actions: u32,
    /// Index into the lineup, by absolute seat.
    pub players: [u8; N_PLAYERS],
    seats: [Seat; N_PLAYERS],
    /// Card counting, only for the seats that look at an observation.
    trackers: [Option<BeliefTracker>; N_PLAYERS],
    chairs: [Chair; N_PLAYERS],
    rng: u64,
}

/// What a seat played inside Rust keeps from one decision to the next.
#[derive(Clone)]
struct Chair {
    random: RandomPolicy,
    /// For [`Seat::Bot`].
    bot: Option<Box<AnyBot>>,
}

struct NetScratch {
    obs: Vec<f32>,
    mask: [f32; ACTION_SPACE],
    scratch: Scratch,
    out: Output,
}

thread_local! {
    static NET: RefCell<NetScratch> = RefCell::new(NetScratch {
        obs: vec![0.0; FLAT_DIM],
        mask: [0.0; ACTION_SPACE],
        scratch: Scratch::default(),
        out: Output::default(),
    });
}

/// Encode one seat's view into one flat observation and its mask.
pub(crate) fn encode_view(
    view: &ObserverView,
    board: &Board,
    tracker: &BeliefTracker,
    best_rate_only: bool,
    obs: &mut [f32],
    mask: &mut [f32; ACTION_SPACE],
) {
    let (hex, rest) = obs.split_at_mut(HEX_LEN);
    let (vertex, rest) = rest.split_at_mut(VERTEX_LEN);
    let (edge, global) = rest.split_at_mut(EDGE_LEN);
    encode(
        view,
        board,
        tracker,
        EncodeOptions { best_rate_only },
        GraphObsMut {
            hex,
            vertex,
            edge,
            global,
            action_mask: mask,
        },
    );
}

fn unit(state: &mut u64) -> f32 {
    (rng::next_u32(state) >> 8) as f32 / (1u32 << 24) as f32
}

/// An index of `logits` among those with `mask > 0`.
fn pick(logits: &[f32], mask: &[f32], temperature: f32, state: &mut u64) -> usize {
    let legal = || (0..logits.len()).filter(|&i| mask[i] > 0.0);
    let best = legal()
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .expect("a decision has a legal action");
    if temperature <= 0.0 {
        return best;
    }
    // Relative to the largest logit, so the exponentials cannot overflow.
    let weight = |i: usize| ((logits[i] - logits[best]) / temperature).exp();
    let total: f32 = legal().map(weight).sum();
    let mut left = unit(state) * total;
    for i in legal() {
        left -= weight(i);
        if left < 0.0 {
            return i;
        }
    }
    best
}

impl Table {
    /// `players[s]` is the lineup index sitting at absolute seat `s`.
    pub fn new(seed: u64, lineup: &Lineup, players: [u8; N_PLAYERS], settings: &Settings) -> Table {
        // Not `seed` itself: the dice stream starts there.
        let board_seed = mix(seed, 1);
        let board = match settings.board {
            BoardMode::Shuffled => Board::shuffled(board_seed),
            BoardMode::RandomSpiral => Board::random_spiral(board_seed),
            BoardMode::RandomTokens => Board::random_tokens(board_seed),
            BoardMode::Standard => Board::standard(),
        };
        let state = GameState::new(seed, &board);
        let seats: [Seat; N_PLAYERS] = std::array::from_fn(|s| lineup[players[s] as usize].clone());
        let trackers = std::array::from_fn(|s| {
            matches!(
                seats[s],
                Seat::Agent | Seat::Net { .. } | Seat::NetSearch { .. }
            )
            .then(|| BeliefTracker::new(s as u8))
        });
        let mut random = RandomPolicy::seats(seed).into_iter();
        let chairs = std::array::from_fn(|s| Chair {
            random: random.next().expect("one per seat"),
            bot: match seats[s] {
                Seat::Bot(spec) => Some(Box::new(spec.build(mix(mix(seed, 4), s as u64)))),
                _ => None,
            },
        });
        Table {
            board,
            state,
            legal: LegalActions::EMPTY,
            actions: 0,
            players,
            seats,
            trackers,
            chairs,
            rng: rng::seed_state(mix(seed, 2)),
        }
    }

    /// Apply a legal action and let every card counter see it.
    pub fn apply(&mut self, a: Action) {
        if self.trackers.iter().all(Option::is_none) {
            rules::apply(&mut self.state, &self.board, a);
        } else {
            let trackers = &mut self.trackers;
            apply_observed(&mut self.state, &self.board, a, &mut |event| {
                for t in trackers.iter_mut().flatten() {
                    t.observe(&event);
                }
            });
        }
        self.actions += 1;
    }

    pub fn finished(&self, settings: &Settings) -> bool {
        self.state.phase == Phase::GameOver || self.actions >= settings.max_actions
    }

    /// Play forced moves and every non-agent seat. Returns `true` when an agent
    /// has a decision to make, `false` when the game is over.
    ///
    /// `stats` counts the actions applied here, the way `sim::play_game` does.
    pub fn advance(&mut self, settings: &Settings, mut stats: Option<&mut Stats>) -> bool {
        while !self.finished(settings) {
            let la = rules::generate(&self.state);
            let n = la.count();
            debug_assert!(n > 0, "no legal action in {:?}", self.state.phase);
            let seat = self.state.current as usize;
            if let Some(stats) = stats.as_deref_mut() {
                stats.record_action(self.state.phase, n);
            }
            let a = if n == 1 {
                la.select(0)
            } else if matches!(self.seats[seat], Seat::Agent) {
                self.legal = la;
                return true;
            } else {
                decide(
                    &self.seats[seat],
                    PlayerView::to_act(&self.state),
                    &self.board,
                    &la,
                    self.trackers[seat].as_ref(),
                    &mut self.chairs[seat],
                    &mut self.rng,
                )
            };
            self.apply(a);
        }
        false
    }

    /// Search the pending agent decision: how often each action index was
    /// tried. The search gets the seat's view and card counting, never the
    /// state.
    pub fn search<E: Evaluator>(
        &self,
        config: MctsConfig,
        seed: u64,
        evaluator: E,
    ) -> [f32; ACTION_SPACE] {
        let seat = self.state.current;
        let tracker = self.trackers[seat as usize].expect("an agent seat has a tracker");
        let mut bot = searcher(config, seed, tracker, evaluator);
        let view = ObserverView::of(&self.state, seat);
        let visits = bot.visits(&view, &self.board, &self.legal);
        let mut out = [0.0; ACTION_SPACE];
        for (k, n) in visits.into_iter().enumerate() {
            out[action_index(self.legal.select(k as u32), seat)] = n as f32;
        }
        out
    }

    pub fn winner(&self) -> Option<u8> {
        rules::victory::winner(&self.state)
    }

    pub fn vps(&self) -> [u8; N_PLAYERS] {
        std::array::from_fn(|p| self.state.players[p].vps)
    }

    /// The observation and mask of the seat to act, which must be an agent.
    pub fn encode(&self, settings: &Settings, obs: &mut [f32], mask: &mut [f32; ACTION_SPACE]) {
        let seat = self.state.current;
        let tracker = self.trackers[seat as usize]
            .as_ref()
            .expect("an agent seat has a tracker");
        encode_view(
            &ObserverView::of(&self.state, seat),
            &self.board,
            tracker,
            settings.best_rate_only,
            obs,
            mask,
        );
    }
}

/// IS-MCTS for a seat that counts cards.
fn searcher<E: Evaluator>(
    config: MctsConfig,
    seed: u64,
    tracker: BeliefTracker,
    evaluator: E,
) -> SoIsmctsBot<E, BeliefTracker> {
    let mut bot = SoIsmctsBot::new(seed, evaluator).with_determinizer(tracker);
    bot.config = config;
    bot
}

/// The action of a seat played inside Rust. It is handed the seat's view and
/// not the table, so no kind of seat can read what it may not see.
fn decide(
    kind: &Seat,
    view: PlayerView<'_>,
    board: &Board,
    la: &LegalActions,
    tracker: Option<&BeliefTracker>,
    chair: &mut Chair,
    rng: &mut u64,
) -> Action {
    match kind {
        Seat::Agent => unreachable!("agent decisions come from outside"),
        Seat::Random => la.select(chair.random.choose(view, board, la, la.count())),
        Seat::Bot(_) => {
            let bot = chair.bot.as_mut().expect("a bot seat has a bot");
            la.select(bot.decide(&view.into(), board, la))
        }
        Seat::Net { net, temperature } => NET.with_borrow_mut(|s| {
            let tracker = tracker.expect("a network seat has a tracker");
            // Checkpoints play with whatever the engine allows.
            encode_view(&view.into(), board, tracker, false, &mut s.obs, &mut s.mask);
            let obs = Observation::from_flat(net.header(), &s.obs);
            net.forward(obs, &mut s.scratch, &mut s.out);
            let i = pick(&s.out.policy, &s.mask, *temperature, rng);
            action_from_index(i, view.seat())
        }),
        Seat::NetSearch { net, config } => {
            let tracker = *tracker.expect("a network seat has a tracker");
            let seed = mix(u64::from(rng::next_u32(rng)), u64::from(rng::next_u32(rng)));
            let mut broken = false;
            let evaluator = NetEvaluator::new(Local::new(net.clone()), &mut broken);
            let k = searcher(*config, seed, tracker, evaluator).decide(&view.into(), board, la);
            // Loading refuses weights that are not finite, so only an overflow
            // gets here, and the move it chose means nothing.
            assert!(!broken, "the checkpoint returned a NaN or an infinity");
            la.select(k)
        }
    }
}

#[cfg(test)]
mod tests {
    use catan_bots::HeuristicEvaluator;
    use catan_bots::bot::Kind;

    use super::*;

    #[test]
    fn pick_only_returns_legal_indices() {
        let logits = [5.0, 1.0, 9.0, 1.0];
        let mask = [0.0, 1.0, 0.0, 1.0];
        let mut state = rng::seed_state(1);
        let mut seen = [false; 4];
        for _ in 0..200 {
            seen[pick(&logits, &mask, 1.0, &mut state)] = true;
        }
        assert_eq!(seen, [false, true, false, true]);
    }

    #[test]
    fn pick_greedy_and_extreme_logits() {
        let mask = [1.0; 3];
        let mut state = rng::seed_state(1);
        assert_eq!(pick(&[0.0, 3.0, 2.0], &mask, 0.0, &mut state), 1);
        assert_eq!(pick(&[0.0, 1e30, -1e30], &mask, 1.0, &mut state), 1);
    }

    /// Deal again everything the acting seat cannot see, give the dice another
    /// seed, and let the rivals' card counters remember the new deal.
    fn reshuffled(real: &Table, random: &mut u64) -> Table {
        let me = real.state.current as usize;
        let view = ObserverView::of(&real.state, me as u8);
        let tracker = real.trackers[me].expect("the seat to act counts cards");
        let state = tracker.determinize(&view, &real.board, random);
        let trackers = std::array::from_fn(|s| {
            if s == me {
                Some(tracker)
            } else {
                let theirs = ObserverView::of(&state, s as u8);
                Some(BeliefTracker::from_view(&theirs))
            }
        });
        Table {
            board: real.board.clone(),
            state,
            legal: real.legal,
            actions: real.actions,
            players: real.players,
            seats: real.seats.clone(),
            trackers,
            chairs: real.chairs.clone(),
            rng: real.rng,
        }
    }

    /// The gate of issue #20 for the seats played inside Rust: the choice does
    /// not move when everything the seat cannot see does.
    #[test]
    fn seats_played_in_rust_ignore_hidden_cards() {
        let net = Arc::new(Network::random(encoder_header(Arch::Gnn, 8, 1, 16), 3).unwrap());
        let kinds = [
            Seat::Random,
            Seat::Net {
                net: net.clone(),
                temperature: 0.0,
            },
            Seat::Net {
                net,
                temperature: 1.0,
            },
        ];
        let mut random = rng::seed_state(6);
        let (mut positions, mut changed) = (0, 0);
        for game in 0..8 {
            // Agents, so that every seat counts cards and `advance` stops at
            // each decision for the test to make it.
            let lineup = std::array::from_fn(|_| Seat::Agent);
            let mut real = Table::new(game, &lineup, [0, 1, 2, 3], &Settings::default());
            let mut decisions = 0;
            while real.advance(&Settings::default(), None) && decisions < 1200 {
                decisions += 1;
                let me = real.state.current as usize;
                let mut other = reshuffled(&real, &mut random);
                let mut played = None;
                for (i, kind) in kinds.iter().enumerate() {
                    // Both tables draw from the same generators, and each kind
                    // moves them on from where the last one left them.
                    let chosen = [&mut real, &mut other].map(|t| {
                        decide(
                            kind,
                            PlayerView::new(&t.state, me as u8),
                            &t.board,
                            &t.legal,
                            t.trackers[me].as_ref(),
                            &mut t.chairs[me],
                            &mut t.rng,
                        )
                    });
                    assert_eq!(
                        chosen[0], chosen[1],
                        "kind {i}, game {game} decision {decisions}"
                    );
                    if i == (me + game as usize) % kinds.len() {
                        played = Some(chosen[0]);
                    }
                }
                positions += 1;
                changed += usize::from(
                    other.state.players.map(|p| (p.hand, p.devs))
                        != real.state.players.map(|p| (p.hand, p.devs)),
                );
                real.apply(played.expect("one of the kinds moves"));
            }
        }
        // A floor against a vacuous pass. It is low because card counting often
        // knows a rival's whole hand, and then the new deal is the old one.
        assert!(
            changed > positions / 4,
            "only {changed} of {positions} positions were actually reshuffled"
        );
    }

    /// The same gate for every `catan-bots` bot and for the search with a
    /// checkpoint, at a sample of positions: they are too slow for all of them.
    #[test]
    fn bot_seats_ignore_hidden_cards() {
        let net = Arc::new(Network::random(encoder_header(Arch::Gnn, 8, 1, 16), 3).unwrap());
        let budgets = [
            "alphabeta:depth=1",
            "turn:node_budget=40,max_depth=3",
            "mcts:iterations=32",
        ];
        let cheap = [Kind::First, Kind::Random, Kind::Weighted, Kind::Value];
        let mut kinds: Vec<Seat> = cheap.map(|k| Seat::Bot(k.into())).to_vec();
        kinds.extend(budgets.map(|text| Seat::Bot(text.parse().unwrap())));
        kinds.push(Seat::NetSearch {
            net,
            config: MctsConfig {
                iterations: 32,
                ..MctsConfig::default()
            },
        });
        let lineup = [Seat::Agent, Seat::Agent, Seat::Agent, Seat::Agent];
        let settings = Settings::default();
        let mut random = rng::seed_state(7);
        let (mut positions, mut changed) = (0, 0);
        for game in 0..4 {
            let mut real = Table::new(game, &lineup, [0, 1, 2, 3], &settings);
            let mut decisions = 0;
            while real.advance(&settings, None) && decisions < 1200 {
                decisions += 1;
                if decisions % 17 == 0 {
                    let me = real.state.current as usize;
                    let mut other = reshuffled(&real, &mut random);
                    positions += 1;
                    changed += usize::from(
                        other.state.players.map(|p| (p.hand, p.devs))
                            != real.state.players.map(|p| (p.hand, p.devs)),
                    );
                    for (i, kind) in kinds.iter().enumerate() {
                        let chosen = [&mut real, &mut other].map(|t| {
                            let mut chair = t.chairs[me].clone();
                            if let Seat::Bot(spec) = kind {
                                chair.bot = Some(Box::new(spec.build(decisions)));
                            }
                            let mut rng = decisions;
                            decide(
                                kind,
                                PlayerView::new(&t.state, me as u8),
                                &t.board,
                                &t.legal,
                                t.trackers[me].as_ref(),
                                &mut chair,
                                &mut rng,
                            )
                        });
                        assert_eq!(
                            chosen[0], chosen[1],
                            "kind {i}, game {game} decision {decisions}"
                        );
                    }
                }
                let k = rng::below(&mut random, real.legal.count());
                real.apply(real.legal.select(k));
            }
        }
        assert!(
            changed > positions / 3,
            "only {changed} of {positions} positions were actually reshuffled"
        );
    }

    /// Deal again everything the acting seat cannot see, give the dice another
    /// seed, and let the rivals' card counters remember the new deal: the
    /// search must answer exactly as before.
    #[test]
    fn search_ignores_hidden_cards() {
        let net = Arc::new(Network::random(encoder_header(Arch::Gnn, 8, 1, 16), 3).unwrap());
        let lineup = [Seat::Agent, Seat::Agent, Seat::Agent, Seat::Agent];
        let settings = Settings::default();
        let config = MctsConfig {
            iterations: 48,
            time_budget: None,
            c_puct: 1.5,
        };
        let heuristic = HeuristicEvaluator::default;
        let network = |t: &Table, seed| {
            let mut broken = false;
            let forward = Local::new(net.clone());
            t.search(config, seed, NetEvaluator::new(forward, &mut broken))
        };
        let mut random = rng::seed_state(5);
        let (mut positions, mut changed) = (0, 0);
        for game in 0..4 {
            let mut real = Table::new(game, &lineup, [0, 1, 2, 3], &settings);
            let mut decisions = 0;
            while real.advance(&settings, None) && decisions < 1200 {
                decisions += 1;
                if decisions % 17 == 0 {
                    // Other generators too: a search that drew on the table's
                    // own would answer differently here.
                    let mut other = reshuffled(&real, &mut random);
                    for (chair, random) in other.chairs.iter_mut().zip(RandomPolicy::seats(!game)) {
                        chair.random = random;
                    }
                    other.rng = 0;
                    positions += 1;
                    changed += usize::from(
                        other.state.players.map(|p| (p.hand, p.devs))
                            != real.state.players.map(|p| (p.hand, p.devs)),
                    );
                    assert_eq!(
                        real.search(config, decisions, heuristic()),
                        other.search(config, decisions, heuristic()),
                        "heuristic, game {game} decision {decisions}"
                    );
                    assert_eq!(
                        network(&real, decisions),
                        network(&other, decisions),
                        "network, game {game} decision {decisions}"
                    );
                }
                let k = rng::below(&mut random, real.legal.count());
                real.apply(real.legal.select(k));
            }
        }
        // Fewer than the bots' gate asks: card counting often knows a rival's
        // whole hand, and then the new deal is the old one.
        assert!(
            changed > positions / 3,
            "only {changed} of {positions} positions were actually reshuffled"
        );
    }
}
