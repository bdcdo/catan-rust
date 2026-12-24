//! One game at a table of four players, local or external.
//!
//! The loop works in **moves**, the Open Seat Protocol's granularity: a move is
//! the run of `catan-core` actions that ends where another engine would ask
//! again (robber and steal, a development card and its picks, a whole discard).
//! A local policy chooses those actions one at a time; an external agent chooses
//! the whole move at once.
//!
//! The dice come from a stream of their own, not from the one inside
//! `GameState`, which also feeds steals and development cards. So the k-th roll
//! of a board is the same in all four rotations whatever the players do, and the
//! referee can report both faces.

use std::time::Duration;

use catan_core::action::*;
use catan_core::legal::{LegalActions, flag};
use catan_core::policy::Policy;
use catan_core::rules::{self, frontier, production};
use catan_core::state::{N_PLAYERS, SETUP_TURNS, flags};
use catan_core::{Action, Board, GameState, Phase, PlayerView};
use serde_json::{Value, json};

use crate::osp::{self, Remote};
use crate::seed::{Stream, derive};

/// Player turns after the setup before a game is abandoned as a draw. The value
/// of Catanatron's `TURNS_LIMIT`.
pub const DEFAULT_TURN_LIMIT: u16 = 1000;

/// The game as the arena referees it.
#[derive(Clone)]
pub struct Table<'a> {
    pub state: GameState,
    pub board: &'a Board,
    /// The dice of the current turn, once rolled.
    pub roll: Option<(u8, u8)>,
    dice: u64,
}

impl<'a> Table<'a> {
    pub fn new(seed: u64, board: &'a Board) -> Table<'a> {
        Table {
            state: GameState::new(seed, board),
            board,
            roll: None,
            dice: derive(seed, Stream::Dice, 0),
        }
    }

    /// Apply a legal action.
    pub fn apply(&mut self, action: Action) {
        if action.kind() == K_ROLL {
            let a = catan_core::rng::below(&mut self.dice, 6) as u8 + 1;
            let b = catan_core::rng::below(&mut self.dice, 6) as u8 + 1;
            self.roll = Some((a, b));
            resolve_roll(&mut self.state, self.board, a + b);
            return;
        }
        if action.kind() == K_END_TURN {
            self.roll = None;
        }
        rules::apply(&mut self.state, self.board, action);
    }

    /// Player turns played since the setup.
    pub fn turns(&self) -> u16 {
        self.state.turn.saturating_sub(SETUP_TURNS)
    }
}

/// The legal actions under the arena's ruleset, which declares `road_building:
/// forced`: the card needs a road left and a place for it. `catan-core` offers
/// it without either.
pub fn legal(s: &GameState) -> LegalActions {
    let mut la = rules::generate(s);
    let card = 1 << flag::PLAY_ROAD_BUILDING;
    let p = s.current as usize;
    if la.flags & card != 0
        && (s.players[p].roads_left() == 0 || frontier::road_frontier(s, p) == 0)
    {
        la.flags &= !card;
    }
    la
}

/// What `rules::apply` does for `K_ROLL`, with the sum given from outside.
fn resolve_roll(s: &mut GameState, board: &Board, sum: u8) {
    s.turn_flags |= flags::ROLLED;
    if sum == 7 {
        rules::begin_seven(s);
    } else {
        production::distribute(s, board, sum);
        s.phase = Phase::Main;
    }
}

/// Whether `seat`'s move goes on after `last`.
fn mid_move(s: &GameState, seat: u8, last: Action) -> bool {
    match s.phase {
        Phase::Steal | Phase::YearOfPlenty1 | Phase::YearOfPlenty2 | Phase::Monopoly => true,
        // The next seat to discard is never the one that just finished.
        Phase::Discard => last.kind() == K_DISCARD && s.current == seat,
        _ => false,
    }
}

pub enum Player<P: Policy> {
    Local(P),
    Remote(Box<Remote>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatFailure {
    pub seat: u8,
    /// The move number, when the failure happened at a decision.
    pub n: Option<u32>,
    pub code: String,
    pub by_agent: bool,
    pub message: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeatTiming {
    pub decisions: u32,
    pub total: Duration,
    pub max: Duration,
}

impl SeatTiming {
    pub fn add(&mut self, spent: Duration) {
        self.decisions += 1;
        self.total += spent;
        self.max = self.max.max(spent);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameRecord {
    /// `None` for a game cut short: the turn limit, or a failure.
    pub winner: Option<u8>,
    /// Victory points, hidden cards included.
    pub vp: [u8; N_PLAYERS],
    pub turns: u16,
    pub moves: u32,
    pub actions: u32,
    pub failures: Vec<SeatFailure>,
    pub timing: [SeatTiming; N_PLAYERS],
    /// Seats whose agent was handed every hand (`needs: truth`).
    pub open_hand: [bool; N_PLAYERS],
}

impl GameRecord {
    pub fn truncated(&self) -> bool {
        self.winner.is_none() && self.failures.is_empty()
    }

    /// Which seats failed.
    pub fn failed(&self) -> [bool; N_PLAYERS] {
        std::array::from_fn(|seat| self.failures.iter().any(|f| f.seat as usize == seat))
    }

    /// The fields every `--out` line carries.
    pub fn to_json(&self) -> Value {
        let failures: Vec<Value> = self
            .failures
            .iter()
            .map(|f| json!({"seat": f.seat, "n": f.n, "code": f.code, "message": f.message}))
            .collect();
        json!({
            "winner": self.winner,
            "vp": self.vp,
            "turns": self.turns,
            "moves": self.moves,
            "actions": self.actions,
            "open_hand": self.open_hand,
            "failures": failures,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GameOptions {
    pub turn_limit: u16,
    /// Time an external agent has per decision.
    pub decide: Duration,
}

impl Default for GameOptions {
    fn default() -> Self {
        GameOptions {
            turn_limit: DEFAULT_TURN_LIMIT,
            decide: Duration::from_secs(10),
        }
    }
}

/// Play one game to its end. A failure of an external seat ends the game there.
pub fn play<P: Policy>(
    game_id: &str,
    seed: u64,
    board: &Board,
    players: &mut [Player<P>; N_PLAYERS],
    options: GameOptions,
) -> GameRecord {
    let mut table = Table::new(seed, board);
    let mut record = GameRecord {
        winner: None,
        vp: [0; N_PLAYERS],
        turns: 0,
        moves: 0,
        actions: 0,
        failures: Vec::new(),
        timing: Default::default(),
        open_hand: std::array::from_fn(
            |seat| matches!(&players[seat], Player::Remote(r) if r.open_hand()),
        ),
    };

    for (seat, player) in players.iter_mut().enumerate() {
        if let Player::Remote(remote) = player
            && let Err(failure) = remote.before(game_id, seat as u8, seed, &table, options)
        {
            record.failures.push(failure.at(seat as u8, None));
        }
    }

    let observed = players
        .iter()
        .any(|p| matches!(p, Player::Remote(r) if r.observes()));
    let mut played = Vec::new();

    while record.failures.is_empty() && table.state.phase != Phase::GameOver {
        if table.turns() >= options.turn_limit || record.actions >= catan_core::sim::MAX_ACTIONS {
            break;
        }
        let mut la = legal(&table.state);
        // A road building card with nowhere to go is no move in the protocol.
        if la.count() == 1 && la.select(0).kind() == K_SKIP {
            table.apply(la.select(0));
            record.actions += 1;
            continue;
        }

        let seat = table.state.current;
        let n = record.moves;
        let before = observed.then(|| table.clone());
        played.clear();

        match &mut players[seat as usize] {
            Player::Local(policy) => loop {
                let counts = la.counts();
                let choices = catan_core::legal::total(&counts);
                let k = if choices == 1 {
                    0
                } else {
                    let start = std::time::Instant::now();
                    let view = PlayerView::new(&table.state, table.state.current);
                    let k = policy.choose(view, board, &la, choices);
                    record.timing[seat as usize].add(start.elapsed());
                    k
                };
                assert!(k < choices, "policy chose index {k} of {choices}");
                let action = la.select_with(&counts, k);
                table.apply(action);
                played.push(action);
                if !mid_move(&table.state, seat, action) {
                    break;
                }
                la = legal(&table.state);
            },
            Player::Remote(remote) => {
                match remote.decide(n, &table, options, &mut record.timing[seat as usize]) {
                    Ok(actions) => {
                        for &action in &actions {
                            table.apply(action);
                        }
                        played = actions;
                    }
                    Err(failure) => {
                        record.failures.push(failure.at(seat, Some(n)));
                        break;
                    }
                }
            }
        }

        record.actions += played.len() as u32;
        record.moves += 1;

        if let Some(before) = before {
            for (viewer, player) in players.iter_mut().enumerate() {
                if let Player::Remote(remote) = player
                    && remote.observes()
                    && let Err(failure) =
                        remote.step(n, viewer as u8, seat, &before, &played, &table)
                {
                    record.failures.push(failure.at(viewer as u8, Some(n)));
                }
            }
        }
    }

    record.turns = table.turns();
    if record.failures.is_empty() {
        record.winner = rules::victory::winner(&table.state);
    }
    for (seat, vp) in record.vp.iter_mut().enumerate() {
        *vp = table.state.players[seat].vps;
    }

    if players.iter().any(|p| matches!(p, Player::Remote(_))) {
        let result = osp::result_record(seed, &record, players);
        for (viewer, player) in players.iter_mut().enumerate() {
            // After its own failure an agent hears nothing more of the game.
            if let Player::Remote(remote) = player
                && !record.failures.iter().any(|f| f.seat as usize == viewer)
            {
                remote.after(viewer as u8, &table, &record, &result);
            }
        }
    }
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;
    use crate::policy::BuiltinKind;

    fn players(kind: BuiltinKind) -> [Player<crate::policy::Builtin>; N_PLAYERS] {
        std::array::from_fn(|i| Player::Local(kind.build(100 + i as u64)))
    }

    #[test]
    fn local_games_finish_and_replay_exactly() {
        for seed in 0..30 {
            let board = benchmark_board(seed);
            let play_once = || {
                play(
                    "t",
                    seed,
                    &board,
                    &mut players(BuiltinKind::Random),
                    GameOptions::default(),
                )
            };
            let mut a = play_once();
            let mut b = play_once();
            assert!(a.winner.is_some(), "seed {seed}: no winner");
            assert!(a.vp[a.winner.unwrap() as usize] >= 10);
            a.timing = Default::default();
            b.timing = Default::default();
            assert_eq!(a, b, "seed {seed}");
        }
    }

    #[test]
    fn the_turn_limit_cuts_a_game_short_with_no_winner() {
        let board = benchmark_board(1);
        let options = GameOptions {
            turn_limit: 5,
            ..GameOptions::default()
        };
        let record = play("t", 1, &board, &mut players(BuiltinKind::Random), options);
        assert!(record.truncated());
        assert_eq!(record.turns, 5);
    }

    #[test]
    fn road_building_is_not_offered_without_a_road_to_place() {
        let board = benchmark_board(1);
        let mut s = GameState::new(1, &board);
        let mut policy = BuiltinKind::Random.build(1);
        while s.phase != Phase::Main {
            let la = rules::generate(&s);
            let view = PlayerView::new(&s, s.current);
            let k = policy.choose(view, &board, &la, la.count());
            rules::apply(&mut s, &board, la.select(k));
        }
        let me = s.current as usize;
        s.players[me].devs[catan_core::cards::ROAD_BUILDING as usize] = 1;
        let offered = |s: &GameState| legal(s).flags & (1 << flag::PLAY_ROAD_BUILDING) != 0;
        assert!(offered(&s));
        // All fifteen pieces on the board.
        let mut edges = 0..catan_core::topology::N_EDGES;
        while s.players[me].roads_left() > 0 {
            s.players[me].roads |= 1 << edges.next().expect("an edge for each piece");
        }
        assert!(!offered(&s));
    }

    /// `resolve_roll` repeats a piece of the engine, so hold it to the engine:
    /// at every roll of real games, what `rules::apply` did must be what
    /// `resolve_roll` does for one of the eleven sums.
    #[test]
    fn a_roll_resolves_as_the_engine_would() {
        let same = |a: &GameState, b: &GameState| {
            a.players == b.players
                && a.bank == b.bank
                && (a.phase, a.current, a.discard_owed) == (b.phase, b.current, b.discard_owed)
                && a.turn_flags == b.turn_flags
        };
        let mut rolls = 0;
        for seed in 0..10 {
            let board = benchmark_board(seed);
            let mut s = GameState::new(seed, &board);
            let mut policy = BuiltinKind::Random.build(seed);
            for _ in 0..3_000 {
                if s.phase == Phase::GameOver {
                    break;
                }
                let la = rules::generate(&s);
                let view = PlayerView::new(&s, s.current);
                let action = la.select(policy.choose(view, &board, &la, la.count()));
                if action.kind() == K_ROLL {
                    let mut engine = s;
                    rules::apply(&mut engine, &board, action);
                    let matched = (2..=12).any(|sum| {
                        let mut ours = s;
                        resolve_roll(&mut ours, &board, sum);
                        same(&ours, &engine)
                    });
                    assert!(
                        matched,
                        "seed {seed}: the engine resolved a roll differently"
                    );
                    rolls += 1;
                }
                rules::apply(&mut s, &board, action);
            }
        }
        assert!(rolls > 500, "only {rolls} rolls seen");
    }

    /// Common random numbers: the k-th roll does not depend on what was stolen
    /// or bought in between.
    #[test]
    fn the_dice_do_not_depend_on_the_play() {
        let board = benchmark_board(3);
        let rolls = |kind: BuiltinKind| {
            let mut table = Table::new(9, &board);
            let mut policy = kind.build(1);
            let mut rolls = Vec::new();
            while rolls.len() < 40 {
                let la = rules::generate(&table.state);
                let view = PlayerView::new(&table.state, table.state.current);
                let k = policy.choose(view, &board, &la, la.count());
                let action = la.select(k);
                table.apply(action);
                if action.kind() == K_ROLL {
                    rolls.push(table.roll.unwrap());
                }
            }
            rolls
        };
        assert_eq!(rolls(BuiltinKind::Random), rolls(BuiltinKind::Weighted));
    }
}
