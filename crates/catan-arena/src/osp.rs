//! Open Seat Protocol, version 2: one JSON object per line between a referee and
//! an agent. Specification: `Bridges/PROTOCOL.md` in OfficialLahusa/Lanzenbrecher.
//!
//! Both roles live here. [`Remote`] is the arena refereeing an external agent;
//! [`AgentSession`] is a `catan-rust` policy playing under somebody's referee.
//!
//! Not covered: trading between players (the arena's games have none, and as
//! agent it declines offers), `world` views, and a game clock.

pub mod moves;
pub mod sgn;
pub mod view;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use catan_core::action::*;
use catan_core::cards::N_DEV_KINDS;
use catan_core::policy::Policy;
use catan_core::state::N_PLAYERS;
use catan_core::{Action, Board};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::game::{GameOptions, GameRecord, Player, SeatFailure, SeatTiming, Table};

pub const PROTOCOL: &str = "osp";
pub const VERSION: u64 = 2;
/// Time for the answers to `handshake` and `before`: starting a process and
/// loading a model.
pub const ANSWER_TIME: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub code: String,
    pub message: String,
    pub by_agent: bool,
}

impl Failure {
    fn referee(code: &str, message: impl Into<String>) -> Failure {
        Failure {
            code: code.into(),
            message: message.into(),
            by_agent: false,
        }
    }

    fn from_agent(message: &Value) -> Failure {
        Failure {
            code: message["code"].as_str().unwrap_or("internal").into(),
            message: message["message"].as_str().unwrap_or("no message").into(),
            by_agent: true,
        }
    }

    pub fn at(self, seat: u8, n: Option<u32>) -> SeatFailure {
        SeatFailure {
            seat,
            n,
            code: self.code,
            by_agent: self.by_agent,
            message: self.message,
        }
    }
}

/// The referee's line to an agent.
pub trait Channel: Send {
    fn send(&mut self, message: &Value) -> Result<(), Failure>;
    /// The agent's next message, within `limit`.
    fn receive(&mut self, limit: Duration) -> Result<Value, Failure>;
}

/// An agent process, spoken to over its standard input and output.
pub struct ProcessChannel {
    child: Child,
    /// Lines for the thread that writes them, so that an agent that stops
    /// reading cannot block the referee.
    input: Option<Sender<String>>,
    /// The JSON objects it printed; any other line is its logging.
    messages: Receiver<Value>,
}

impl ProcessChannel {
    /// Start `command` through the shell. Its standard error stays on ours.
    ///
    /// The shell replaces itself with a single program, so killing the child
    /// kills the agent. In a chain of commands, write `exec` before the last.
    pub fn spawn(command: &str) -> std::io::Result<ProcessChannel> {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped");
        let (input, lines) = channel::<String>();
        std::thread::spawn(move || {
            for line in lines {
                let written = stdin.write_all(line.as_bytes());
                if written.and_then(|()| stdin.flush()).is_err() {
                    break;
                }
            }
        });
        let mut stdout = BufReader::new(child.stdout.take().expect("piped"));
        let (tx, messages) = channel();
        std::thread::spawn(move || {
            // Bytes, not `lines()`: logging need not be valid UTF-8.
            let mut line = Vec::new();
            while stdout.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                if let Ok(message @ Value::Object(_)) = serde_json::from_slice(&line)
                    && tx.send(message).is_err()
                {
                    break;
                }
                line.clear();
            }
        });
        Ok(ProcessChannel {
            child,
            input: Some(input),
            messages,
        })
    }
}

impl Channel for ProcessChannel {
    fn send(&mut self, message: &Value) -> Result<(), Failure> {
        let gone = || Failure::referee("ended", "the agent stopped reading");
        let input = self.input.as_ref().ok_or_else(gone)?;
        input.send(format!("{message}\n")).map_err(|_| gone())
    }

    fn receive(&mut self, limit: Duration) -> Result<Value, Failure> {
        let timeout = || Failure::referee("timeout", "no answer in time");
        // A spent limit is a timeout even with messages queued, or an agent
        // that never stops talking would hold the referee for ever.
        if limit.is_zero() {
            return Err(timeout());
        }
        self.messages.recv_timeout(limit).map_err(|e| match e {
            RecvTimeoutError::Timeout => timeout(),
            RecvTimeoutError::Disconnected => {
                Failure::referee("ended", "the agent closed its output")
            }
        })
    }
}

impl Drop for ProcessChannel {
    fn drop(&mut self) {
        // Closing its input asks it to leave; kill it if it does not.
        self.input = None;
        for _ in 0..100 {
            if !matches!(self.child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Needs {
    View,
    Truth,
}

/// An external agent in one seat of one game.
pub struct Remote {
    channel: Box<dyn Channel>,
    name: String,
    needs: Needs,
    observe: bool,
    lean: bool,
    game_id: String,
    seat: u8,
    resyncs: u32,
    handshake: Option<Failure>,
}

impl Remote {
    /// Greet the agent. A failed handshake is reported by [`Remote::before`],
    /// so that it lands in a game's record like any other failure.
    pub fn connect(channel: Box<dyn Channel>) -> Remote {
        let mut remote = Remote {
            channel,
            name: "unnamed".into(),
            needs: Needs::View,
            observe: false,
            lean: false,
            game_id: String::new(),
            seat: 0,
            resyncs: 0,
            handshake: None,
        };
        remote.handshake = remote.greet().err();
        remote
    }

    /// Whether the agent is handed every hand.
    pub fn open_hand(&self) -> bool {
        self.needs == Needs::Truth
    }

    pub fn observes(&self) -> bool {
        self.observe
    }

    /// Tell the agent what failed, if it still listens.
    fn fail(&mut self, n: Option<u32>, code: &str, message: impl Into<String>) -> Failure {
        let failure = Failure::referee(code, message);
        let game_id = (!self.game_id.is_empty()).then_some(&self.game_id);
        let _ = self.channel.send(&json!({
            "type": "failure", "game_id": game_id, "n": n,
            "code": failure.code, "message": failure.message,
        }));
        failure
    }

    fn greet(&mut self) -> Result<(), Failure> {
        self.channel
            .send(&json!({"type": "handshake", "protocol": PROTOCOL, "version": VERSION}))?;
        let answer = self.channel.receive(ANSWER_TIME)?;
        if answer["type"] == "failure" {
            return Err(Failure::from_agent(&answer));
        }
        if answer["type"] != "handshake"
            || answer["protocol"] != PROTOCOL
            || answer["version"] != VERSION
        {
            return Err(self.fail(None, "version", "not an osp version 2 handshake"));
        }
        if let Some(name) = answer["name"].as_str() {
            self.name = name.into();
        }
        self.needs = match answer["needs"].as_str() {
            None | Some("view") => Needs::View,
            Some("truth") => Needs::Truth,
            Some(other) => {
                let message = format!("this referee serves view and truth, not {other}");
                return Err(self.fail(None, "unsupported", message));
            }
        };
        self.observe = answer["observe"] == true;
        self.lean = answer["lean"] == true;
        if self.lean && !self.observe {
            return Err(self.fail(None, "unsupported", "a lean agent has to observe"));
        }
        let plays_standard = answer["rulesets"]
            .as_array()
            .is_some_and(|r| r.iter().any(|preset| preset == "standard"));
        if !plays_standard {
            return Err(self.fail(None, "unsupported", "the arena plays the standard preset"));
        }
        Ok(())
    }

    fn seen(&self, table: &Table) -> Value {
        view::encode(table, (self.needs == Needs::View).then_some(self.seat))
    }

    /// Start the game and wait for `ready`.
    pub fn before(
        &mut self,
        game_id: &str,
        seat: u8,
        seed: u64,
        table: &Table,
        options: GameOptions,
    ) -> Result<(), Failure> {
        if let Some(failure) = self.handshake.clone() {
            return Err(failure);
        }
        self.game_id = game_id.into();
        self.seat = seat;
        let state = self.seen(table);
        self.channel.send(&json!({
            "type": "before",
            "game_id": game_id,
            "seat": seat,
            "players": N_PLAYERS,
            "ruleset": ruleset(options),
            "budget": {
                "decide_ms": options.decide.as_millis() as u64,
                "game_ms": null, "threads": null, "gpu": true,
            },
            "seed": agent_seed(seed),
            "board": sgn::board_json(table.board),
            "state": state,
        }))?;
        let deadline = Instant::now() + ANSWER_TIME;
        loop {
            let answer = self
                .channel
                .receive(deadline.saturating_duration_since(Instant::now()))?;
            match answer["type"].as_str() {
                Some("ready") if answer["game_id"] == game_id => return Ok(()),
                Some("failure") => return Err(Failure::from_agent(&answer)),
                Some("ready" | "decide") => continue,
                _ => return Err(self.fail(None, "malformed", "expected ready")),
            }
        }
    }

    /// Ask for a move and return the engine actions that play it.
    pub fn decide(
        &mut self,
        n: u32,
        table: &Table,
        options: GameOptions,
        timing: &mut SeatTiming,
    ) -> Result<Vec<Action>, Failure> {
        let mut moves = moves::legal_moves(&table.state);
        let legal: Vec<Value> = moves.iter().map(|m| m.0.clone()).collect();
        let state = self.seen(table);
        let mut message = json!({
            "type": "decide", "game_id": self.game_id, "n": n, "seat": self.seat,
            "hash": view::hash(&state), "legal": legal,
        });
        if !self.lean {
            message["state"] = state.clone();
        }
        let start = Instant::now();
        self.channel.send(&message)?;
        loop {
            let left = options.decide.saturating_sub(start.elapsed());
            let answer = match self.channel.receive(left) {
                Ok(answer) => answer,
                Err(f) if f.code == "timeout" => {
                    return Err(self.fail(Some(n), "timeout", "no answer within decide_ms"));
                }
                Err(f) => return Err(f),
            };
            let old = answer["n"].as_u64().is_some_and(|m| m < n as u64);
            match answer["type"].as_str() {
                Some("failure") => return Err(Failure::from_agent(&answer)),
                Some("ready") => continue,
                Some("decide" | "resync") if old => continue,
                Some("resync") if answer["n"] == n => {
                    self.resyncs += 1;
                    message["state"] = state.clone();
                    self.channel.send(&message)?;
                }
                Some("decide") if answer["n"] == n && start.elapsed() > options.decide => {
                    return Err(self.fail(Some(n), "timeout", "answered after decide_ms"));
                }
                Some("decide") if answer["n"] == n => {
                    // Matched against our own list, never decoded and trusted.
                    let Some(at) = legal.iter().position(|m| *m == answer["action"]) else {
                        return Err(self.fail(Some(n), "illegal", "not one of the legal moves"));
                    };
                    timing.add(start.elapsed());
                    return Ok(moves.swap_remove(at).1);
                }
                Some("decide") => {
                    return Err(self.fail(Some(n), "illegal", "answered another decision"));
                }
                _ => return Err(self.fail(Some(n), "malformed", "expected a decision")),
            }
        }
    }

    /// Report the move `seat` made to this observing agent in `viewer`'s seat.
    pub fn step(
        &mut self,
        n: u32,
        viewer: u8,
        seat: u8,
        before: &Table,
        actions: &[Action],
        after: &Table,
    ) -> Result<(), Failure> {
        let mut result = move_result(seat, before, actions, after);
        if self.needs == Needs::View && viewer != seat {
            result = hide(result, viewer, actions);
        }
        let mut message = json!({
            "type": "step", "game_id": self.game_id, "n": n, "seat": seat,
            "action": moves::encode(actions), "result": result,
        });
        if self.needs == Needs::Truth {
            message["state"] = view::encode(before, None);
        }
        self.channel.send(&message)
    }

    /// End the game for the agent.
    pub fn after(&mut self, viewer: u8, table: &Table, record: &GameRecord, result: &Value) {
        let vp: Vec<Option<u8>> = (0..N_PLAYERS)
            .map(|p| {
                let finished = record.winner.is_some();
                let shown = finished || self.needs == Needs::Truth || viewer as usize == p;
                shown.then_some(table.state.players[p].vps)
            })
            .collect();
        let _ = self.channel.send(&json!({
            "type": "after", "game_id": self.game_id, "winner": record.winner, "vp": vp,
            "truncated": record.winner.is_none(), "result": result,
        }));
    }
}

fn agent_seed(seed: u64) -> u64 {
    // Through SHA-256, not a slice of the game seed: the game seed also drives
    // the dice, and the generator's own mixer can be run backwards.
    let digest = Sha256::digest([b"osp-agent-seed".as_slice(), &seed.to_le_bytes()].concat());
    u64::from(u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) >> 1)
}

/// The rules the arena plays, as differences from the `standard` preset.
fn ruleset(options: GameOptions) -> Value {
    json!({
        "preset": "standard",
        "player_trading": "none",
        "robber_victims": "with_cards",
        "road_building": "forced",
        "turn_limit": options.turn_limit,
    })
}

/// What a move did, as the referee knows it.
fn move_result(seat: u8, before: &Table, actions: &[Action], after: &Table) -> Value {
    let (b, a) = (&before.state, &after.state);
    let gained = |p: usize| {
        let r = (0..5).find(|&r| a.players[p].hand[r] < b.players[p].hand[r])?;
        Some(sgn::RESOURCE_NAMES[r])
    };
    match actions[0].kind() {
        K_ROLL => json!({"dice": after.roll.map(|(x, y)| [x, y])}),
        K_BUY_DEV => {
            let p = seat as usize;
            let card = (0..N_DEV_KINDS)
                .find(|&k| a.players[p].devs[k] > b.players[p].devs[k])
                .map(|k| sgn::DEV_NAMES[k]);
            json!({"card": card})
        }
        K_MOVE_ROBBER => {
            let stolen = actions.get(1).and_then(|s| gained(s.arg() as usize));
            json!({"stolen": stolen})
        }
        K_PLAY_MONOPOLY => {
            let r = actions[1].arg() as usize;
            let taken: serde_json::Map<String, Value> = (0..N_PLAYERS)
                .filter(|&p| p != seat as usize)
                .map(|p| (p.to_string(), json!(b.players[p].hand[r])))
                .collect();
            json!({"taken": taken})
        }
        _ => Value::Null,
    }
}

/// Another seat's move as `viewer` may see it.
fn hide(result: Value, viewer: u8, actions: &[Action]) -> Value {
    match actions[0].kind() {
        K_BUY_DEV => json!({"card": null}),
        K_MOVE_ROBBER => {
            let victim = actions.get(1).map(|s| s.arg());
            if victim != Some(viewer) && !result["stolen"].is_null() {
                json!({"stolen": "unknown"})
            } else {
                result
            }
        }
        _ => result,
    }
}

/// The protocol's result record of a finished game.
pub fn result_record<P: Policy>(seed: u64, record: &GameRecord, players: &[Player<P>]) -> Value {
    let seats: Vec<Value> = players
        .iter()
        .enumerate()
        .map(|(seat, player)| {
            let remote = match player {
                Player::Remote(r) => Some(r),
                Player::Local(_) => None,
            };
            let failures: Vec<Value> = record
                .failures
                .iter()
                .filter(|f| f.seat as usize == seat)
                .map(|f| {
                    let by = if f.by_agent { "agent" } else { "referee" };
                    json!({"n": f.n, "code": f.code, "by": by, "message": f.message})
                })
                .collect();
            let timing = &record.timing[seat];
            json!({
                "seat": seat,
                "agent": remote.map(|r| r.name.clone()),
                "needs": remote.map(|r| if r.needs == Needs::View { "view" } else { "truth" }),
                "observe": remote.map(|r| r.observe),
                "lean": remote.map(|r| r.lean),
                "decisions": timing.decisions,
                "time_ms": timing.total.as_millis() as u64,
                "max_ms": timing.max.as_millis() as u64,
                "resyncs": remote.map_or(0, |r| r.resyncs),
                "fallbacks": 0,
                "failures": failures,
            })
        })
        .collect();
    json!({
        "seed": agent_seed(seed), "moves": record.moves, "turns": record.turns,
        "seats": seats,
    })
}

/// A policy playing as an Open Seat Agent: feed it the referee's messages and
/// send back what it returns.
pub struct AgentSession<P, F> {
    name: String,
    make: F,
    game: Option<Game<P>>,
}

struct Game<P> {
    id: String,
    board: Board,
    policy: P,
    /// Draws the hidden cards of each decision's state.
    rng: u64,
}

impl<P: Policy, F: FnMut(u64) -> P> AgentSession<P, F> {
    /// `make` builds a policy from the seed of each game's `before`.
    pub fn new(name: impl Into<String>, make: F) -> Self {
        AgentSession {
            name: name.into(),
            make,
            game: None,
        }
    }

    /// The answer to a referee's message, if it takes one.
    pub fn handle(&mut self, message: &Value) -> Option<Value> {
        let game_id = &message["game_id"];
        let n = &message["n"];
        let failure = |code: &str, text: String| {
            Some(json!({
                "type": "failure", "game_id": game_id, "n": n,
                "code": code, "message": text, "detail": null,
            }))
        };
        match message["type"].as_str() {
            Some("handshake") => {
                if message["protocol"] != PROTOCOL || message["version"] != VERSION {
                    return failure("version", "this agent speaks osp 2".into());
                }
                // `catanatron` too: the agent only ever picks from the listed
                // moves, so it needs no rule of its own to play it.
                Some(json!({
                    "type": "handshake", "protocol": PROTOCOL, "version": VERSION,
                    "name": self.name, "rulesets": ["standard", "catanatron"],
                    "observe": false, "needs": "view", "lean": false,
                }))
            }
            Some("before") => {
                self.game = None;
                if message["players"] != N_PLAYERS {
                    let text = "this agent plays four-player games".into();
                    return failure("unsupported", text);
                }
                let board = match sgn::read_board(&message["board"]) {
                    Ok(board) => board,
                    Err(e) => return failure("unsupported", e),
                };
                let Some(id) = game_id.as_str() else {
                    return failure("malformed", "before without game_id".into());
                };
                let seed = message["seed"].as_u64().unwrap_or(0);
                let seat = message["seat"].as_u64().unwrap_or(0);
                let mixed = crate::seed::derive(seed, crate::seed::Stream::Policy, seat);
                self.game = Some(Game {
                    id: id.into(),
                    board,
                    policy: (self.make)(mixed),
                    rng: mixed,
                });
                Some(json!({"type": "ready", "game_id": id}))
            }
            Some("decide") => {
                let Some(game) = self.game.as_mut().filter(|g| *game_id == g.id) else {
                    return failure("internal", "decide outside a game".into());
                };
                let Some(legal) = message["legal"].as_array() else {
                    return failure("malformed", "decide without legal".into());
                };
                if message["state"].is_null() {
                    return failure("malformed", "decide without state".into());
                }
                let state = match view::decode(&message["state"], &game.board, legal, &mut game.rng)
                {
                    Ok(state) => state,
                    Err(e) => return failure("malformed", e),
                };
                match moves::choose(&mut game.policy, &state, &game.board, legal) {
                    Some(at) => Some(json!({
                        "type": "decide", "game_id": game.id, "n": n, "action": legal[at],
                    })),
                    None => failure("malformed", "no legal move".into()),
                }
            }
            Some("after" | "failure") => {
                self.game = None;
                None
            }
            _ => None,
        }
    }
}

/// Run an agent over a line-based stream until it closes.
pub fn serve<P: Policy, F: FnMut(u64) -> P>(
    session: &mut AgentSession<P, F>,
    input: impl BufRead,
    mut output: impl Write,
) -> std::io::Result<()> {
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str::<Value>(&line) {
            Ok(message) => session.handle(&message),
            Err(e) => Some(json!({
                "type": "failure", "game_id": null, "n": null,
                "code": "malformed", "message": e.to_string(),
            })),
        };
        if let Some(answer) = answer {
            writeln!(output, "{answer}")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod loopback {
    //! An agent in the referee's own process, with every message it saw.

    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::policy::{Builtin, BuiltinKind};

    pub struct Loopback {
        pub(super) session: AgentSession<Builtin, fn(u64) -> Builtin>,
        pub(super) queue: VecDeque<Value>,
        pub seen: Arc<Mutex<Vec<Value>>>,
        /// Rewrites each answer, to play a misbehaving agent.
        pub tamper: fn(Value) -> Option<Value>,
        /// Rewrites the handshake answer.
        pub handshake: fn(Value) -> Value,
    }

    impl Loopback {
        pub fn new() -> Loopback {
            Loopback {
                session: AgentSession::new("loopback", |seed| BuiltinKind::Weighted.build(seed)),
                queue: VecDeque::new(),
                seen: Arc::default(),
                tamper: Some,
                handshake: |v| v,
            }
        }
    }

    impl Channel for Loopback {
        fn send(&mut self, message: &Value) -> Result<(), Failure> {
            self.seen.lock().unwrap().push(message.clone());
            if let Some(mut answer) = self.session.handle(message) {
                if answer["type"] == "handshake" {
                    answer = (self.handshake)(answer);
                }
                self.queue.extend((self.tamper)(answer));
            }
            Ok(())
        }

        fn receive(&mut self, _limit: Duration) -> Result<Value, Failure> {
            self.queue
                .pop_front()
                .ok_or_else(|| Failure::referee("timeout", "no answer in time"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::loopback::Loopback;
    use super::*;
    use crate::board::benchmark_board;
    use crate::game::play;
    use crate::policy::{Builtin, BuiltinKind};

    fn table_of(mut make: impl FnMut() -> Loopback) -> [Player<Builtin>; N_PLAYERS] {
        std::array::from_fn(|_| Player::Remote(Box::new(Remote::connect(Box::new(make())))))
    }

    /// Referee and agent against each other through the whole protocol.
    #[test]
    fn four_agents_play_whole_games_without_a_failure() {
        for seed in 0..12 {
            let board = benchmark_board(seed);
            let mut players = table_of(Loopback::new);
            let record = play("g", seed, &board, &mut players, GameOptions::default());
            assert_eq!(record.failures, [], "seed {seed}");
            assert!(record.winner.is_some(), "seed {seed}");
        }
    }

    #[test]
    fn observers_get_steps_without_the_hidden_parts() {
        let board = benchmark_board(5);
        let watcher = Loopback {
            handshake: |mut h| {
                h["observe"] = json!(true);
                h
            },
            ..Loopback::new()
        };
        let seen = watcher.seen.clone();
        let mut players = table_of(Loopback::new);
        players[0] = Player::Remote(Box::new(Remote::connect(Box::new(watcher))));
        let record = play("g", 5, &board, &mut players, GameOptions::default());
        assert_eq!(record.failures, []);
        let seen = seen.lock().unwrap();
        let steps: Vec<&Value> = seen.iter().filter(|m| m["type"] == "step").collect();
        assert_eq!(steps.len(), record.moves as usize);
        for step in steps {
            let mine = step["seat"] == 0;
            if step["action"][0] == "buy_development" {
                assert_eq!(step["result"]["card"].is_null(), !mine);
            }
            if step["action"][0] == "roll" {
                assert_eq!(step["result"]["dice"].as_array().unwrap().len(), 2);
            }
            let victim = &step["action"][1]["victim"];
            if step["action"][0] == "move_robber" && !mine && !victim.is_null() && *victim != 0 {
                assert_eq!(step["result"]["stolen"], "unknown");
            }
        }
        assert_eq!(seen.last().unwrap()["type"], "after");
    }

    type Tamper = fn(Value) -> Option<Value>;
    type Rewrite = fn(Value) -> Value;

    fn one_bad_agent(bad: Loopback) -> GameRecord {
        let board = benchmark_board(2);
        let mut players = table_of(Loopback::new);
        players[1] = Player::Remote(Box::new(Remote::connect(Box::new(bad))));
        play("g", 2, &board, &mut players, GameOptions::default())
    }

    #[test]
    fn a_misbehaving_agent_ends_the_game_with_its_failure() {
        let cases: [(Tamper, &str); 4] = [
            (
                |mut v| {
                    if v["type"] == "decide" {
                        v["action"] = json!(["no_such_move"]);
                    }
                    Some(v)
                },
                "illegal",
            ),
            (|v| (v["type"] != "decide").then_some(v), "timeout"),
            (
                |mut v| {
                    if v["type"] == "decide" {
                        v["type"] = json!("chatter");
                    }
                    Some(v)
                },
                "malformed",
            ),
            (
                |v| {
                    Some(if v["type"] == "ready" {
                        json!({"type": "failure", "code": "unsupported", "message": "no"})
                    } else {
                        v
                    })
                },
                "unsupported",
            ),
        ];
        for (tamper, code) in cases {
            let record = one_bad_agent(Loopback {
                tamper,
                ..Loopback::new()
            });
            assert_eq!(record.failures.len(), 1, "{code}");
            assert_eq!(record.failures[0].seat, 1);
            assert_eq!(record.failures[0].code, code);
            assert_eq!(record.winner, None);
            assert!(!record.truncated());
        }
    }

    #[test]
    fn an_agent_the_referee_cannot_serve_is_refused() {
        let cases: [(Rewrite, &str); 3] = [
            (
                |mut h| {
                    h["needs"] = json!("world");
                    h
                },
                "unsupported",
            ),
            (
                |mut h| {
                    h["rulesets"] = json!(["catanatron"]);
                    h
                },
                "unsupported",
            ),
            (
                |mut h| {
                    h["version"] = json!(1);
                    h
                },
                "version",
            ),
        ];
        for (handshake, code) in cases {
            let record = one_bad_agent(Loopback {
                handshake,
                ..Loopback::new()
            });
            assert_eq!(record.failures[0].code, code);
            assert_eq!(record.moves, 0);
        }
    }

    #[test]
    fn a_lean_agent_gets_the_state_when_it_asks() {
        let board = benchmark_board(4);
        let lean = Loopback {
            handshake: |mut h| {
                h["observe"] = json!(true);
                h["lean"] = json!(true);
                h
            },
            // The session refuses a decision without a state; ask for it.
            tamper: |v| {
                Some(if v["message"] == "decide without state" {
                    json!({"type": "resync", "game_id": v["game_id"], "n": v["n"]})
                } else {
                    v
                })
            },
            ..Loopback::new()
        };
        let mut remote = Remote::connect(Box::new(lean));
        let table = Table::new(4, &board);
        remote
            .before("g", 0, 4, &table, GameOptions::default())
            .unwrap();
        let mut timing = SeatTiming::default();
        let actions = remote
            .decide(0, &table, GameOptions::default(), &mut timing)
            .unwrap();
        assert_eq!(actions[0].kind(), K_BUILD_SETTLEMENT);
        assert_eq!(remote.resyncs, 1);
    }

    #[test]
    fn an_agent_that_stops_reading_cannot_block_the_referee() {
        let mut channel = ProcessChannel::spawn("exec sleep 30").unwrap();
        // Far more than a pipe holds.
        let message = json!({"type": "step", "padding": "x".repeat(1 << 16)});
        for _ in 0..64 {
            channel.send(&message).unwrap();
        }
        let failure = channel.receive(Duration::from_millis(50)).unwrap_err();
        assert_eq!(failure.code, "timeout");
    }

    #[test]
    fn logging_of_any_bytes_is_skipped() {
        let command = r#"printf 'log \377\n{"a":1}\n'"#;
        let mut channel = ProcessChannel::spawn(command).unwrap();
        assert_eq!(channel.receive(Duration::from_secs(10)).unwrap()["a"], 1);
    }

    #[test]
    fn a_command_may_set_variables_and_chain() {
        for command in [
            r#"A=1 printenv A >/dev/null && echo '{"a":1}'"#,
            r#"cd / && exec echo '{"a":1}'"#,
        ] {
            let mut channel = ProcessChannel::spawn(command).unwrap();
            let message = channel.receive(Duration::from_secs(10)).unwrap();
            assert_eq!(message["a"], 1, "{command}");
        }
    }

    #[test]
    fn a_line_that_is_not_json_is_answered_with_a_failure() {
        let mut session = AgentSession::new("t", |seed| BuiltinKind::Random.build(seed));
        let input = b"not json\n\n{\"type\":\"handshake\",\"protocol\":\"osp\",\"version\":2}\n";
        let mut out = Vec::new();
        serve(&mut session, &input[..], &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0]["code"], "malformed");
        assert_eq!(lines[1]["type"], "handshake");
        assert_eq!(lines.len(), 2);
    }
}
