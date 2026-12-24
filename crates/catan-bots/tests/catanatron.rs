// SPDX-License-Identifier: GPL-3.0-or-later
// Reimplements parts of Catanatron (https://github.com/bcollazo/catanatron).

//! Agreement with Catanatron on positions it played (#7, #9).
//!
//! `catanatron/dump.py` writes what Catanatron sees, offers and chooses; each
//! position is rebuilt here as a `GameState`. A slice of a dump is committed;
//! point `CATANATRON_CORPUS` at a full one to run the whole gate:
//!
//! ```sh
//! CATANATRON_CORPUS=corpus.jsonl cargo test --release -p catan-bots \
//!     --test catanatron -- --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};

use catan_bots::chance::{candidates, is_continuation};
use catan_bots::eval::{Features, extract, score};
use catan_bots::search::ExpectiAlphaBetaBot;
use catan_bots::{Search, ValueWeights};
use catan_core::action::*;
use catan_core::board::GENERIC_PORT;
use catan_core::cards::*;
use catan_core::rules::{self, longest_road, production, victory};
use catan_core::state::{NO_HOLDER, flags};
use catan_core::topology::coords::{CORNER_OFFSETS, hex_center};
use catan_core::topology::*;
use catan_core::{Action, Board, GameState, N_PLAYERS, Phase};
use catan_obs::ObserverView;
use serde_json::Value;

const FIXTURE: &str = include_str!("catanatron/positions.jsonl");

/// One of Catanatron's actions, as the sequence of ours that makes it up.
type Play = Vec<Action>;

struct Position {
    board: Board,
    state: GameState,
    /// Their actions, in their order.
    actions: Vec<Play>,
    roads: Roads,
}

/// What Catanatron keeps to award the longest road. It depends on the order
/// things were built in, so it cannot be read off a position.
#[derive(Clone, Copy)]
struct Roads {
    /// Their running length per seat.
    lengths: [u8; N_PLAYERS],
    /// The intersections their searches for a longest path start from.
    starts: [u64; N_PLAYERS],
}

fn u(v: &Value) -> u8 {
    u8::try_from(
        v.as_u64()
            .unwrap_or_else(|| panic!("not a small count: {v}")),
    )
    .unwrap()
}

fn five(v: &Value) -> [u8; 5] {
    std::array::from_fn(|i| u(&v[i]))
}

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("an array")
}

fn hex_at(q: &Value, r: &Value) -> usize {
    let at = (q.as_i64().unwrap() as i8, r.as_i64().unwrap() as i8);
    T.hex_coords
        .iter()
        .position(|&c| c == at)
        .expect("a board hex")
}

/// Rebuild the layout and the position. Their cube `(x, y, z)` is our axial
/// `(x, z)`, and both list a hex's corners clockwise from the north.
fn parse(line: &Value) -> Position {
    let mut hex_resource = [DESERT; N_HEXES];
    let mut hex_number = [0u8; N_HEXES];
    let mut vertex: HashMap<u64, usize> = HashMap::new();
    let resource = |v: &Value| {
        let name = v.as_str()?.to_lowercase();
        Some(RESOURCE_NAMES.iter().position(|&r| r == name).unwrap() as u8)
    };
    for tile in list(&line["tiles"]) {
        let h = hex_at(&tile[0], &tile[1]);
        hex_resource[h] = resource(&tile[2]).unwrap_or(DESERT);
        hex_number[h] = tile[3].as_u64().unwrap_or(0) as u8;
        let (q, r) = T.hex_coords[h];
        let (cx, cy) = hex_center(q, r);
        for (node, (dx, dy)) in list(&tile[4]).iter().zip(CORNER_OFFSETS) {
            let v = T
                .vertex_coords
                .iter()
                .position(|&c| c == (cx + dx, cy + dy))
                .expect("a corner of the hex");
            let known = *vertex.entry(node.as_u64().unwrap()).or_insert(v);
            assert_eq!(known, v, "their node {node} is two of our corners");
        }
    }
    let v = |node: &Value| vertex[&node.as_u64().unwrap()];
    let edge = |a: &Value, b: &Value| {
        let (a, b) = (v(a) as u8, v(b) as u8);
        EDGE_ENDS
            .iter()
            .position(|&e| e == (a.min(b), a.max(b)))
            .expect("an edge between their nodes")
    };

    // Their harbors sit on the classic edges, as ours do, so only the kinds
    // come from the dump.
    let harbors = Board::standard().port_edges;
    let mut kinds = [None; N_PORTS];
    for port in list(&line["ports"]) {
        let e = edge(&port[1], &port[2]);
        let slot = harbors
            .iter()
            .position(|&h| usize::from(h) == e)
            .expect("a classic harbor");
        kinds[slot] = Some(resource(&port[0]).unwrap_or(GENERIC_PORT));
    }
    let kinds = kinds.map(|k| k.expect("a port on every harbor"));
    let board = Board::new(hex_resource, hex_number, kinds);

    let mut s = GameState::new(0, &board);
    for b in list(&line["buildings"]) {
        let p = &mut s.players[u(&b[1]) as usize];
        let bit = 1u64 << v(&b[0]);
        if b[2].as_bool().unwrap() {
            p.cities |= bit;
        } else {
            p.settlements |= bit;
        }
    }
    for road in list(&line["roads"]) {
        let p = &mut s.players[u(&road[2]) as usize];
        let e = edge(&road[0], &road[1]);
        p.roads |= 1 << e;
        p.road_ends |= EDGE_END_MASK[e];
    }

    let players = list(&line["players"]);
    let owner = u(&line["owner"]) as usize;
    for (p, theirs) in players.iter().enumerate() {
        let ps = &mut s.players[p];
        ps.hand = five(&theirs["hand"]);
        ps.devs = five(&theirs["devs"]);
        ps.devs_played = five(&theirs["played"]);
        ps.knights = ps.devs_played[KNIGHT as usize];
        ps.longest_road = u(&theirs["longest_road"]);
        for (kind, &mask) in board.port_masks.iter().enumerate() {
            if ps.buildings() & mask != 0 {
                ps.ports |= 1 << kind;
            }
        }
        if theirs["has_army"].as_bool().unwrap() {
            s.largest_army = p as u8;
        }
        if theirs["has_road"].as_bool().unwrap() {
            s.longest_road_holder = p as u8;
        }
    }
    (s.occupied, s.blocked) = s.recompute_occupancy();
    s.robber = hex_at(&line["robber"][0], &line["robber"][1]) as u8;
    s.bank = five(&line["bank"]);
    s.dev_deck = five(&line["deck"]);
    for (k, old) in list(&players[owner]["owned_at_start"]).iter().enumerate() {
        if k != VICTORY_POINT as usize && !old.as_bool().unwrap() {
            s.bought_this_turn[k] = s.players[owner].devs[k];
        }
    }
    if players[owner]["has_rolled"].as_bool().unwrap() {
        s.turn_flags |= flags::ROLLED;
    }
    if players[owner]["played_dev"].as_bool().unwrap() {
        s.turn_flags |= flags::DEV_PLAYED;
    }

    s.current = u(&line["current"]);
    let settlements: u32 = s.players.iter().map(|p| p.settlements.count_ones()).sum();
    s.turn = 8 + 4 + owner as u16;
    s.phase = match line["prompt"].as_str().unwrap() {
        "BUILD_INITIAL_SETTLEMENT" => {
            s.turn = settlements as u16;
            Phase::SetupSettlement
        }
        "BUILD_INITIAL_ROAD" => {
            s.turn = settlements as u16 - 1;
            Phase::SetupRoad
        }
        "MOVE_ROBBER" => Phase::MoveRobber,
        "DISCARD" => {
            s.discard_owed = u(&line["discard"][s.current as usize]);
            Phase::Discard
        }
        "PLAY_TURN" if line["road_building"].as_bool().unwrap() => {
            if u(&line["free_roads"]) == 2 {
                Phase::RoadBuilding1
            } else {
                Phase::RoadBuilding2
            }
        }
        "PLAY_TURN" if s.turn_flags & flags::ROLLED != 0 => Phase::Main,
        "PLAY_TURN" => Phase::Roll,
        other => panic!("unexpected prompt {other}"),
    };
    assert_eq!(s.owner() as usize, owner, "turn owner");
    for p in 0..N_PLAYERS {
        s.players[p].vps = s.recompute_vps(p);
    }

    let actions = list(&line["actions"])
        .iter()
        .map(|a| {
            let arg = |i: usize| u(&a[i]);
            let one = |kind, arg| vec![Action::new(kind, arg)];
            match a[0].as_str().unwrap() {
                "ROLL" => one(K_ROLL, 0),
                "END" => one(K_END_TURN, 0),
                "BUY" => one(K_BUY_DEV, 0),
                "KNIGHT" => one(K_PLAY_KNIGHT, 0),
                "ROAD_BUILDING" => one(K_PLAY_ROAD_BUILDING, 0),
                "SETTLE" => one(K_BUILD_SETTLEMENT, v(&a[1]) as u8),
                "CITY" => one(K_BUILD_CITY, v(&a[1]) as u8),
                "ROAD" => one(K_BUILD_ROAD, edge(&a[1], &a[2]) as u8),
                "DISCARD" => one(K_DISCARD, arg(1)),
                "TRADE" => vec![Action::trade(arg(1), arg(2), arg(3))],
                "MONOPOLY" => vec![
                    Action::new(K_PLAY_MONOPOLY, 0),
                    Action::new(K_CHOOSE_RESOURCE, arg(1)),
                ],
                "YOP" => std::iter::once(Action::new(K_PLAY_YEAR_OF_PLENTY, 0))
                    .chain(
                        list(a)[1..]
                            .iter()
                            .map(|r| Action::new(K_CHOOSE_RESOURCE, u(r))),
                    )
                    .collect(),
                "ROBBER" => {
                    let hex = hex_at(&a[1], &a[2]) as u8;
                    let mut play = one(K_MOVE_ROBBER, hex);
                    if !a[3].is_null() {
                        play.push(Action::new(K_STEAL_FROM, arg(3)));
                    }
                    play
                }
                other => panic!("unexpected action {other}"),
            }
        })
        .collect();

    Position {
        board,
        state: s,
        actions,
        roads: Roads {
            lengths: std::array::from_fn(|p| u(&line["road_lengths"][p])),
            starts: std::array::from_fn(|p| {
                list(&line["road_nodes"][p])
                    .iter()
                    .fold(0, |mask, node| mask | 1 << v(node))
            }),
        },
    }
}

/// Every play available, with continuations expanded.
fn plays(s: &GameState, board: &Board) -> Vec<Play> {
    let mut out = Vec::new();
    for a in candidates(s, &rules::generate(s)) {
        let mut next = *s;
        rules::apply(&mut next, board, a);
        if is_continuation(next.phase) {
            for mut rest in plays(&next, board) {
                rest.insert(0, a);
                out.push(rest);
            }
        } else {
            out.push(vec![a]);
        }
    }
    out
}

/// The same play written one way: a second pick that had to be skipped is
/// dropped, and the two picks of Year of Plenty are in no order.
fn canonical(play: &[Action]) -> Play {
    let mut out: Play = play
        .iter()
        .copied()
        .filter(|a| a.kind() != K_SKIP)
        .collect();
    if out[0].kind() == K_PLAY_YEAR_OF_PLENTY {
        out[1..].sort_by_key(|a| a.arg());
    }
    out
}

/// Play it out, or `None` if some step of it is not legal here.
fn apply(s: &GameState, board: &Board, play: &[Action]) -> Option<GameState> {
    let mut next = *s;
    for &a in play {
        if !candidates(&next, &rules::generate(&next)).contains(&a) {
            return None;
        }
        rules::apply(&mut next, board, a);
    }
    // A pick the bank cannot fill.
    while next.phase == Phase::YearOfPlenty2 && rules::generate(&next).count() == 1 {
        let only = rules::generate(&next).select(0);
        if only.kind() != K_SKIP {
            break;
        }
        rules::apply(&mut next, board, only);
    }
    Some(next)
}

fn features(s: &GameState, board: &Board, seat: usize) -> Features {
    extract(&ObserverView::of(s, seat as u8), board, seat)
}

fn value(s: &GameState, board: &Board, seat: usize) -> f64 {
    score(&features(s, board, seat), &ValueWeights::CATANATRON)
}

/// Equal up to the order two sums were taken in.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(1.0)
}

/// Catanatron's `longest_acyclic_path`: it never steps onto a rival's
/// building, so a road segment that ends at one is left out unless the path
/// starts there. By the rules it counts, which is what `catan-core` does.
fn their_length(s: &GameState, p: usize, starts: u64) -> u8 {
    fn walk(v: usize, used: u128, roads: u128, rivals: u64) -> u8 {
        let mut best = used.count_ones() as u8;
        let mut edges = INTERSECTION_EDGE_MASK[v] & roads & !used;
        while edges != 0 {
            let e = edges.trailing_zeros() as usize;
            edges &= edges - 1;
            let (a, b) = EDGE_ENDS[e];
            let u = usize::from(if usize::from(a) == v { b } else { a });
            if rivals >> u & 1 == 0 {
                best = best.max(walk(u, used | 1 << e, roads, rivals));
            }
        }
        best
    }
    let rivals = s.occupied & !s.players[p].buildings();
    let roads = s.players[p].roads;
    (0..N_INTERSECTIONS)
        .filter(|&v| starts >> v & 1 != 0)
        .map(|v| walk(v, 0, roads, rivals))
        .max()
        .unwrap_or(0)
}

/// Catanatron pays nobody a resource the bank cannot pay in full. The rules,
/// and `catan-core`, still pay a player who is the only one owed it.
fn their_shortage(before: &GameState, after: &mut GameState, board: &Board, roll: u8) {
    for r in 0..N_RESOURCES {
        let owed: u32 = (0..N_HEXES)
            .filter(|&h| {
                usize::from(board.hex_resource[h]) == r
                    && board.hex_number[h] == roll
                    && h != usize::from(before.robber)
            })
            .flat_map(|h| {
                before.players.iter().map(move |p| {
                    (HEX_INTERSECTIONS[h] & p.settlements).count_ones()
                        + 2 * (HEX_INTERSECTIONS[h] & p.cities).count_ones()
                })
            })
            .sum();
        if owed > u32::from(before.bank[r]) {
            after.bank[r] = before.bank[r];
            for (now, was) in after.players.iter_mut().zip(&before.players) {
                now.hand[r] = was.hand[r];
            }
        }
    }
}

/// Catanatron's tree over our engine: their chance model, their discard order,
/// and a window reopened at chance nodes. It sees the whole state, as theirs
/// does; this is a correctness instrument and not a player.
#[derive(Clone, Copy)]
struct Node {
    s: GameState,
    /// Cards each seat still has to discard.
    owed: [u8; N_PLAYERS],
    roads: Roads,
}

impl Node {
    fn plays(&self, board: &Board) -> Vec<Play> {
        let s = &self.s;
        let mut out = plays(s, board);
        // They offer Road Building only with a road left and somewhere to put
        // it.
        let me = s.current as usize;
        if s.players[me].roads_left() == 0 || rules::frontier::road_frontier(s, me) == 0 {
            out.retain(|p| p[0].kind() != K_PLAY_ROAD_BUILDING);
        }
        out
    }

    /// A play with no chance in it.
    fn play_out(&self, board: &Board, play: &[Action]) -> Option<Node> {
        let mut n = *self;
        n.s = apply(&self.s, board, play)?;
        if matches!(play[0].kind(), K_BUILD_ROAD | K_BUILD_SETTLEMENT) {
            n.their_road_award(&self.s, play[0]);
        }
        Some(n)
    }

    /// Redo the longest road after a road or settlement the way Catanatron
    /// does, over whatever the engine made of it.
    fn their_road_award(&mut self, before: &GameState, play: Action) {
        let me = before.current as usize;
        let at = usize::from(play.arg());
        let Roads { lengths, starts } = &mut self.roads;
        let mut holder = before.longest_road_holder;
        if play.kind() == K_BUILD_ROAD {
            let (a, b) = EDGE_ENDS[at];
            let rivals = self.s.occupied & !self.s.players[me].buildings();
            starts[me] |= (1u64 << a | 1 << b) & !rivals;
            lengths[me] = lengths[me].max(their_length(&self.s, me, starts[me]));
            if lengths[me] >= MIN_LONGEST_ROAD
                && (holder == NO_HOLDER || lengths[me] > lengths[holder as usize])
            {
                holder = me as u8;
            }
        } else {
            starts[me] |= 1 << at;
            let mut cut = false;
            for p in (0..N_PLAYERS).filter(|&p| p != me) {
                match (INTERSECTION_EDGE_MASK[at] & self.s.players[p].roads).count_ones() {
                    1 => starts[p] &= !(1 << at),
                    2 => {
                        cut = true;
                        lengths[p] = their_length(&self.s, p, starts[p]);
                    }
                    _ => {}
                }
            }
            if cut {
                // Whoever is longest takes it, however short.
                holder = (0..N_PLAYERS)
                    .rev()
                    .max_by_key(|&p| lengths[p])
                    .expect("four seats") as u8;
            }
        }
        // Their setup builds leave the players' copy of the lengths, which is
        // what the features read, as it was.
        let setup = matches!(before.phase, Phase::SetupSettlement | Phase::SetupRoad);
        for (p, &length) in lengths.iter().enumerate() {
            self.s.players[p].longest_road = if setup {
                before.players[p].longest_road
            } else {
                length
            };
        }
        self.s.longest_road_holder = holder;
        victory::refresh(&mut self.s);
    }

    fn children(&self, board: &Board, play: &[Action]) -> Vec<(f64, Node)> {
        let one = |n: Node| vec![(1.0, n)];
        let s = &self.s;
        let me = s.current as usize;
        match play[0].kind() {
            K_ROLL => (2u8..=12)
                .map(|roll| {
                    let mut n = *self;
                    n.s.turn_flags |= flags::ROLLED;
                    if roll == 7 {
                        n.owed = std::array::from_fn(|p| {
                            let held = n.s.players[p].hand_size() as u8;
                            if u32::from(held) > HAND_LIMIT {
                                held / 2
                            } else {
                                0
                            }
                        });
                        n.next_discarder(0);
                    } else {
                        production::distribute(&mut n.s, board, roll);
                        their_shortage(&self.s, &mut n.s, board, roll);
                        n.s.phase = Phase::Main;
                    }
                    let ways = 6 - roll.abs_diff(7);
                    ((0..ways).fold(0.0, |p, _| p + 1.0 / 36.0), n)
                })
                .collect(),
            K_DISCARD => {
                let r = play[0].arg() as usize;
                let mut n = *self;
                n.s.players[me].hand[r] -= 1;
                n.s.bank[r] += 1;
                n.owed[me] -= 1;
                if n.owed[me] == 0 {
                    n.next_discarder(me + 1);
                } else {
                    n.s.discard_owed = n.owed[me];
                }
                one(n)
            }
            K_BUY_DEV => {
                let pool: [u32; N_DEV_KINDS] = std::array::from_fn(|k| {
                    let held: u32 = (0..N_PLAYERS)
                        .filter(|&p| p != me)
                        .map(|p| u32::from(s.players[p].devs[k]))
                        .sum();
                    held + u32::from(s.dev_deck[k])
                });
                let total: u32 = pool.iter().sum();
                (0..N_DEV_KINDS)
                    .filter(|&k| pool[k] > 0)
                    .map(|k| {
                        let mut n = *self;
                        // A card that is only in a rival's hand cannot be
                        // drawn, and they leave the position as it was.
                        if n.s.dev_deck[k] > 0 {
                            n.s.players[me].pay(COST_DEV);
                            for (stock, back) in n.s.bank.iter_mut().zip(COST_DEV) {
                                *stock += back;
                            }
                            n.s.dev_deck[k] -= 1;
                            n.s.players[me].devs[k] += 1;
                            n.s.bought_this_turn[k] += 1;
                            victory::refresh(&mut n.s);
                        }
                        (f64::from(pool[k]) / f64::from(total), n)
                    })
                    .collect()
            }
            K_MOVE_ROBBER if play.len() == 2 => {
                let victim = play[1].arg() as usize;
                (0..N_RESOURCES)
                    .map(|r| {
                        let mut n = *self;
                        if n.s.players[victim].hand[r] > 0 {
                            rules::apply(&mut n.s, board, play[0]);
                            n.s.players[victim].hand[r] -= 1;
                            n.s.players[me].hand[r] += 1;
                            n.s.phase = if n.s.turn_flags & flags::ROLLED != 0 {
                                Phase::Main
                            } else {
                                Phase::Roll
                            };
                        }
                        (1.0 / 5.0, n)
                    })
                    .collect()
            }
            _ => one(self
                .play_out(board, play)
                .expect("a play from this position")),
        }
    }

    /// Theirs go in seat order from the first seat, not from the turn owner.
    fn next_discarder(&mut self, from: usize) {
        match (from..N_PLAYERS).find(|&p| self.owed[p] > 0) {
            Some(p) => {
                self.s.phase = Phase::Discard;
                self.s.current = p as u8;
                self.s.discard_owed = self.owed[p];
            }
            None => {
                self.s.phase = Phase::MoveRobber;
                self.s.current = self.s.owner();
                self.s.discard_owed = 0;
            }
        }
    }

    /// The expected value of one play, searched `depth - 1` further.
    fn edge(
        &self,
        board: &Board,
        me: usize,
        play: &[Action],
        depth: u32,
        alpha: f64,
        beta: f64,
    ) -> f64 {
        let children = self.children(board, play);
        let (alpha, beta) = if children.len() == 1 {
            (alpha, beta)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        children.iter().fold(0.0, |sum, (p, child)| {
            sum + p * child.search(board, me, depth - 1, alpha, beta)
        })
    }

    fn search(&self, board: &Board, me: usize, depth: u32, mut alpha: f64, mut beta: f64) -> f64 {
        // Any seat on ten ends their game.
        let over = (0..N_PLAYERS).any(|p| self.s.recompute_vps(p) >= WINNING_VPS);
        if depth == 0 || over {
            return value(&self.s, board, me);
        }
        let maximizing = self.s.current as usize == me;
        let mut best = if maximizing {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        for play in self.plays(board) {
            let v = self.edge(board, me, &play, depth, alpha, beta);
            if maximizing {
                best = best.max(v);
                alpha = alpha.max(best);
            } else {
                best = best.min(v);
                beta = beta.min(best);
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }
}

#[derive(Default)]
struct Tally {
    /// What was compared, and how many times it differed.
    checks: BTreeMap<&'static str, (u64, u64)>,
    /// The first position each check failed on.
    first: BTreeMap<&'static str, String>,
}

impl Tally {
    fn check(&mut self, name: &'static str, ok: bool, detail: impl FnOnce() -> String) {
        let (total, bad) = self.checks.entry(name).or_default();
        *total += 1;
        if !ok {
            *bad += 1;
            self.first.entry(name).or_insert_with(detail);
        }
    }
}

fn compare(i: usize, line: &Value, tally: &mut Tally) {
    let Position {
        board,
        state: s,
        actions,
        roads,
    } = parse(line);
    let me = s.current as usize;

    for p in 0..N_PLAYERS {
        let theirs = &line["players"][p];
        tally.check(
            "state: victory points",
            s.players[p].vps == u(&theirs["vps"]),
            || format!("position {i} seat {p}"),
        );
        let mut t = s;
        longest_road::recompute(&mut t, p);
        let (cached, ruled) = (s.players[p].longest_road, t.players[p].longest_road);
        tally.check(
            "theirs: a player with roads has a length on record",
            cached > 0 || ruled == 0,
            || format!("position {i} seat {p}"),
        );
        if cached > 0 {
            tally.check(
                "theirs: the recorded road length is the rules' length",
                cached == ruled,
                || format!("position {i} seat {p}: theirs {cached}, rules {ruled}"),
            );
        }

        let f = features(&s, &board, p);
        let g = &line["features"][p];
        for (name, ours) in [
            ("public_vps", f.public_vps),
            ("production", f.production),
            ("enemy_production", f.enemy_production),
            ("reachable_production_0", f.reachable_production_0),
            ("reachable_production_1", f.reachable_production_1),
            ("hand_synergy", f.hand_synergy),
            ("buildable_nodes", f.buildable_nodes),
            ("num_tiles", f.num_tiles),
            ("num_in_hand", f.num_in_hand),
            ("longest_road", f.longest_road),
            ("hand_devs", f.hand_devs),
            ("army_size", f.army_size),
        ] {
            let theirs = g[name].as_f64().expect("a feature");
            tally.check(name, (ours - theirs).abs() < 1e-12, || {
                format!("position {i} seat {p}: ours {ours} theirs {theirs}")
            });
        }
        let (ours, theirs) = (value(&s, &board, p), line["values"][p].as_f64().unwrap());
        tally.check("value", close(ours, theirs), || {
            format!("position {i} seat {p}: ours {ours} theirs {theirs}")
        });
    }

    let node = Node {
        s,
        owed: std::array::from_fn(|p| u(&line["discard"][p])),
        roads,
    };
    // Road Building that could place nothing is dropped by `Node::plays`, as
    // they drop it.
    let offered = node.plays(&board);
    tally.check(
        "theirs: Road Building is offered even when it can place nothing",
        offered.len() == plays(&s, &board).len(),
        || format!("position {i}"),
    );
    let ours: BTreeSet<Play> = offered.iter().map(|p| canonical(p)).collect();
    let theirs: BTreeSet<Play> = actions.iter().map(|p| canonical(p)).collect();
    let only_ours: Vec<_> = ours.difference(&theirs).collect();
    let only_theirs: Vec<_> = theirs.difference(&ours).collect();
    tally.check(
        "legal actions",
        only_ours.is_empty() && only_theirs.is_empty(),
        || {
            format!(
                "position {i} {:?}: only ours {only_ours:?}, only theirs {only_theirs:?}",
                s.phase
            )
        },
    );

    for (play, theirs) in actions.iter().zip(list(&line["after"])) {
        let Some(theirs) = theirs.as_f64() else {
            continue;
        };
        // Their discard order differs, so go through the tree's transition.
        let next = if play[0].kind() == K_DISCARD {
            Some(node.children(&board, play)[0].1)
        } else {
            node.play_out(&board, play)
        };
        let ours = next.map(|n| value(&n.s, &board, me));
        tally.check(
            "value after an action",
            ours.is_some_and(|v| close(v, theirs)),
            || format!("position {i} {play:?}: ours {ours:?} theirs {theirs}"),
        );
    }

    // Depth 2 from the root, taking their first action of the highest value.
    let mut best = (f64::NEG_INFINITY, 0);
    for (k, play) in actions.iter().enumerate() {
        if apply(&s, &board, &play[..1]).is_none() {
            return;
        }
        let v = node.edge(&board, me, play, 2, best.0, f64::INFINITY);
        if v > best.0 {
            best = (v, k);
        }
    }
    // The bot that ships, which sees only what the seat sees and has its own
    // chance model, against the same answer.
    let la = rules::generate(&s);
    if la.count() > 1 {
        let view = ObserverView::of(&s, s.current);
        let k = ExpectiAlphaBetaBot::new(i as u64).decide(&view, &board, &la);
        tally.check(
            "bot: alpha-beta starts the same play",
            la.select(k) == actions[best.1][0],
            || {
                format!(
                    "position {i}: {:?}, not {:?}",
                    la.select(k),
                    actions[best.1]
                )
            },
        );
    }
    let search = &line["search"];
    let theirs = search["best"].as_f64().unwrap();
    tally.check("search: best value", close(best.0, theirs), || {
        format!("position {i}: ours {} theirs {theirs}", best.0)
    });
    for (name, field) in [
        ("search: same move", "choice"),
        (
            "theirs: unsound alpha-beta picks the same move",
            "catanatron",
        ),
    ] {
        let k = search[field].as_u64().unwrap() as usize;
        tally.check(name, k == best.1, || {
            let their_value =
                node.edge(&board, me, &actions[k], 2, f64::NEG_INFINITY, f64::INFINITY);
            format!(
                "position {i}: ours {:?} = {}, theirs {:?} = {their_value}",
                actions[best.1], best.0, actions[k]
            )
        });
    }
}

#[test]
fn catanatron_sees_the_same_game() {
    let corpus = match std::env::var_os("CATANATRON_CORPUS") {
        Some(path) => std::fs::read_to_string(path).expect("the corpus"),
        None => FIXTURE.to_string(),
    };
    let mut tally = Tally::default();
    for (i, line) in corpus.lines().enumerate() {
        compare(
            i,
            &serde_json::from_str(line).expect("a position"),
            &mut tally,
        );
    }

    println!("| check | compared | differed |\n|---|---:|---:|");
    for (name, (total, bad)) in &tally.checks {
        println!("| {name} | {total} | {bad} |");
    }
    for (name, detail) in &tally.first {
        println!("{name}: first at {detail}");
    }
    let differed: Vec<_> = tally
        .checks
        .iter()
        // Measured and not required: where Catanatron departs from the rules,
        // its own alpha-beta, whose pruning inside chance nodes can change the
        // answer, and our bot, which knows less than the reference does.
        .filter(|(name, (_, bad))| {
            *bad > 0 && !name.starts_with("theirs: ") && !name.starts_with("bot: ")
        })
        .collect();
    assert!(
        differed.is_empty(),
        "disagreement with Catanatron: {differed:?}"
    );
    // Four in five at least: it agrees on more than that, and a search that
    // maximised for the wrong seat would not come close.
    let (total, bad) = tally.checks["bot: alpha-beta starts the same play"];
    assert!(
        bad * 5 < total,
        "the alpha-beta bot differs on {bad} of {total}"
    );
}
