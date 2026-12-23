//! Protocol moves and `catan-core` actions.
//!
//! One protocol move is one or more engine actions. As referee, the arena lists
//! every legal move with the actions it stands for ([`legal_moves`]). As agent,
//! it offers a policy only the actions that lead to a move the referee listed
//! ([`choose`]), so a rule the two engines read differently cannot make it
//! answer with an illegal move.

use catan_core::action::*;
use catan_core::cards::*;
use catan_core::legal::{LegalActions, flag_of};
use catan_core::policy::Policy;
use catan_core::rules::{self, frontier, robber};
use catan_core::{Action, Board, GameState, Phase};
use serde_json::{Value, json};

use super::sgn;

/// The protocol's form of the move made of `actions`.
pub fn encode(actions: &[Action]) -> Value {
    let first = actions[0];
    let counts = |kind: u8| {
        let mut counts = [0u8; N_RESOURCES];
        for a in actions.iter().filter(|a| a.kind() == kind) {
            counts[a.arg() as usize] += 1;
        }
        counts
    };
    match first.kind() {
        K_BUILD_SETTLEMENT => json!(["build_settlement", sgn::intersection(first.arg())]),
        K_BUILD_CITY => json!(["build_city", sgn::intersection(first.arg())]),
        K_BUILD_ROAD => json!(["build_road", sgn::path(first.arg())]),
        K_ROLL => json!(["roll"]),
        K_END_TURN => json!(["end_turn"]),
        K_BUY_DEV => json!(["buy_development"]),
        K_PLAY_KNIGHT => json!(["play_knight"]),
        K_PLAY_ROAD_BUILDING => json!(["play_road_building"]),
        K_PLAY_YEAR_OF_PLENTY => {
            let mut cards: Vec<&str> = actions[1..]
                .iter()
                .filter(|a| a.kind() == K_CHOOSE_RESOURCE)
                .map(|a| sgn::RESOURCE_NAMES[a.arg() as usize])
                .collect();
            cards.sort_unstable();
            json!(["play_year_of_plenty", cards])
        }
        K_PLAY_MONOPOLY => json!([
            "play_monopoly",
            sgn::RESOURCE_NAMES[actions[1].arg() as usize]
        ]),
        K_MOVE_ROBBER => {
            let victim = actions.get(1).map(|a| a.arg());
            json!(["move_robber", {"hex": sgn::hex(first.arg()), "victim": victim}])
        }
        K_DISCARD => json!(["discard", sgn::card_set(&counts(K_DISCARD))]),
        K_MARITIME_TRADE => {
            let (rate, give, get) = first.trade_triple();
            let mut given = [0u8; N_RESOURCES];
            let mut got = [0u8; N_RESOURCES];
            given[give as usize] = rate;
            got[get as usize] = 1;
            json!(["bank_trade", {"give": sgn::card_set(&given), "get": sgn::card_set(&got)}])
        }
        kind => unreachable!("action kind {kind} does not start a protocol move"),
    }
}

/// Every move the current seat may make, with the actions that play it.
///
/// Called only between moves, so `Steal`, `Monopoly` and `YearOfPlenty*` never
/// show up here.
pub fn legal_moves(s: &GameState) -> Vec<(Value, Vec<Action>)> {
    let la = rules::generate(s);
    let p = s.current as usize;
    let mut moves: Vec<Vec<Action>> = Vec::new();

    if s.phase == Phase::Discard {
        discards(
            &s.players[p].hand,
            s.discard_owed,
            &mut Vec::new(),
            0,
            &mut moves,
        );
    } else {
        for action in la.to_vec() {
            match action.kind() {
                K_PLAY_ROAD_BUILDING => {
                    // The ruleset says `road_building: forced`: the card needs a
                    // road left and a place for it.
                    if s.players[p].roads_left() > 0 && frontier::road_frontier(s, p) != 0 {
                        moves.push(vec![action]);
                    }
                }
                K_PLAY_YEAR_OF_PLENTY => year_of_plenty(s, action, &mut moves),
                K_PLAY_MONOPOLY => {
                    for r in 0..N_RESOURCES as u8 {
                        moves.push(vec![action, Action::new(K_CHOOSE_RESOURCE, r)]);
                    }
                }
                K_MOVE_ROBBER => {
                    let mut after = *s;
                    after.robber = action.arg();
                    let targets = robber::steal_targets(&after);
                    if targets == 0 {
                        moves.push(vec![action]);
                    }
                    for victim in (0..4u8).filter(|v| targets & (1 << v) != 0) {
                        moves.push(vec![action, Action::new(K_STEAL_FROM, victim)]);
                    }
                }
                K_SKIP => {}
                _ => moves.push(vec![action]),
            }
        }
    }

    moves.into_iter().map(|m| (encode(&m), m)).collect()
}

/// Every way to give up `owed` cards of `hand`, as runs of discard actions.
fn discards(
    hand: &[u8; N_RESOURCES],
    owed: u8,
    taken: &mut Vec<Action>,
    r: usize,
    out: &mut Vec<Vec<Action>>,
) {
    if owed == 0 {
        out.push(taken.clone());
        return;
    }
    if r == N_RESOURCES {
        return;
    }
    let most = hand[r].min(owed);
    let start = taken.len();
    for n in 0..=most {
        discards(hand, owed - n, taken, r + 1, out);
        taken.push(Action::new(K_DISCARD, r as u8));
    }
    taken.truncate(start);
}

fn year_of_plenty(s: &GameState, card: Action, moves: &mut Vec<Vec<Action>>) {
    let choose = |r: usize| Action::new(K_CHOOSE_RESOURCE, r as u8);
    let total: u32 = s.bank.iter().map(|&n| n as u32).sum();
    for a in 0..N_RESOURCES {
        if s.bank[a] == 0 {
            continue;
        }
        if total == 1 {
            // One card in the bank: the second pick is the engine's skip.
            moves.push(vec![card, choose(a), Action::new(K_SKIP, 0)]);
            continue;
        }
        for b in a..N_RESOURCES {
            if s.bank[b] > u8::from(a == b) {
                moves.push(vec![card, choose(a), choose(b)]);
            }
        }
    }
}

/// A referee's move, as the engine actions that would play it: `head` in order,
/// then the actions of `bag` in any order.
struct Candidate {
    index: usize,
    steps: Steps,
}

struct Steps {
    head: Vec<Action>,
    bag: Picks,
}

/// Actions and how many times each.
type Picks = Vec<(Action, u8)>;

fn decode(mv: &Value) -> Option<Steps> {
    let kind = mv.get(0)?.as_str()?;
    let value = &mv[1];
    let steps = |head, bag| Some(Steps { head, bag });
    let single = |a: Action| steps(vec![a], Vec::new());
    let picks = |k: u8, counts: [u8; N_RESOURCES]| -> Picks {
        (0..N_RESOURCES)
            .filter(|&r| counts[r] > 0)
            .map(|r| (Action::new(k, r as u8), counts[r]))
            .collect()
    };
    match kind {
        "build_settlement" => single(Action::new(
            K_BUILD_SETTLEMENT,
            sgn::intersection_id(value)?,
        )),
        "build_city" => single(Action::new(K_BUILD_CITY, sgn::intersection_id(value)?)),
        "build_road" => single(Action::new(K_BUILD_ROAD, sgn::path_id(value)?)),
        "roll" => single(Action::new(K_ROLL, 0)),
        "end_turn" => single(Action::new(K_END_TURN, 0)),
        "buy_development" => single(Action::new(K_BUY_DEV, 0)),
        "play_knight" => single(Action::new(K_PLAY_KNIGHT, 0)),
        "play_road_building" => single(Action::new(K_PLAY_ROAD_BUILDING, 0)),
        "play_monopoly" => steps(
            vec![
                Action::new(K_PLAY_MONOPOLY, 0),
                Action::new(K_CHOOSE_RESOURCE, sgn::resource_id(value)?),
            ],
            Vec::new(),
        ),
        "play_year_of_plenty" => {
            let mut counts = [0u8; N_RESOURCES];
            for card in value.as_array()? {
                let r = sgn::resource_id(card)? as usize;
                counts[r] = counts[r].checked_add(1)?;
            }
            steps(
                vec![Action::new(K_PLAY_YEAR_OF_PLENTY, 0)],
                picks(K_CHOOSE_RESOURCE, counts),
            )
        }
        "move_robber" => {
            let mut head = vec![Action::new(K_MOVE_ROBBER, sgn::hex_id(&value["hex"])?)];
            if !value["victim"].is_null() {
                let victim = value["victim"].as_u64().filter(|&v| v < 4)?;
                head.push(Action::new(K_STEAL_FROM, victim as u8));
            }
            steps(head, Vec::new())
        }
        "discard" => steps(Vec::new(), picks(K_DISCARD, sgn::read_card_set(value)?)),
        "bank_trade" => {
            let give = sgn::read_card_set(&value["give"])?;
            let get = sgn::read_card_set(&value["get"])?;
            let only = |set: [u8; N_RESOURCES]| {
                let mut held = (0..N_RESOURCES).filter(|&r| set[r] > 0);
                let r = held.next()?;
                held.next().is_none().then_some((r as u8, set[r]))
            };
            let (given, rate) = only(give)?;
            let (got, one) = only(get)?;
            if !TRADE_RATES.contains(&rate) || one != 1 || given == got {
                return None;
            }
            single(Action::trade(rate, given, got))
        }
        _ => None,
    }
}

impl Candidate {
    /// The actions this move can continue with at `depth`.
    fn next<'a>(
        &'a self,
        depth: usize,
        taken: &'a [(Action, u8)],
    ) -> impl Iterator<Item = Action> + 'a {
        let Steps { head: first, bag } = &self.steps;
        let head = first.get(depth).copied();
        let bag = bag.iter().filter_map(move |&(a, n)| {
            let used = taken.iter().find(|t| t.0 == a).map_or(0, |t| t.1);
            (depth >= first.len() && used < n).then_some(a)
        });
        head.into_iter().chain(bag)
    }
}

fn set_of(actions: &[Action]) -> LegalActions {
    let mut la = LegalActions::EMPTY;
    for &a in actions {
        match a.kind() {
            K_BUILD_SETTLEMENT => la.settlements |= 1 << a.arg(),
            K_BUILD_CITY => la.cities |= 1 << a.arg(),
            K_BUILD_ROAD => la.roads |= 1 << a.arg(),
            K_MOVE_ROBBER => la.robber_hex |= 1 << a.arg(),
            K_MARITIME_TRADE => la.bank_trades |= 1 << a.arg(),
            _ => la.flags |= 1 << flag_of(a).expect("every other kind is a flag"),
        }
    }
    la
}

/// Move the policy's copy of the state on to the next pick of the same move.
///
/// Written by hand rather than with `rules::apply`, which panics on a state that
/// does not match the action, and this state was rebuilt from a referee's view.
fn advance(s: &mut GameState, a: Action) {
    let p = s.current as usize;
    let r = a.arg() as usize;
    match a.kind() {
        K_MOVE_ROBBER => {
            s.robber = a.arg();
            s.phase = Phase::Steal;
        }
        K_PLAY_YEAR_OF_PLENTY => s.phase = Phase::YearOfPlenty1,
        K_PLAY_MONOPOLY => s.phase = Phase::Monopoly,
        K_CHOOSE_RESOURCE if s.phase == Phase::YearOfPlenty1 => {
            s.players[p].hand[r] = s.players[p].hand[r].saturating_add(1);
            s.bank[r] = s.bank[r].saturating_sub(1);
            s.phase = Phase::YearOfPlenty2;
        }
        K_DISCARD => {
            s.players[p].hand[r] = s.players[p].hand[r].saturating_sub(1);
            s.bank[r] = s.bank[r].saturating_add(1);
            s.discard_owed = s.discard_owed.saturating_sub(1);
        }
        _ => {}
    }
}

/// Let `policy` pick one of the referee's `legal` moves, one engine action at a
/// time. Returns its index, or `None` if `legal` is empty.
///
/// A move the engine does not model (trading between players) is never chosen
/// over one it does; on an offer alone the answer is to decline or withdraw.
pub fn choose<P: Policy>(
    policy: &mut P,
    state: &GameState,
    board: &Board,
    legal: &[Value],
) -> Option<usize> {
    let mut remaining: Vec<Candidate> = legal
        .iter()
        .enumerate()
        .filter_map(|(index, mv)| {
            let steps = decode(mv)?;
            Some(Candidate { index, steps })
        })
        .collect();
    if remaining.is_empty() {
        let decline = [json!(["respond", {"accept": false}]), json!(["cancel"])];
        let found = legal.iter().position(|mv| decline.contains(mv));
        return found.or((!legal.is_empty()).then_some(0));
    }

    let mut state = *state;
    let mut taken: Vec<(Action, u8)> = Vec::new();
    let mut depth = 0;
    loop {
        let mut options: Vec<Action> = remaining
            .iter()
            .flat_map(|c| c.next(depth, &taken))
            .collect();
        options.sort_unstable();
        options.dedup();
        if options.is_empty() {
            break;
        }
        let la = set_of(&options);
        let n = la.count();
        let k = if n == 1 {
            0
        } else {
            policy.choose(&state, board, &la, n)
        };
        let picked = la.select(k);
        remaining.retain(|c| c.next(depth, &taken).any(|a| a == picked));
        advance(&mut state, picked);
        match taken.iter_mut().find(|t| t.0 == picked) {
            Some(t) => t.1 += 1,
            None => taken.push((picked, 1)),
        }
        depth += 1;
    }
    remaining.first().map(|c| c.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;
    use crate::game::Table;
    use crate::policy::{BuiltinKind, WeightedRandom};

    /// Walk real games: every listed move is made of legal actions, its encoding
    /// is unique, and the agent side decodes it back to the same move.
    #[test]
    fn listed_moves_are_legal_unique_and_decodable() {
        let mut seen_kinds = std::collections::BTreeSet::new();
        for seed in 0..40 {
            let board = benchmark_board(seed);
            let mut table = Table::new(seed, &board);
            let mut policy = if seed % 2 == 0 {
                BuiltinKind::Random.build(seed)
            } else {
                BuiltinKind::Weighted.build(seed)
            };
            let mut picker = WeightedRandom::new(seed);
            for _ in 0..1500 {
                if table.state.phase == Phase::GameOver {
                    break;
                }
                let moves = legal_moves(&table.state);
                if moves.is_empty() {
                    let la = rules::generate(&table.state);
                    assert_eq!(la.select(0).kind(), K_SKIP);
                    table.apply(la.select(0));
                    continue;
                }
                let encoded: Vec<Value> = moves.iter().map(|m| m.0.clone()).collect();
                let distinct: std::collections::HashSet<String> =
                    encoded.iter().map(Value::to_string).collect();
                assert_eq!(distinct.len(), moves.len(), "two moves look alike");
                for (mv, actions) in &moves {
                    seen_kinds.insert(mv[0].as_str().unwrap().to_string());
                    let mut sim = table.clone();
                    for &a in actions {
                        let legal = rules::generate(&sim.state);
                        assert!(legal.contains(a), "{mv}: {a:?} in {:?}", sim.state.phase);
                        sim.apply(a);
                    }
                }
                let at = choose(&mut picker, &table.state, &board, &encoded).unwrap();
                assert!(at < moves.len());
                // Move the game on with the engine's own policy.
                let la = rules::generate(&table.state);
                let k = policy.choose(&table.state, &board, &la, la.count());
                table.apply(la.select(k));
                while matches!(
                    table.state.phase,
                    Phase::Steal | Phase::Monopoly | Phase::YearOfPlenty1 | Phase::YearOfPlenty2
                ) {
                    let la = rules::generate(&table.state);
                    table.apply(la.select(0));
                }
            }
        }
        for kind in [
            "bank_trade",
            "build_city",
            "buy_development",
            "discard",
            "move_robber",
            "play_knight",
            "play_monopoly",
            "play_road_building",
            "play_year_of_plenty",
        ] {
            assert!(seen_kinds.contains(kind), "{kind} never came up");
        }
    }

    #[test]
    fn discards_list_every_set_once() {
        let mut out = Vec::new();
        discards(&[2, 1, 0, 3, 0], 3, &mut Vec::new(), 0, &mut out);
        let sets: std::collections::BTreeSet<Vec<u8>> = out
            .iter()
            .map(|m| m.iter().map(|a| a.arg()).collect())
            .collect();
        assert_eq!(sets.len(), out.len());
        // Lumber 0..=2, brick 0..=1, grain the rest up to 3: six ways.
        assert_eq!(sets.len(), 6);
        assert!(out.iter().all(|m| m.len() == 3));
    }

    #[test]
    fn an_offer_is_declined() {
        let board = benchmark_board(1);
        let state = GameState::new(1, &board);
        let legal = [
            json!(["respond", {"accept": true}]),
            json!(["respond", {"accept": false}]),
        ];
        let mut policy = WeightedRandom::new(1);
        assert_eq!(choose(&mut policy, &state, &board, &legal), Some(1));
        assert_eq!(choose(&mut policy, &state, &board, &[]), None);
    }
}
