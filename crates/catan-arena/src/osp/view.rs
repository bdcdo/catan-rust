//! The protocol's state view, written from a `GameState` and read back into one.
//!
//! What a seat is shown comes out of its [`PlayerView`], the engine's one rule
//! about who sees what. Reading back leaves the hidden cards as placeholders:
//! the policy is handed a view again, which shows no more of them than how many
//! there are.

use catan_core::cards::*;
use catan_core::state::{N_PLAYERS, SETUP_TURNS, flags};
use catan_core::{Board, GameState, Phase, PlayerView};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::sgn;
use crate::game::Table;

fn bits(mut mask: u128) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        (mask != 0).then(|| {
            let i = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            i
        })
    })
}

fn prompt(phase: Phase) -> &'static str {
    match phase {
        Phase::SetupSettlement => "setup_settlement",
        Phase::SetupRoad => "setup_road",
        Phase::Roll => "roll",
        Phase::Discard => "discard",
        Phase::MoveRobber => "move_robber",
        Phase::RoadBuilding1 | Phase::RoadBuilding2 => "road_building",
        // Mid-move phases: a step's state is taken between moves, and a finished
        // game's prompt is left open by the protocol.
        _ => "main",
    }
}

/// `{name: count}`, zero counts included.
fn named(names: &[&str], counts: &[u8]) -> serde_json::Map<String, Value> {
    let pairs = names.iter().zip(counts);
    pairs
        .map(|(name, &n)| ((*name).to_string(), json!(n)))
        .collect()
}

/// The state as `seat` sees it, or in full when `seat` is `None` (`truth`).
pub fn encode(table: &Table, seat: Option<u8>) -> Value {
    let s = &table.state;
    // The public part reads the same from any chair.
    let seen = PlayerView::new(s, seat.unwrap_or(0));
    let players: Vec<Value> = (0..N_PLAYERS as u8)
        .map(|p| {
            let public = seen.public(p);
            // A seat's cards are only ever read through its own view.
            let own = seat
                .is_none_or(|me| me == p)
                .then(|| PlayerView::new(s, p));
            json!({
                "seat": p,
                "public_vp": public.public_vps,
                "vp": own.map(|v| v.vps()),
                "hand_size": public.hand_size,
                "development_size": public.dev_count,
                "played": {
                    "knight": public.devs_played[KNIGHT as usize],
                    "road_building": public.devs_played[ROAD_BUILDING as usize],
                    "year_of_plenty": public.devs_played[YEAR_OF_PLENTY as usize],
                    "monopoly": public.devs_played[MONOPOLY as usize],
                },
                "longest_road": public.longest_road,
                "has_longest_road": seen.longest_road_holder() == p,
                "has_largest_army": seen.largest_army() == p,
                "pieces_left": {
                    "roads": public.roads_left(),
                    "settlements": public.settlements_left(),
                    "cities": public.cities_left(),
                },
                "hand": own.map(|v| named(&sgn::RESOURCE_NAMES, &v.hand())),
                "development": own.map(|v| named(&sgn::DEV_NAMES, &v.devs())),
            })
        })
        .collect();

    let mut settlements = Vec::new();
    let mut cities = Vec::new();
    let mut roads = Vec::new();
    for p in 0..N_PLAYERS as u8 {
        let ps = seen.public(p);
        for v in bits(ps.settlements as u128) {
            settlements.push(json!([p, sgn::intersection(v)]));
        }
        for v in bits(ps.cities as u128) {
            cities.push(json!([p, sgn::intersection(v)]));
        }
        for e in bits(ps.roads) {
            roads.push(json!([p, sgn::path(e)]));
        }
    }

    let mut bank = named(&sgn::RESOURCE_NAMES, &seen.bank());
    bank.insert("development".into(), json!(seen.dev_deck_size()));

    let roads_left = seen.public(seen.current()).roads_left();
    let free_roads = match seen.phase() {
        Phase::RoadBuilding1 => roads_left.min(2),
        Phase::RoadBuilding2 => roads_left.min(1),
        _ => 0,
    };

    json!({
        "prompt": prompt(seen.phase()),
        "current": seen.current(),
        "on_turn": seen.owner(),
        "turn": table.turns(),
        "dice": table.roll.map(|(a, b)| [a, b]),
        "free_roads": free_roads,
        "robber": sgn::hex(seen.robber()),
        "buildings": {"settlements": settlements, "cities": cities, "roads": roads},
        "bank": bank,
        "players": players,
        "offer": null,
    })
}

/// The first 16 hex digits of the SHA-256 of the state's canonical JSON.
///
/// `serde_json` keeps object keys sorted and writes no whitespace, which is the
/// canonical form the protocol asks for.
pub fn hash(state: &Value) -> String {
    let digest = Sha256::digest(state.to_string().as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn count(v: &Value, what: &str) -> Result<u8, String> {
    v.as_u64()
        .and_then(|n| u8::try_from(n).ok())
        .ok_or_else(|| format!("state: {what} is not a small count"))
}

fn seat_of(v: &Value) -> Result<usize, String> {
    v.as_u64()
        .filter(|&p| p < N_PLAYERS as u64)
        .map(|p| p as usize)
        .ok_or_else(|| "state: not a seat".into())
}

/// A `GameState` that says what `view` says, plus how many cards the current
/// seat owes to the discard (taken from `legal`, which lists whole discards).
///
/// A hidden hand is all wood, hidden development cards and the deck all knights,
/// each as many as `view` reports.
pub fn decode(view: &Value, board: &Board, legal: &[Value]) -> Result<GameState, String> {
    let mut s = GameState::new(0, board);
    let players = view["players"]
        .as_array()
        .filter(|p| p.len() == N_PLAYERS)
        .ok_or("state: four players expected")?;

    for (what, key) in [("settlements", 0), ("cities", 1), ("roads", 2)] {
        let pieces = view["buildings"][what]
            .as_array()
            .ok_or("state: buildings missing")?;
        for piece in pieces {
            let p = seat_of(&piece[0])?;
            let at = match key {
                2 => sgn::path_id(&piece[1]),
                _ => sgn::intersection_id(&piece[1]),
            }
            .ok_or("state: piece off the board")?;
            let ps = &mut s.players[p];
            match key {
                0 => ps.settlements |= 1 << at,
                1 => ps.cities |= 1 << at,
                _ => {
                    ps.roads |= 1 << at;
                    ps.road_ends |= catan_core::topology::EDGE_END_MASK[at as usize];
                }
            }
        }
    }
    (s.occupied, s.blocked) = s.recompute_occupancy();

    for (r, held) in s.bank.iter_mut().enumerate() {
        *held = count(&view["bank"][sgn::RESOURCE_NAMES[r]], "bank")?;
    }
    let deck = view["bank"]["development"].as_u64().unwrap_or(0);
    s.dev_deck = [0; N_DEV_KINDS];
    s.dev_deck[KNIGHT as usize] = deck.min(u64::from(u8::MAX)) as u8;

    for (p, player) in players.iter().enumerate() {
        let ps = &mut s.players[p];
        let played = |name: &str| player["played"][name].as_u64().unwrap_or(0).min(25) as u8;
        ps.devs_played[KNIGHT as usize] = played("knight");
        ps.devs_played[ROAD_BUILDING as usize] = played("road_building");
        ps.devs_played[YEAR_OF_PLENTY as usize] = played("year_of_plenty");
        ps.devs_played[MONOPOLY as usize] = played("monopoly");
        ps.knights = ps.devs_played[KNIGHT as usize];
        ps.longest_road = count(&player["longest_road"], "longest_road")?;
        ps.vps = count(&player["public_vp"], "public_vp")?;
        if player["has_longest_road"] == true {
            s.longest_road_holder = p as u8;
        }
        if player["has_largest_army"] == true {
            s.largest_army = p as u8;
        }
        for (kind, &mask) in board.port_masks.iter().enumerate() {
            if mask & ps.buildings() != 0 {
                ps.ports |= 1 << kind;
            }
        }

        if player["hand"].is_object() {
            for r in 0..N_RESOURCES {
                ps.hand[r] = count(&player["hand"][sgn::RESOURCE_NAMES[r]], "hand")?;
            }
        } else {
            ps.hand[WOOD as usize] = count(&player["hand_size"], "hand_size")?;
        }
        if player["development"].is_object() {
            for k in 0..N_DEV_KINDS {
                ps.devs[k] = count(&player["development"][sgn::DEV_NAMES[k]], "development")?;
            }
            if let Ok(vp) = count(&player["vp"], "vp") {
                ps.vps = vp;
            }
        } else {
            ps.devs[KNIGHT as usize] = count(&player["development_size"], "development_size")?;
        }
    }

    s.robber = sgn::hex_id(&view["robber"]).ok_or("state: robber off the board")?;
    s.current = seat_of(&view["current"])? as u8;
    let on_turn = seat_of(&view["on_turn"])? as u16;
    let settled: u16 = s
        .players
        .iter()
        .map(|p| p.buildings().count_ones() as u16)
        .sum();
    let (phase, turn) = match view["prompt"].as_str().ok_or("state: no prompt")? {
        "setup_settlement" => (Phase::SetupSettlement, settled.min(SETUP_TURNS - 1)),
        "setup_road" => (
            Phase::SetupRoad,
            settled.saturating_sub(1).min(SETUP_TURNS - 1),
        ),
        other => {
            let phase = match other {
                "roll" => Phase::Roll,
                "discard" => Phase::Discard,
                "move_robber" => Phase::MoveRobber,
                "road_building" if view["free_roads"].as_u64() == Some(1) => Phase::RoadBuilding2,
                "road_building" => Phase::RoadBuilding1,
                _ => Phase::Main,
            };
            // Only the owner of the turn can be recovered exactly, which is all
            // the engine derives from `turn` after the setup.
            let rounds = (view["turn"].as_u64().unwrap_or(0).min(10_000) / 4) as u16;
            (phase, SETUP_TURNS + 4 * rounds + on_turn)
        }
    };
    s.phase = phase;
    s.turn = turn;
    if !view["dice"].is_null() {
        s.turn_flags = flags::ROLLED;
    }
    if s.phase == Phase::Discard {
        s.discard_owed = legal
            .first()
            .and_then(|mv| sgn::read_card_set(&mv[1]))
            .map_or(0, |set| set.iter().sum());
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;
    use crate::policy::BuiltinKind;
    use catan_core::policy::Policy;
    use catan_obs::{BeliefTracker, ObserverView};

    #[test]
    fn a_view_reads_back_to_everything_the_seat_knows() {
        for seed in 0..20 {
            let board = benchmark_board(seed);
            let mut table = Table::new(seed, &board);
            let mut policy = BuiltinKind::Weighted.build(seed);
            while table.state.phase != Phase::GameOver && table.turns() < 200 {
                let s = table.state;
                let me = s.current;
                let between_moves = !matches!(
                    s.phase,
                    Phase::Steal | Phase::Monopoly | Phase::YearOfPlenty1 | Phase::YearOfPlenty2
                );
                if between_moves {
                    let view = encode(&table, Some(me));
                    let legal: Vec<Value> = super::super::moves::legal_moves(&s)
                        .into_iter()
                        .map(|m| m.0)
                        .collect();
                    let r = decode(&view, &board, &legal).unwrap();
                    assert_eq!(r.phase, s.phase);
                    assert_eq!(r.current, s.current);
                    assert_eq!(r.owner(), s.owner());
                    assert_eq!(r.robber, s.robber);
                    assert_eq!(r.bank, s.bank);
                    assert_eq!((r.occupied, r.blocked), (s.occupied, s.blocked));
                    assert_eq!(r.largest_army, s.largest_army);
                    assert_eq!(r.longest_road_holder, s.longest_road_holder);
                    assert_eq!(r.discard_owed, s.discard_owed);
                    for p in 0..N_PLAYERS {
                        let (a, b) = (&r.players[p], &s.players[p]);
                        assert_eq!(a.roads, b.roads);
                        assert_eq!(a.road_ends, b.road_ends);
                        assert_eq!(a.settlements, b.settlements);
                        assert_eq!(a.cities, b.cities);
                        assert_eq!(a.ports, b.ports);
                        assert_eq!(a.knights, b.knights);
                        assert_eq!(a.hand_size(), b.hand_size());
                        assert_eq!(a.dev_count(), b.dev_count());
                        if p == me as usize {
                            assert_eq!(a.hand, b.hand);
                            assert_eq!(a.devs, b.devs);
                            assert_eq!(a.vps, b.vps);
                        }
                    }
                    let deck = |g: &GameState| g.dev_deck.iter().map(|&n| n as u32).sum::<u32>();
                    assert_eq!(deck(&r), deck(&s));
                }
                let la = catan_core::rules::generate(&s);
                let k = policy.choose(PlayerView::new(&s, s.current), &board, &la, la.count());
                table.apply(la.select(k));
            }
        }
    }

    #[test]
    fn a_view_hides_what_the_seat_may_not_see() {
        let board = benchmark_board(1);
        let mut table = Table::new(1, &board);
        table.state.players[2].hand = [3, 0, 0, 0, 0];
        table.state.players[2].devs[VICTORY_POINT as usize] = 1;
        table.state.players[2].vps = 1;
        let view = encode(&table, Some(0));
        let other = &view["players"][2];
        assert!(other["hand"].is_null());
        assert!(other["development"].is_null());
        assert!(other["vp"].is_null());
        assert_eq!(other["public_vp"], 0);
        assert_eq!(other["hand_size"], 3);
        let full = encode(&table, None);
        assert_eq!(full["players"][2]["hand"]["lumber"], 3);
        assert_eq!(full["players"][2]["vp"], 1);
    }

    /// The gate of issue #20 for external agents with `needs: view`: deal again
    /// everything the seat cannot see, dice included, and not a byte moves.
    #[test]
    fn a_view_does_not_change_with_what_the_seat_cannot_see() {
        let (mut positions, mut changed, mut rng) = (0, 0, 20);
        for seed in 0..12 {
            let board = benchmark_board(seed);
            let mut table = Table::new(seed, &board);
            let mut policy = BuiltinKind::Weighted.build(seed);
            let mut actions = 0u32;
            while table.state.phase != Phase::GameOver && table.turns() < 200 {
                let s = table.state;
                if actions.is_multiple_of(11) {
                    let me = (actions / 11 % 4) as u8;
                    let seen = ObserverView::of(&s, me);
                    let mut other = table.clone();
                    other.state =
                        BeliefTracker::from_view(&seen).determinize(&seen, &board, &mut rng);
                    assert_eq!(
                        encode(&table, Some(me)),
                        encode(&other, Some(me)),
                        "seed {seed}, action {actions}"
                    );
                    positions += 1;
                    changed += u32::from(encode(&table, None) != encode(&other, None));
                }
                let la = catan_core::rules::generate(&s);
                let k = policy.choose(PlayerView::new(&s, s.current), &board, &la, la.count());
                table.apply(la.select(k));
                actions += 1;
            }
        }
        assert!(
            changed > positions / 3,
            "only {changed} of {positions} positions were actually reshuffled"
        );
    }

    #[test]
    fn the_hash_is_of_sorted_compact_json() {
        let a: Value = serde_json::from_str(r#"{ "b": 1, "a": [true, null] }"#).unwrap();
        assert_eq!(a.to_string(), r#"{"a":[true,null],"b":1}"#);
        // SHA-256 of that string, first 16 hex digits.
        assert_eq!(hash(&a).len(), 16);
        let b: Value = serde_json::from_str(r#"{"a":[true,null],"b":1}"#).unwrap();
        assert_eq!(hash(&a), hash(&b));
    }
}
