//! `catan-core` ids to and from the protocol's SGN coordinates.
//!
//! A hex is axial `[q, r]`, pointy-top, `q` east and `r` south-east, which is
//! the frame `catan_core::topology::coords` already uses. An intersection is the
//! three hexes that meet there, sea included, sorted; a path is its two
//! intersections, sorted.

use std::sync::LazyLock;

use catan_core::Board;
use catan_core::board::{GENERIC_PORT, N_PORT_KINDS};
use catan_core::cards::*;
use catan_core::topology::coords::{CORNER_OFFSETS, hex_center};
use catan_core::topology::*;
use serde_json::{Value, json};

pub type Hex = (i8, i8);
pub type Intersection = [Hex; 3];
pub type Path = [Intersection; 2];

/// Card names in the protocol, indexed by `catan-core`'s resource ids.
pub const RESOURCE_NAMES: [&str; N_RESOURCES] = ["lumber", "brick", "wool", "grain", "ore"];
/// Development card names, indexed by `catan-core`'s card ids.
pub const DEV_NAMES: [&str; N_DEV_KINDS] = [
    "knight",
    "victory_point",
    "road_building",
    "year_of_plenty",
    "monopoly",
];
/// SGN tile codes by resource; the sixth is the desert.
const TILE_CODES: [&str; N_RESOURCES + 1] = ["FO", "H", "P", "F", "M", "D"];
/// SGN harbor codes by port kind; the sixth is the 3:1 harbor.
const HARBOR_CODES: [&str; N_PORT_KINDS] = ["HRL", "HRB", "HRW", "HRG", "HRO", "HR"];

const fn distance_from_centre(q: i8, r: i8) -> i8 {
    let a = q.abs();
    let b = r.abs();
    let c = (q + r).abs();
    let ab = if a > b { a } else { b };
    if ab > c { ab } else { c }
}

/// The land and the sea ring, sorted by `(q, r)`.
fn all_hexes() -> impl Iterator<Item = Hex> {
    (-3..=3i8)
        .flat_map(|q| (-3..=3i8).map(move |r| (q, r)))
        .filter(|&(q, r)| distance_from_centre(q, r) <= 3)
}

struct Geometry {
    intersections: [Intersection; N_INTERSECTIONS],
    paths: [Path; N_EDGES],
}

static GEOMETRY: LazyLock<Geometry> = LazyLock::new(|| {
    let intersections = std::array::from_fn(|v| {
        let mut touching = all_hexes().filter(|&(q, r)| {
            let (x, y) = hex_center(q, r);
            CORNER_OFFSETS
                .iter()
                .any(|&(dx, dy)| (x + dx, y + dy) == VERTEX_COORDS[v])
        });
        let three = std::array::from_fn(|_| touching.next().expect("three hexes per corner"));
        assert!(touching.next().is_none(), "a corner touches three hexes");
        three
    });
    let paths = std::array::from_fn(|e| {
        let (a, b) = EDGE_ENDS[e];
        let mut ends: Path = [intersections[a as usize], intersections[b as usize]];
        ends.sort();
        ends
    });
    Geometry {
        intersections,
        paths,
    }
});

pub fn hex(h: u8) -> Value {
    let (q, r) = HEX_COORDS[h as usize];
    json!([q, r])
}

pub fn intersection(v: u8) -> Value {
    json!(
        GEOMETRY.intersections[v as usize]
            .iter()
            .map(|&(q, r)| [q, r])
            .collect::<Vec<_>>()
    )
}

pub fn path(e: u8) -> Value {
    let ends: Vec<Vec<[i8; 2]>> = GEOMETRY.paths[e as usize]
        .iter()
        .map(|i| i.iter().map(|&(q, r)| [q, r]).collect())
        .collect();
    json!(ends)
}

fn read_hex(v: &Value) -> Option<Hex> {
    let pair = v.as_array()?;
    if pair.len() != 2 {
        return None;
    }
    let q = i8::try_from(pair[0].as_i64()?).ok()?;
    let r = i8::try_from(pair[1].as_i64()?).ok()?;
    Some((q, r))
}

fn read_triple(v: &Value) -> Option<Intersection> {
    let hexes = v.as_array()?;
    if hexes.len() != 3 {
        return None;
    }
    let mut out = [
        read_hex(&hexes[0])?,
        read_hex(&hexes[1])?,
        read_hex(&hexes[2])?,
    ];
    out.sort_unstable();
    Some(out)
}

/// The land hex at these coordinates.
pub fn hex_id(v: &Value) -> Option<u8> {
    let at = read_hex(v)?;
    HEX_COORDS.iter().position(|&c| c == at).map(|h| h as u8)
}

/// The intersection these three hexes name, in any order.
pub fn intersection_id(v: &Value) -> Option<u8> {
    let at = read_triple(v)?;
    let found = GEOMETRY.intersections.iter().position(|&i| i == at);
    found.map(|i| i as u8)
}

/// The path between these two intersections, in any order.
pub fn path_id(v: &Value) -> Option<u8> {
    let ends = v.as_array()?;
    if ends.len() != 2 {
        return None;
    }
    let mut at = [read_triple(&ends[0])?, read_triple(&ends[1])?];
    at.sort();
    let found = GEOMETRY.paths.iter().position(|&p| p == at);
    found.map(|e| e as u8)
}

/// A card set `{name: count}`, zero counts left out.
pub fn card_set(counts: &[u8; N_RESOURCES]) -> Value {
    Value::Object(
        RESOURCE_NAMES
            .iter()
            .zip(counts)
            .filter(|&(_, &n)| n > 0)
            .map(|(name, &n)| ((*name).to_string(), json!(n)))
            .collect(),
    )
}

pub fn resource_id(v: &Value) -> Option<u8> {
    let name = v.as_str()?;
    RESOURCE_NAMES
        .iter()
        .position(|&n| n == name)
        .map(|r| r as u8)
}

/// The counts of a card set; `None` for an unknown card or a non-count.
pub fn read_card_set(v: &Value) -> Option<[u8; N_RESOURCES]> {
    let mut counts = [0u8; N_RESOURCES];
    for (name, n) in v.as_object()? {
        let r = RESOURCE_NAMES.iter().position(|&known| known == name)?;
        counts[r] = u8::try_from(n.as_u64()?).ok()?;
    }
    Some(counts)
}

/// The `board` of a `before` message, for an arena board (see [`crate::board`]).
pub fn board_json(board: &Board) -> Value {
    let tiles: Vec<Value> = all_hexes()
        .map(
            |(q, r)| match HEX_COORDS.iter().position(|&c| c == (q, r)) {
                Some(h) => {
                    let number = board.hex_number[h];
                    json!({
                        "tile": [q, r],
                        "tCode": TILE_CODES[board.hex_resource[h] as usize],
                        "rNumber": (number != 0).then_some(number),
                    })
                }
                None => json!({"tile": [q, r], "tCode": "S", "rNumber": null}),
            },
        )
        .collect();
    let harbors: Vec<Value> = (0..N_PORTS)
        .map(|i| {
            json!({
                "path": path(board.port_edges[i]),
                "hCode": HARBOR_CODES[board.port_kind[i] as usize],
            })
        })
        .collect();
    json!({"tiles": tiles, "harbors": harbors, "robber": hex(board.desert)})
}

/// Build a `Board` from another referee's `board`. Its nine harbors may be on
/// any coastal paths and listed in any order.
pub fn read_board(v: &Value) -> Result<Board, String> {
    let tiles = v["tiles"].as_array().ok_or("board without tiles")?;
    let mut resources = [None; N_HEXES];
    let mut numbers = [0u8; N_HEXES];
    for tile in tiles {
        let code = tile["tCode"].as_str().ok_or("tile without tCode")?;
        if code == "S" {
            continue;
        }
        let h = hex_id(&tile["tile"]).ok_or("land tile off the classic board")? as usize;
        let resource = TILE_CODES
            .iter()
            .position(|&c| c == code)
            .ok_or_else(|| format!("unknown tile code {code:?}"))? as u8;
        resources[h] = Some(resource);
        if resource != DESERT {
            numbers[h] = tile["rNumber"]
                .as_u64()
                .filter(|&n| (2..=12).contains(&n) && n != 7)
                .ok_or("land tile without a valid number")? as u8;
        }
    }
    let mut hex_resource = [DESERT; N_HEXES];
    for (slot, resource) in hex_resource.iter_mut().zip(resources) {
        *slot = resource.ok_or("a land hex is missing")?;
    }
    // `Board::new` panics on these; a referee's board must not be able to.
    if hex_resource.iter().filter(|&&r| r == DESERT).count() != 1 {
        return Err("only boards with exactly one desert are supported".into());
    }
    if (2..=12).any(|n| numbers.iter().filter(|&&x| x == n).count() > 3) {
        return Err("a number token on more than three hexes is not supported".into());
    }

    let listed = v["harbors"].as_array().ok_or("board without harbors")?;
    let mut harbors = Vec::with_capacity(N_PORTS);
    for harbor in listed {
        let edge = path_id(&harbor["path"]).ok_or("harbor off the classic board")?;
        let spot = COASTLINE
            .iter()
            .position(|&c| c == edge)
            .ok_or("harbor away from the coast")?;
        let kind = harbor["hCode"]
            .as_str()
            .and_then(|code| HARBOR_CODES.iter().position(|&c| c == code))
            .ok_or("unknown harbor code")?;
        harbors.push((spot, edge, kind as u8));
    }
    if harbors.len() != N_PORTS {
        return Err("only boards with nine harbors are supported".into());
    }
    // `Board` keeps its harbors in coastline order.
    harbors.sort_unstable();
    let mut board = Board::new(hex_resource, numbers, [GENERIC_PORT; N_PORTS]);
    board.port_masks = [0; N_PORT_KINDS];
    for (i, &(_, edge, kind)) in harbors.iter().enumerate() {
        board.port_edges[i] = edge;
        board.port_kind[i] = kind;
        board.port_masks[kind as usize] |= EDGE_END_MASK[edge as usize];
    }
    Ok(board)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::benchmark_board;

    #[test]
    fn every_intersection_and_path_round_trips() {
        let mut seen = std::collections::HashSet::new();
        for v in 0..N_INTERSECTIONS as u8 {
            assert_eq!(intersection_id(&intersection(v)), Some(v));
            assert!(seen.insert(intersection(v).to_string()));
        }
        for e in 0..N_EDGES as u8 {
            assert_eq!(path_id(&path(e)), Some(e));
        }
        for h in 0..N_HEXES as u8 {
            assert_eq!(hex_id(&hex(h)), Some(h));
        }
    }

    #[test]
    fn coordinates_follow_the_protocols_frame() {
        // The protocol's own example intersection: north-east of the centre.
        let example = json!([[1, -1], [0, 0], [0, -1]]);
        let v = intersection_id(&example).expect("a real corner") as usize;
        let (x, y) = VERTEX_COORDS[v];
        assert_eq!((x, y), (0, 2), "the north corner of the centre hex");
        // `q` grows to the east, `r` to the south-east.
        assert_eq!(hex_center(1, 0), (2, 0));
        assert_eq!(hex_center(0, 1), (1, -3));
    }

    #[test]
    fn unordered_keys_are_accepted_and_nonsense_is_not() {
        let sorted = intersection(0);
        let mut reversed = sorted.as_array().unwrap().clone();
        reversed.reverse();
        assert_eq!(intersection_id(&json!(reversed)), Some(0));
        for bad in [
            json!(null),
            json!([[0, 0], [1, 0]]),
            json!([[0, 0], [1, 0], [9, 9]]),
            json!([[999, 0], [1, 0], [0, 1]]),
        ] {
            assert_eq!(intersection_id(&bad), None, "{bad}");
        }
    }

    #[test]
    fn a_board_survives_the_trip() {
        for seed in 0..40 {
            let board = benchmark_board(seed);
            let back = read_board(&board_json(&board)).unwrap();
            assert_eq!(back, board);
        }
    }

    #[test]
    fn the_order_harbors_are_listed_in_does_not_matter() {
        let board = benchmark_board(3);
        let mut listed = board_json(&board);
        listed["harbors"].as_array_mut().unwrap().reverse();
        assert_eq!(read_board(&listed).unwrap(), board);
    }

    #[test]
    fn a_board_the_engine_cannot_hold_is_refused() {
        let mut board = board_json(&benchmark_board(1));
        for tile in board["tiles"].as_array_mut().unwrap() {
            if tile["tCode"] == "D" {
                tile["tCode"] = json!("F");
                tile["rNumber"] = json!(5);
            }
        }
        assert!(read_board(&board).is_err());
        assert!(read_board(&json!({})).is_err());
    }
}
