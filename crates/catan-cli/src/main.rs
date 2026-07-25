use std::process::ExitCode;

use catan_core::action::ACTION_SPACE;
use catan_core::board::Board;
use catan_core::legal::LegalActions;
use catan_core::state::{GameState, PlayerState};
use catan_core::topology::*;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("dump") => {
            cmd_dump(args.get(1).map(String::as_str));
            ExitCode::SUCCESS
        }
        Some("size") => {
            cmd_size();
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!(
                "usage: catan-cli <command>\n\n\
                 commands:\n  \
                 size                inspect state layout (the M0 gate)\n  \
                 dump topology       print the derived topology tables\n  \
                 dump ports          print port placement"
            );
            ExitCode::FAILURE
        }
    }
}

fn cmd_size() {
    println!("PlayerState   {:>4} bytes", size_of::<PlayerState>());
    println!(
        "GameState     {:>4} bytes (budget 320)",
        size_of::<GameState>()
    );
    println!("  align       {:>4}", align_of::<GameState>());
    println!("  cache lines {:>4}", size_of::<GameState>().div_ceil(64));
    println!("LegalActions  {:>4} bytes", size_of::<LegalActions>());
    println!("Action        {:>4} bytes", size_of::<catan_core::Action>());
    println!("action space  {ACTION_SPACE:>4}");
    println!(
        "topology      {:>4} bytes of static tables",
        size_of::<Tables>()
    );
}

fn cmd_dump(what: Option<&str>) {
    match what {
        Some("topology") | None => dump_topology(),
        Some("ports") => dump_ports(),
        Some(other) => eprintln!("unknown dump target: {other}"),
    }
}

fn dump_topology() {
    println!("hexes={N_HEXES} intersections={N_INTERSECTIONS} edges={N_EDGES}");
    println!("\nHEX_INTERSECTIONS: [u64; {N_HEXES}] = [");
    for (h, m) in HEX_INTERSECTIONS.iter().enumerate() {
        let (q, r) = HEX_COORDS[h];
        println!("    0x{m:016x}, // hex {h:2} at ({q:2},{r:2})");
    }
    println!("];");
    println!("\nEDGE_ENDS: [(u8, u8); {N_EDGES}] = [");
    for (e, (a, b)) in EDGE_ENDS.iter().enumerate() {
        println!("    ({a:2}, {b:2}), // {e:2}");
    }
    println!("];");
}

fn dump_ports() {
    let board = Board::standard();
    println!("PORT_EDGES / hexes / corners / kind:");
    for (i, &e) in PORT_EDGES.iter().enumerate() {
        let hexes: Vec<usize> = (0..N_HEXES)
            .filter(|&h| HEX_EDGES[h].contains(&e))
            .collect();
        let (a, b) = EDGE_ENDS[e as usize];
        let coords: Vec<(i8, i8)> = hexes.iter().map(|&h| HEX_COORDS[h]).collect();
        let kind = board.port_kind[i];
        let name = if kind == catan_core::board::GENERIC_PORT {
            "3:1".to_string()
        } else {
            format!("2:1 {}", catan_core::cards::RESOURCE_NAMES[kind as usize])
        };
        println!(
            "  port {i}: edge {e:2} corners ({a:2},{b:2}) hex {hexes:?} axial {coords:?}  {name}"
        );
    }
}
