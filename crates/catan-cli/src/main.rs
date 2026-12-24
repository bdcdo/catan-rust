use std::process::ExitCode;

use catan_core::action::ACTION_SPACE;
use catan_core::board::Board;
use catan_core::legal::LegalActions;
use catan_core::policy::RandomPolicy;
use catan_core::sim;
use catan_core::state::{GameState, PHASE_NAMES, PlayerState};
use catan_core::topology::*;

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let ports = match take_ports(&mut args) {
        Ok(ports) => ports,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    match args.first().map(String::as_str) {
        Some("dump") => {
            cmd_dump(args.get(1).map(String::as_str), ports);
            ExitCode::SUCCESS
        }
        Some("size") => {
            cmd_size();
            ExitCode::SUCCESS
        }
        Some("playout") => {
            cmd_playout(&args[1..], ports);
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!(
                "usage: catan-cli <command>\n\n\
                 commands:\n  \
                 playout [--games N] [--seed S] [--ports classic|shifted]\n  \
                 size                inspect state layout (the M0 gate)\n  \
                 dump topology       print the derived topology tables\n  \
                 dump ports [--ports classic|shifted]\n                      print port placement"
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

fn cmd_dump(what: Option<&str>, ports: PortLayout) {
    match what {
        Some("topology") | None => dump_topology(),
        Some("ports") => dump_ports(ports),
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

fn dump_ports(ports: PortLayout) {
    let board = Board::standard().with_port_layout(ports);
    println!("{} ports / hexes / corners / kind:", ports.name());
    for (i, &e) in board.port_edges.iter().enumerate() {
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

fn flag_value(args: &[String], name: &str, default: u64) -> u64 {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Remove `--ports <layout>` from `args`; `classic` when it is not there.
fn take_ports(args: &mut Vec<String>) -> Result<PortLayout, String> {
    if args.iter().any(|a| a.starts_with("--ports=")) {
        return Err("write --ports <layout>, with a space".into());
    }
    let Some(i) = args.iter().position(|a| a == "--ports") else {
        return Ok(PortLayout::default());
    };
    let ports = args.get(i + 1).map_or("", String::as_str).parse()?;
    args.drain(i..i + 2);
    if args.iter().any(|a| a == "--ports") {
        return Err("--ports given twice".into());
    }
    Ok(ports)
}

fn cmd_playout(args: &[String], ports: PortLayout) {
    let games = flag_value(args, "--games", 10_000);
    let seed = flag_value(args, "--seed", 1);
    let board = Board::standard().with_port_layout(ports);

    let t0 = std::time::Instant::now();
    let stats = sim::play_many(seed, games, &board, RandomPolicy::seats);
    let secs = t0.elapsed().as_secs_f64();

    println!("games          {:>12}", stats.games);
    println!("wall           {secs:>12.3} s");
    println!("games/s        {:>12.1}", stats.games as f64 / secs);
    println!("decisions/s    {:>12.0}", stats.decisions as f64 / secs);
    println!("actions/s      {:>12.0}", stats.actions as f64 / secs);
    println!("decisions/game {:>12.1}", stats.decisions_per_game());
    println!("actions/game   {:>12.1}", stats.actions_per_game());
    println!("turns/game     {:>12.1}", stats.turns_per_game());
    println!("stalemates     {:>12}", stats.stalemates);
    print!("win rate      ");
    for w in stats.win_rates() {
        print!("{:>8.1}%", w * 100.0);
    }
    println!();
    // Both denominators, side by side: the share columns answer different
    // questions ("where does the engine spend its actions" against "where would
    // a search branch"), and `forced` is the gap between them.
    println!("\nby phase:");
    println!(
        "  {:<13} {:>12} {:>7} {:>12} {:>7} {:>8}",
        "", "actions", "share", "decisions", "share", "forced"
    );
    let acts = stats.actions.max(1) as f64;
    let decs = stats.decisions.max(1) as f64;
    let mut rows: Vec<usize> = (0..stats.phase_actions.len()).collect();
    rows.sort_by_key(|&p| std::cmp::Reverse(stats.phase_actions[p]));
    for p in rows {
        let (a, d) = (stats.phase_actions[p], stats.phase_decisions[p]);
        if a == 0 {
            continue;
        }
        println!(
            "  {:<13} {a:>12} {:>6.1}% {d:>12} {:>6.1}% {:>7.1}%",
            PHASE_NAMES[p],
            a as f64 / acts * 100.0,
            d as f64 / decs * 100.0,
            (a - d) as f64 / a as f64 * 100.0,
        );
    }
    println!(
        "  {:<13} {:>12} {:>6.1}% {:>12} {:>6.1}% {:>7.1}%",
        "all",
        stats.actions,
        100.0,
        stats.decisions,
        100.0,
        (stats.actions - stats.decisions) as f64 / acts * 100.0,
    );
}
