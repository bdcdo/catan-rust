//! The driver commands, as a library.
//!
//! `main.rs` is a six-line shim over [`run`]. Splitting them is what makes any of
//! this testable at all: a binary crate has no library target, so nothing in
//! `tests/` could reach a single one of these functions, and
//! `cargo test --workspace` compiled the whole binary and ran nothing.
//!
//! Two design points follow from wanting the output asserted rather than eyeballed:
//!
//! * every command writes to a `dyn Write` rather than to `println!`, so a test
//!   can capture the bytes;
//! * `cmd_playout` is split into [`playout_stats`], which does the work and reads
//!   the clock, and [`render_playout`], which formats. The wall-clock figures are
//!   not reproducible, so the formatting is tested against a fixed duration and
//!   the measurement is checked separately.
//!
//! No dependencies beyond `std` and `catan-core`.

use std::fmt;
use std::io::{self, Write};
use std::process::ExitCode;

use catan_core::action::ACTION_SPACE;
use catan_core::board::Board;
use catan_core::legal::LegalActions;
use catan_core::policy::RandomPolicy;
use catan_core::sim::{self, Stats};
use catan_core::state::{GameState, PHASE_NAMES, PlayerState};
use catan_core::topology::*;

pub const USAGE: &str = "\
usage: catan-cli <command>

commands:
  playout [--games N] [--seed S]   play N games and report the throughput
  size                             inspect state layout (the M0 gate)
  dump topology                    print the derived topology tables
  dump ports                       print port placement
  help                             print this message";

/// Why a command did not run.
#[derive(Debug)]
pub enum Error {
    /// The arguments did not name something this binary can do. Carries the
    /// specific complaint; `run` prints the usage after it.
    Usage(String),
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Usage(m) => write!(f, "{m}"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

/// Run one command. `args` excludes the program name.
///
/// Returns `FAILURE` for anything that did not run, which `dump` with an unknown
/// target previously did not: it printed a complaint and exited 0, so a typo in a
/// script looked like success.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> ExitCode {
    match dispatch(args, out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Usage(msg)) => {
            let _ = writeln!(err, "catan-cli: {msg}");
            let _ = writeln!(err, "{USAGE}");
            ExitCode::FAILURE
        }
        Err(Error::Io(e)) => {
            let _ = writeln!(err, "catan-cli: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String], out: &mut dyn Write) -> Result<(), Error> {
    match args.first().map(String::as_str) {
        Some("help") | Some("--help") | Some("-h") => {
            writeln!(out, "{USAGE}")?;
            Ok(())
        }
        Some("dump") => cmd_dump(args.get(1).map(String::as_str), out),
        Some("size") => cmd_size(out),
        Some("playout") => cmd_playout(&args[1..], out),
        Some(other) => Err(Error::Usage(format!("unknown command: {other}"))),
        None => Err(Error::Usage("no command given".to_string())),
    }
}

pub fn cmd_size(out: &mut dyn Write) -> Result<(), Error> {
    writeln!(out, "PlayerState   {:>4} bytes", size_of::<PlayerState>())?;
    writeln!(
        out,
        "GameState     {:>4} bytes (budget 320)",
        size_of::<GameState>()
    )?;
    writeln!(out, "  align       {:>4}", align_of::<GameState>())?;
    writeln!(
        out,
        "  cache lines {:>4}",
        size_of::<GameState>().div_ceil(64)
    )?;
    writeln!(out, "LegalActions  {:>4} bytes", size_of::<LegalActions>())?;
    writeln!(
        out,
        "Action        {:>4} bytes",
        size_of::<catan_core::Action>()
    )?;
    writeln!(out, "action space  {ACTION_SPACE:>4}")?;
    writeln!(
        out,
        "topology      {:>4} bytes of static tables",
        size_of::<Tables>()
    )?;
    Ok(())
}

pub fn cmd_dump(what: Option<&str>, out: &mut dyn Write) -> Result<(), Error> {
    match what {
        Some("topology") | None => dump_topology(out),
        Some("ports") => dump_ports(out),
        Some(other) => Err(Error::Usage(format!("unknown dump target: {other}"))),
    }
}

pub fn dump_topology(out: &mut dyn Write) -> Result<(), Error> {
    writeln!(
        out,
        "hexes={N_HEXES} intersections={N_INTERSECTIONS} edges={N_EDGES}"
    )?;
    writeln!(out, "\nHEX_INTERSECTIONS: [u64; {N_HEXES}] = [")?;
    for (h, m) in HEX_INTERSECTIONS.iter().enumerate() {
        let (q, r) = HEX_COORDS[h];
        writeln!(out, "    0x{m:016x}, // hex {h:2} at ({q:2},{r:2})")?;
    }
    writeln!(out, "];")?;
    writeln!(out, "\nEDGE_ENDS: [(u8, u8); {N_EDGES}] = [")?;
    for (e, (a, b)) in EDGE_ENDS.iter().enumerate() {
        writeln!(out, "    ({a:2}, {b:2}), // {e:2}")?;
    }
    writeln!(out, "];")?;
    Ok(())
}

pub fn dump_ports(out: &mut dyn Write) -> Result<(), Error> {
    let board = Board::standard();
    writeln!(out, "PORT_EDGES / hexes / corners / kind:")?;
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
        writeln!(
            out,
            "  port {i}: edge {e:2} corners ({a:2},{b:2}) hex {hexes:?} axial {coords:?}  {name}"
        )?;
    }
    Ok(())
}

/// The value of `--name`, or `default` if the flag is absent.
///
/// An unparseable value and a flag with nothing after it are **errors**, not the
/// default. `--games abc` and a trailing bare `--games` both used to silently run
/// 10 000 games, which is the worst of the three possible behaviours: the run
/// looks fine and measures something nobody asked for.
pub fn flag_value(args: &[String], name: &str, default: u64) -> Result<u64, Error> {
    let Some(i) = args.iter().position(|a| a == name) else {
        return Ok(default);
    };
    let Some(raw) = args.get(i + 1) else {
        return Err(Error::Usage(format!("{name} needs a value")));
    };
    raw.parse().map_err(|_| {
        Error::Usage(format!(
            "{name} expects a non-negative integer, got {raw:?}"
        ))
    })
}

/// Play the batch and time it.
pub fn playout_stats(games: u64, seed: u64) -> (Stats, f64) {
    let board = Board::standard();
    let t0 = std::time::Instant::now();
    let stats = sim::play_many(seed, games, &board, RandomPolicy::seats);
    (stats, t0.elapsed().as_secs_f64())
}

pub fn cmd_playout(args: &[String], out: &mut dyn Write) -> Result<(), Error> {
    let games = flag_value(args, "--games", 10_000)?;
    let seed = flag_value(args, "--seed", 1)?;
    let (stats, secs) = playout_stats(games, seed);
    render_playout(&stats, secs, out)
}

/// Format a finished batch.
///
/// Separate from the measurement so the layout can be asserted byte for byte
/// against a fixed `secs`: the four rate lines are wall-clock and therefore not
/// reproducible, which is the whole reason nothing tested this before.
pub fn render_playout(stats: &Stats, secs: f64, out: &mut dyn Write) -> Result<(), Error> {
    writeln!(out, "games          {:>12}", stats.games)?;
    writeln!(out, "wall           {secs:>12.3} s")?;
    writeln!(out, "games/s        {:>12.1}", stats.games as f64 / secs)?;
    writeln!(
        out,
        "decisions/s    {:>12.0}",
        stats.decisions as f64 / secs
    )?;
    writeln!(out, "actions/s      {:>12.0}", stats.actions as f64 / secs)?;
    writeln!(out, "decisions/game {:>12.1}", stats.decisions_per_game())?;
    writeln!(out, "actions/game   {:>12.1}", stats.actions_per_game())?;
    writeln!(out, "turns/game     {:>12.1}", stats.turns_per_game())?;
    writeln!(out, "stalemates     {:>12}", stats.stalemates)?;
    write!(out, "win rate      ")?;
    for w in stats.win_rates() {
        write!(out, "{:>8.1}%", w * 100.0)?;
    }
    writeln!(out)?;
    // Both denominators, side by side: the share columns answer different
    // questions ("where does the engine spend its actions" against "where would
    // a search branch"), and `forced` is the gap between them.
    writeln!(out, "\nby phase:")?;
    writeln!(
        out,
        "  {:<13} {:>12} {:>7} {:>12} {:>7} {:>8}",
        "", "actions", "share", "decisions", "share", "forced"
    )?;
    let acts = stats.actions.max(1) as f64;
    let decs = stats.decisions.max(1) as f64;
    let mut rows: Vec<usize> = (0..stats.phase_actions.len()).collect();
    rows.sort_by_key(|&p| std::cmp::Reverse(stats.phase_actions[p]));
    for p in rows {
        let (a, d) = (stats.phase_actions[p], stats.phase_decisions[p]);
        if a == 0 {
            continue;
        }
        writeln!(
            out,
            "  {:<13} {a:>12} {:>6.1}% {d:>12} {:>6.1}% {:>7.1}%",
            PHASE_NAMES[p],
            a as f64 / acts * 100.0,
            d as f64 / decs * 100.0,
            (a - d) as f64 / a as f64 * 100.0,
        )?;
    }
    writeln!(
        out,
        "  {:<13} {:>12} {:>6.1}% {:>12} {:>6.1}% {:>7.1}%",
        "all",
        stats.actions,
        100.0,
        stats.decisions,
        100.0,
        (stats.actions - stats.decisions) as f64 / acts * 100.0,
    )?;
    Ok(())
}
