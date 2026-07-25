//! The driver commands, in process.
//!
//! `catan-cli` had no tests of any kind: `cargo test --workspace` compiled the
//! binary and ran nothing. Everything here goes through the same `run` entry point
//! `main` calls, with the output captured, so the assertions are on bytes rather
//! than on "it printed something".
//!
//! `tests/bin.rs` covers `main` itself by spawning the real executable.

use std::io::{self, Write};
use std::process::ExitCode;

use catan_cli::{
    Error, USAGE, cmd_dump, cmd_size, dump_ports, dump_topology, flag_value, playout_stats,
    render_playout, run,
};
use catan_core::sim::Stats;

/// `run` with both streams captured.
fn go(args: &[&str]) -> (ExitCode, String, String) {
    let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(&owned, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).expect("stdout is utf-8"),
        String::from_utf8(err).expect("stderr is utf-8"),
    )
}

fn is_success(code: ExitCode) -> bool {
    // `ExitCode` is opaque and not comparable, so compare the formatted form —
    // `Debug` is all it offers, and it is stable enough for a two-valued check.
    format!("{code:?}") == format!("{:?}", ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

#[test]
fn help_goes_to_stdout_and_succeeds() {
    // There was no `--help` at all: every spelling of it fell through to the
    // unknown-command arm and exited non-zero.
    for spelling in ["help", "--help", "-h"] {
        let (code, out, err) = go(&[spelling]);
        assert!(is_success(code), "`{spelling}` should succeed");
        assert!(out.contains("usage: catan-cli"), "{spelling}: {out}");
        assert!(out.contains("playout"));
        assert!(err.is_empty(), "help does not belong on stderr");
    }
}

#[test]
fn no_arguments_prints_the_usage_to_stderr_and_fails() {
    let (code, out, err) = go(&[]);
    assert!(!is_success(code));
    assert!(out.is_empty());
    assert!(err.contains("no command given"));
    assert!(err.contains(USAGE));
}

#[test]
fn an_unknown_command_fails_and_names_itself() {
    let (code, _out, err) = go(&["frobnicate"]);
    assert!(!is_success(code));
    assert!(err.contains("unknown command: frobnicate"), "{err}");
}

// ---------------------------------------------------------------------------
// size
// ---------------------------------------------------------------------------

#[test]
fn size_reports_the_m0_gate() {
    let (code, out, err) = go(&["size"]);
    assert!(is_success(code));
    assert!(err.is_empty());
    // The numbers the M0 gate is about, and the ones `const _` in state.rs pins.
    assert!(out.contains("PlayerState     64 bytes"), "{out}");
    assert!(
        out.contains("GameState      304 bytes (budget 320)"),
        "{out}"
    );
    assert!(out.contains("  align         16"), "{out}");
    assert!(out.contains("  cache lines    5"), "{out}");
    assert!(out.contains("action space   242"), "{out}");
    assert_eq!(out.lines().count(), 8);
}

#[test]
fn size_writes_the_same_thing_when_called_directly() {
    let mut buf = Vec::new();
    cmd_size(&mut buf).expect("write to a Vec cannot fail");
    let (_, via_run, _) = go(&["size"]);
    assert_eq!(String::from_utf8(buf).unwrap(), via_run);
}

// ---------------------------------------------------------------------------
// dump
// ---------------------------------------------------------------------------

#[test]
fn dump_defaults_to_the_topology() {
    let (code, bare, _) = go(&["dump"]);
    assert!(is_success(code));
    let (_, named, _) = go(&["dump", "topology"]);
    assert_eq!(bare, named, "`dump` with no target is `dump topology`");

    assert!(bare.starts_with("hexes=19 intersections=54 edges=72"));
    assert!(bare.contains("HEX_INTERSECTIONS: [u64; 19] = ["));
    assert!(bare.contains("EDGE_ENDS: [(u8, u8); 72] = ["));
    // One line per hex and one per edge.
    assert_eq!(bare.matches("// hex").count(), 19);
    assert_eq!(bare.lines().filter(|l| l.starts_with("    0x")).count(), 19);
    assert_eq!(bare.lines().filter(|l| l.starts_with("    (")).count(), 72);
    assert_eq!(bare.matches("];").count(), 2, "both tables are closed");
}

#[test]
fn dump_ports_names_every_port() {
    let (code, out, err) = go(&["dump", "ports"]);
    assert!(is_success(code));
    assert!(err.is_empty());
    assert_eq!(out.lines().filter(|l| l.contains("port ")).count(), 9);
    // Both arms of the kind formatting: the standard board has four generic
    // ports and five specific ones, so one call exercises each.
    assert_eq!(out.matches("3:1").count(), 4, "{out}");
    assert_eq!(out.matches("2:1 ").count(), 5, "{out}");
}

#[test]
fn an_unknown_dump_target_fails() {
    // It used to print a complaint and exit 0, so a typo in a script looked like
    // a successful run that produced no output.
    let (code, out, err) = go(&["dump", "toplogy"]);
    assert!(!is_success(code), "an unknown target must not exit 0");
    assert!(out.is_empty());
    assert!(err.contains("unknown dump target: toplogy"), "{err}");
    assert!(err.contains(USAGE));
}

#[test]
fn the_dump_helpers_are_callable_on_their_own() {
    let mut topo = Vec::new();
    dump_topology(&mut topo).unwrap();
    let mut ports = Vec::new();
    dump_ports(&mut ports).unwrap();
    let mut via = Vec::new();
    cmd_dump(None, &mut via).unwrap();
    assert_eq!(topo, via);
    assert!(!ports.is_empty());
}

// ---------------------------------------------------------------------------
// flag parsing
// ---------------------------------------------------------------------------

fn args(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

#[test]
fn an_absent_flag_takes_the_default() {
    let a = args(&["--seed", "9"]);
    assert_eq!(flag_value(&a, "--games", 77).unwrap(), 77);
    assert_eq!(flag_value(&a, "--seed", 1).unwrap(), 9);
}

#[test]
fn a_flag_with_no_value_is_an_error() {
    // Previously this silently ran the default 10 000 games.
    let a = args(&["--games"]);
    let e = flag_value(&a, "--games", 10).expect_err("a bare flag is not the default");
    assert!(matches!(e, Error::Usage(_)));
    assert!(e.to_string().contains("--games needs a value"), "{e}");
}

#[test]
fn a_flag_with_an_unparseable_value_is_an_error() {
    let a = args(&["--games", "abc"]);
    let e = flag_value(&a, "--games", 10).expect_err("`abc` is not a count");
    assert!(e.to_string().contains("--games expects"), "{e}");
    assert!(e.to_string().contains("\"abc\""), "{e}");

    // And a negative number, which parses as a `u64` failure rather than as -5.
    let a = args(&["--games", "-5"]);
    assert!(flag_value(&a, "--games", 10).is_err());
}

#[test]
fn playout_rejects_a_bad_count_before_playing_anything() {
    let (code, out, err) = go(&["playout", "--games", "abc"]);
    assert!(!is_success(code));
    assert!(out.is_empty(), "nothing should have been played");
    assert!(err.contains("--games expects"), "{err}");

    let (code, _, err) = go(&["playout", "--seed"]);
    assert!(!is_success(code));
    assert!(err.contains("--seed needs a value"), "{err}");
}

// ---------------------------------------------------------------------------
// playout
// ---------------------------------------------------------------------------

#[test]
fn a_small_playout_reports_what_it_played() {
    let (code, out, err) = go(&["playout", "--games", "3", "--seed", "42"]);
    assert!(is_success(code));
    assert!(err.is_empty());
    assert!(out.starts_with("games                     3\n"), "{out}");
    for expect in [
        "wall",
        "games/s",
        "decisions/s",
        "actions/s",
        "decisions/game",
        "actions/game",
        "turns/game",
        "stalemates                0",
        "win rate",
        "by phase:",
    ] {
        assert!(out.contains(expect), "missing {expect:?} in:\n{out}");
    }
    assert!(out.trim_end().ends_with('%'), "the last row is the totals");
}

#[test]
fn the_measurement_and_the_rendering_are_separable() {
    let (stats, secs) = playout_stats(4, 7);
    assert_eq!(stats.games, 4);
    assert!(secs > 0.0, "the clock produced {secs}");
    assert_eq!(stats.stalemates, 0);

    // Rendering against a fixed duration is reproducible, which the wall-clock
    // lines of a live run are not — the reason this split exists.
    let mut a = Vec::new();
    render_playout(&stats, 2.0, &mut a).unwrap();
    let mut b = Vec::new();
    render_playout(&stats, 2.0, &mut b).unwrap();
    assert_eq!(a, b);
    let text = String::from_utf8(a).unwrap();
    assert!(text.contains("wall                  2.000 s"), "{text}");
    assert!(
        text.contains(&format!("games/s        {:>12.1}", 4.0 / 2.0)),
        "{text}"
    );
}

/// Zero games: the `max(1)` denominators and the skip for a phase with no
/// actions.
///
/// The per-phase `continue` is unreachable in any real run — over ten thousand
/// games every phase is visited — so an empty batch is the only thing that
/// exercises it, and the guards against dividing by zero with it.
#[test]
fn an_empty_batch_renders_without_dividing_by_zero() {
    let stats = Stats::default();
    let mut buf = Vec::new();
    render_playout(&stats, 1.0, &mut buf).unwrap();
    let text = String::from_utf8(buf).unwrap();

    assert!(text.contains("games                     0"));
    assert!(text.contains("decisions/game          0.0"), "{text}");
    assert!(text.contains("actions/game            0.0"), "{text}");
    assert!(text.contains("turns/game              0.0"), "{text}");
    // Every phase row is skipped, so the table is the header and the totals.
    assert!(
        !text.contains("main "),
        "no phase should have a row:\n{text}"
    );
    assert!(text.contains("  all "), "{text}");
    // 0/1 rather than 0/0.
    assert!(!text.contains("NaN"), "{text}");

    let (code, out, _) = go(&["playout", "--games", "0"]);
    assert!(is_success(code));
    assert!(out.contains("games                     0"));
}

// ---------------------------------------------------------------------------
// Write failures
// ---------------------------------------------------------------------------

/// A sink that refuses everything, for the `Error::Io` path.
///
/// A CLI whose stdout is a closed pipe is the real version of this, and the arm
/// that reports it is otherwise unreachable.
struct Broken;

impl Write for Broken {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "no room at all"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A sink that accepts `n` writes and then refuses.
///
/// One `Broken` only ever reaches the *first* `writeln!` of a command, so it
/// covers one `?` out of the forty-odd in this crate. Failing at every position in
/// turn is what covers the rest, and it is the honest version of the test: a pipe
/// that closes mid-dump is a real thing, and every `?` here is a place the command
/// has to give up cleanly rather than half-write a table.
struct FailAfter(std::cell::Cell<usize>);

impl Write for FailAfter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let left = self.0.get();
        if left == 0 {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "out of room"));
        }
        self.0.set(left - 1);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Every write in every command, failed one at a time.
///
/// A `writeln!` to a `dyn Write` becomes several `write` calls, so the budget is
/// measured rather than guessed: run the command with an unlimited sink to learn
/// how many writes it makes, then fail at each position in turn.
#[test]
fn every_command_gives_up_cleanly_on_a_short_write() {
    // `playout` is deliberately absent: its output includes wall-clock figures, so
    // the *number* of formatted fragments depends on how many digits the timings
    // happen to have and is not stable between runs. Its writes are covered
    // below, through `render_playout` with a fixed duration.
    for cmd in [
        vec!["size"],
        vec!["dump", "ports"],
        vec!["help"],
        vec!["dump"],
    ] {
        let owned: Vec<String> = cmd.iter().map(|s| s.to_string()).collect();

        let plenty = FailAfter(std::cell::Cell::new(usize::MAX));
        let mut sink = plenty;
        let mut err = Vec::new();
        assert!(
            is_success(run(&owned, &mut sink, &mut err)),
            "{cmd:?} did not succeed even with an unlimited sink"
        );
        let total = usize::MAX - sink.0.get();
        assert!(total > 0, "{cmd:?} wrote nothing");

        for n in 0..total {
            let mut out = FailAfter(std::cell::Cell::new(n));
            let mut err = Vec::new();
            let code = run(&owned, &mut out, &mut err);
            assert!(
                !is_success(code),
                "{cmd:?} claimed success after only {n} of {total} writes"
            );
            let text = String::from_utf8(err).unwrap();
            assert!(
                text.contains("out of room"),
                "{cmd:?} at {n} writes failed without reporting the write error: {text}"
            );
        }
    }
}

/// The playout report, failed at every write, with the clock held fixed.
///
/// A fixed `secs` makes the byte stream — and therefore the write count —
/// reproducible, which a live run's `wall` and `games/s` lines are not.
#[test]
fn the_playout_report_gives_up_cleanly_on_a_short_write() {
    let (stats, _) = playout_stats(2, 5);

    let mut sink = FailAfter(std::cell::Cell::new(usize::MAX));
    render_playout(&stats, 2.0, &mut sink).expect("an unlimited sink cannot fail");
    let total = usize::MAX - sink.0.get();
    assert!(total > 20, "the report made only {total} writes");

    for n in 0..total {
        let mut out = FailAfter(std::cell::Cell::new(n));
        let e = render_playout(&stats, 2.0, &mut out)
            .expect_err("the report cannot have completed in {n} writes");
        assert!(matches!(e, Error::Io(_)), "at {n} writes: {e}");
        assert!(e.to_string().contains("out of room"), "at {n} writes: {e}");
    }

    // And the same failure through `run`, so `cmd_playout`'s own propagation is
    // covered rather than only `render_playout`'s.
    let mut err = Vec::new();
    let code = run(
        &args(&["playout", "--games", "1"]),
        &mut FailAfter(std::cell::Cell::new(0)),
        &mut err,
    );
    assert!(!is_success(code));
    assert!(String::from_utf8(err).unwrap().contains("out of room"));
}

#[test]
fn a_write_failure_is_reported_and_fails() {
    let mut err = Vec::new();
    let code = run(&args(&["size"]), &mut Broken, &mut err);
    assert!(!is_success(code));
    let text = String::from_utf8(err).unwrap();
    assert!(text.contains("no room at all"), "{text}");
    // The usage block is for argument mistakes, not for a broken pipe.
    assert!(!text.contains(USAGE), "{text}");
}

#[test]
fn the_error_type_prints_and_debugs_both_variants() {
    let usage = Error::Usage("bad flag".to_string());
    assert_eq!(usage.to_string(), "bad flag");
    assert!(format!("{usage:?}").contains("Usage"));

    let io_err: Error = io::Error::new(io::ErrorKind::NotFound, "gone").into();
    assert_eq!(io_err.to_string(), "gone");
    assert!(format!("{io_err:?}").contains("Io"));
}
