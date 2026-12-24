//! The binary, including both ends of the protocol in separate processes.

use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_catan-arena");

fn arena(args: &[&str]) -> (Output, String) {
    let out = Command::new(BIN)
        .args(args)
        .output()
        .expect("the binary runs");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    (out, text)
}

#[test]
fn external_agents_play_under_the_arena() {
    let agent = format!("osp:'{BIN}' agent --policy weighted");
    let (out, text) = arena(&[
        "duel",
        "--candidate",
        &agent,
        "--baseline",
        "random",
        "--boards",
        "3",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("12 games"), "{text}");
    assert!(
        text.contains("dropped boards 0, candidate forfeits 0"),
        "{text}"
    );
}

/// The searches as agents: their states are rebuilt from what the protocol
/// says, and they pick from the moves it lists.
#[test]
fn every_bot_plays_as_an_external_agent() {
    for bot in [
        "first",
        "random",
        "value",
        "alphabeta:depth=1",
        "turn:node_budget=20,worlds=1",
        "mcts:iterations=16",
    ] {
        let agent = format!("osp:'{BIN}' agent --policy {bot}");
        let (out, text) = arena(&["duel", "--candidate", &agent, "--boards", "1"]);
        assert!(
            out.status.success(),
            "{bot}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            text.contains("dropped boards 0, candidate forfeits 0"),
            "{bot}: {text}"
        );
    }
}

#[test]
fn a_run_against_a_clock_says_so() {
    let duel = ["duel", "--boards", "1", "--candidate"];
    let (_, text) = arena(&[&duel[..], &["mcts:time_ms=1"]].concat());
    assert!(text.contains("WALL CLOCK"), "{text}");
    let (_, text) = arena(&[&duel[..], &["mcts:iterations=8"]].concat());
    assert!(!text.contains("WALL CLOCK"), "{text}");
}

#[test]
fn a_candidate_that_exits_forfeits() {
    let (out, text) = arena(&["duel", "--candidate", "osp:true", "--boards", "1"]);
    // Four failed games are past the limit of three: the run stops.
    assert_eq!(out.status.code(), Some(64), "{text}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("too many failed games"));
}

#[test]
fn sprt_reports_its_verdict_in_the_exit_status() {
    let (out, text) = arena(&["sprt", "--candidate", "weighted", "--seed", "3"]);
    assert_eq!(out.status.code(), Some(0), "{text}");
    assert!(text.contains("H1 accepted"), "{text}");
    let (out, text) = arena(&["sprt", "--candidate", "random"]);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("H0 accepted"), "{text}");
    let (out, _) = arena(&["sprt", "--candidate", "random", "--boards", "4"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn games_are_written_one_per_line() {
    let path = std::env::temp_dir().join(format!("catan-arena-{}.jsonl", std::process::id()));
    let (out, _) = arena(&[
        "duel",
        "--candidate",
        "weighted",
        "--boards",
        "2",
        "--out",
        path.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let lines = std::fs::read_to_string(&path).unwrap();
    assert_eq!(lines.lines().count(), 8);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn compare_seats_four_players_in_every_order() {
    let mut args = vec!["compare", "--boards", "4", "--seed", "5"];
    for player in ["random", "weighted", "random", "weighted"] {
        args.extend(["--player", player]);
    }
    let (out, text) = arena(&args);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("4 boards x 24 seatings = 96 games"), "{text}");
    assert!(text.contains("D  weighted"), "{text}");
}

#[test]
fn ports_change_the_boards_and_are_named() {
    let duel = ["duel", "--candidate", "weighted", "--boards", "2"];
    // Four equal players make the 24 orders of a board one game, so take a few.
    let mut compare = vec!["compare", "--boards", "3"];
    for player in ["weighted"; 4] {
        compare.extend(["--player", player]);
    }
    for (name, command) in [("duel", &duel[..]), ("compare", &compare[..])] {
        let played = |extra: &[&str]| {
            let file = format!("catan-arena-ports-{name}-{}.jsonl", std::process::id());
            let path = std::env::temp_dir().join(file);
            let args = [command, &["--out", path.to_str().unwrap()], extra].concat();
            let (out, text) = arena(&args);
            assert!(out.status.success(), "{text}");
            let lines = std::fs::read_to_string(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            (text, lines)
        };
        let (text, lines) = played(&[]);
        assert!(!text.contains("PORTS"), "{text}");
        assert!(lines.contains(r#""ports":"classic""#), "{lines}");
        let (shifted_text, shifted) = played(&["--ports", "shifted"]);
        assert!(shifted_text.contains("PORTS shifted"), "{shifted_text}");
        assert!(shifted.contains(r#""ports":"shifted""#), "{shifted}");
        // The games themselves differ, not only their label.
        assert_ne!(shifted.replace(r#""shifted""#, r#""classic""#), lines);
    }
}

#[test]
fn mistyped_options_are_refused() {
    for args in [
        &["duel", "--candidat", "random"][..],
        &["duel"],
        &["duel", "--candidate", "nobody"],
        &["duel", "--candidate", "mcts:depth=2"],
        &["duel", "--candidate", "random", "--ports", "modern"],
        &["duel", "--candidate", "random", "--elo1", "5"],
        &["sprt", "--candidate", "random", "--elo1", "-5"],
        &["sprt", "--candidate", "random", "--boards", "many"],
        &["nonsense"],
        &["compare", "--player", "random", "--player", "random"],
    ] {
        let (out, _) = arena(args);
        assert_eq!(out.status.code(), Some(64), "{args:?}");
    }
}
