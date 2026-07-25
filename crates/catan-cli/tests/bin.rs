//! The binary itself, spawned.
//!
//! `tests/cli.rs` covers every command in process. This file exists for the six
//! lines that in-process tests cannot reach: `main`'s argument collection, the
//! stdout/stderr locks it hands to `run`, the final flush, and the process exit
//! status the shell actually sees.
//!
//! `CARGO_BIN_EXE_catan-cli` is set by cargo for integration tests of a package
//! with a binary target, so this needs no dev-dependency — which matters, because
//! the workspace rule is that `catan-core` has no runtime dependencies and this
//! crate has none either.
//!
//! Under `cargo llvm-cov` the child inherits `LLVM_PROFILE_FILE`, so its coverage
//! is collected along with everything else.

use std::process::Command;

const EXE: &str = env!("CARGO_BIN_EXE_catan-cli");

#[test]
fn the_binary_dumps_and_exits_zero() {
    let out = Command::new(EXE)
        .arg("size")
        .output()
        .expect("the binary was built by cargo before this test ran");
    assert!(out.status.success(), "status {:?}", out.status);
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("GameState      304 bytes"), "{text}");
    assert!(out.stderr.is_empty());
}

/// A full topology dump through a pipe, which is what the missing flush would
/// have truncated.
#[test]
fn a_long_dump_survives_the_pipe() {
    let out = Command::new(EXE).arg("dump").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.matches("// hex").count(), 19);
    assert!(text.trim_end().ends_with("];"), "the dump was truncated");
}

#[test]
fn the_binary_plays_a_batch() {
    let out = Command::new(EXE)
        .args(["playout", "--games", "2", "--seed", "3"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("games                     2"), "{text}");
    assert!(text.contains("by phase:"));
}

#[test]
fn the_binary_fails_on_a_bad_invocation() {
    for bad in [
        vec!["nonsense"],
        vec![],
        vec!["dump", "nope"],
        vec!["playout", "--games", "many"],
    ] {
        let out = Command::new(EXE).args(&bad).output().unwrap();
        assert!(
            !out.status.success(),
            "{bad:?} exited zero: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(!out.stderr.is_empty(), "{bad:?} failed without saying why");
    }
}

#[test]
fn the_binary_prints_help_on_request() {
    let out = Command::new(EXE).arg("--help").output().unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8(out.stdout).unwrap().contains("usage:"),
        "help must go to stdout"
    );
}
