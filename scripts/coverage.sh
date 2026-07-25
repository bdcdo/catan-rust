#!/usr/bin/env bash
#
# Source-based coverage over the production sources of both crates.
#
# Two independent reports, each required to reach the threshold on its own:
#
#   1. the default build, which is what `cargo test` runs and where every
#      assertion in the crate is live;
#   2. the same thing with `-C target-feature=+bmi2`, which is the only build
#      that contains the one `unsafe` block in the crate — the `_pdep_u64` arm of
#      `select_bit_u64`. No CI job compiled it before, so PERF.md's claim that
#      "a test asserts the two implementations agree, so switching between them
#      is safe" had nothing behind it.
#
# Two reports rather than one merged report, because merging does not work:
# `llvm-cov report` given objects from builds with different `cfg` arms reports
# `N functions have mismatched data` and *discards* the records that disagree
# instead of unioning them. The totals do not move. Measured, not assumed.
#
# So each build is gated on its own coverage, and a cfg arm that a given build
# does not compile is simply not in that build's denominator — which is honest,
# and is why the bmi2 report is not optional.
#
# `tests/` and `benches/` are out of the denominator: the benches never run under
# instrumentation, and the metric is meant to say something about the engine.
# Inline `#[cfg(test)]` modules stay in — they live in the same files as the code,
# they do execute, and an untaken `assert!` failure arm does not register as a
# missed region (also measured).
#
# Usage:
#   scripts/coverage.sh                 # both reports, with the thresholds
#   scripts/coverage.sh --html          # also write target/llvm-cov/html
#   scripts/coverage.sh --missing       # list the uncovered lines
#   COVERAGE_FAIL_UNDER=95 scripts/coverage.sh
set -euo pipefail

cd "$(dirname "$0")/.."

IGNORE='^crates/[^/]+/(tests|benches)/'
FAIL_UNDER="${COVERAGE_FAIL_UNDER:-100}"

extra=()
case "${1:-}" in
--html) extra=(--html) ;;
--missing) extra=(--show-missing-lines) ;;
--lcov) extra=(--lcov --output-path lcov.info) ;;
"") ;;
*)
    echo "unknown option: $1" >&2
    exit 2
    ;;
esac

report() {
    cargo llvm-cov report \
        --ignore-filename-regex "$IGNORE" \
        --fail-under-regions "$FAIL_UNDER" \
        --fail-under-functions "$FAIL_UNDER" \
        --fail-under-lines "$FAIL_UNDER" \
        "${extra[@]}"
}

echo "===> report 1/2: default build"
cargo llvm-cov clean --workspace
cargo llvm-cov --no-report --locked --workspace --all-targets
report

# BMI2 is an x86-64-v3 feature. Skip rather than SIGILL on a host without it: a
# report that could not have been measured is worse than a missing one.
if ! grep -qw bmi2 /proc/cpuinfo 2>/dev/null; then
    echo
    echo "===> report 2/2: SKIPPED, this host has no bmi2"
    echo "     the _pdep_u64 arm of select_bit_u64 is unmeasured here"
    exit 0
fi

echo
echo "===> report 2/2: -C target-feature=+bmi2"
cargo llvm-cov clean --workspace
RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+bmi2" \
    cargo llvm-cov --no-report --locked --workspace --all-targets
report
