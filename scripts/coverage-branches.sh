#!/usr/bin/env bash
#
# Branch coverage, which is the one metric this project cannot measure on its own
# toolchain.
#
# `cargo llvm-cov --branch` forwards `-Zcoverage-options=branch` to rustc, and
# `-Z` is nightly-only. rust-toolchain.toml pins 1.94.1 deliberately, so rather
# than unpin the whole project for one number, this script overrides the toolchain
# for itself and nothing else.
#
# Regions, functions and lines are gated by scripts/coverage.sh on the pinned
# stable. This adds the fourth column.
#
# Usage:
#   scripts/coverage-branches.sh
#   RUSTUP_TOOLCHAIN=nightly-2026-03-01 scripts/coverage-branches.sh
set -euo pipefail

cd "$(dirname "$0")/.."

export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-nightly}"

if ! rustup run "$RUSTUP_TOOLCHAIN" rustc --version >/dev/null 2>&1; then
    echo "toolchain '$RUSTUP_TOOLCHAIN' is not installed:" >&2
    echo "  rustup toolchain install $RUSTUP_TOOLCHAIN --component llvm-tools" >&2
    exit 2
fi

IGNORE='^crates/[^/]+/(tests|benches)/'
FAIL_UNDER="${COVERAGE_FAIL_UNDER:-100}"

echo "===> branch coverage on $RUSTUP_TOOLCHAIN"
# --locked is dropped here on purpose: a nightly toolchain may resolve a
# different lockfile-compatible set, and this job is not the dependency gate.
cargo llvm-cov clean --workspace
cargo llvm-cov --no-report --branch --workspace --all-targets

cargo llvm-cov report \
    --branch \
    --ignore-filename-regex "$IGNORE" \
    --fail-under-regions "$FAIL_UNDER" \
    --fail-under-functions "$FAIL_UNDER" \
    --fail-under-lines "$FAIL_UNDER"

# cargo-llvm-cov has `--fail-under-{regions,functions,lines}` but no
# `--fail-under-branches` (checked against 0.8.7), so the fourth number is gated
# from the JSON summary instead of by the flag that does not exist.
cargo llvm-cov report \
    --branch \
    --ignore-filename-regex "$IGNORE" \
    --json --summary-only >target/coverage-branches.json

python3 - "$FAIL_UNDER" <<'PY'
import json, sys

threshold = float(sys.argv[1])
with open("target/coverage-branches.json") as f:
    data = json.load(f)[  # llvm-cov's export format
        "data"
    ][0]

totals = data["totals"]["branches"]
print(
    f"branches: {totals['covered']}/{totals['count']} = {totals['percent']:.2f}% "
    f"(threshold {threshold:.2f}%)"
)
if totals["percent"] + 1e-9 < threshold:
    for f in data["files"]:
        b = f["summary"]["branches"]
        if b["count"] != b["covered"]:
            print(f"  {f['filename']}: {b['covered']}/{b['count']}")
    sys.exit(1)
PY
