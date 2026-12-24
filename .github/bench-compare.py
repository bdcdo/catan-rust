"""Compare two builds' Criterion results, measured on the same machine.

bench.yml saves each round as a baseline named `base-N` or `head-N`. Times are
per element of the benchmark's throughput, so that `random_4p_actions` is per
action and longer games do not move it (`random_4p_games` is per game). A side's
figure for a benchmark is its fastest round, because whatever else a shared
runner is doing can only add time. Exits 1 if any benchmark got slower than the
limit, or if there was nothing to compare.
"""

import json
import os
import pathlib
import sys

LIMIT = 1.30


def read(root):
    """{benchmark: {side: [median ns, one per round]}}"""
    found = {}
    for path in sorted(root.rglob("estimates.json")):
        side, _, _ = path.parent.name.partition("-")
        if side in ("base", "head"):
            bench = json.loads(path.with_name("benchmark.json").read_text())
            ns = json.loads(path.read_text())["median"]["point_estimate"]
            ns /= (bench["throughput"] or {}).get("Elements", 1)
            found.setdefault(bench["full_id"], {}).setdefault(side, []).append(ns)
    return found


def main(root):
    found = read(pathlib.Path(root))
    ratios = {n: min(s["head"]) / min(s["base"]) for n, s in found.items() if len(s) == 2}

    lines = ["| benchmark | base ns, fastest (slowest) | head ns, fastest (slowest) | head/base |", "|---|---:|---:|---:|"]
    for name in sorted(ratios, key=ratios.get, reverse=True):
        base, head = (f"{min(ns):.4g} ({max(ns):.4g})" for ns in (found[name]["base"], found[name]["head"]))
        lines.append(f"| {name} | {base} | {head} | {ratios[name]:.2f} |")
    # A benchmark that only one side has cannot regress, but dropping one is how
    # a slowdown would slip past, so say so.
    lines += [f"\nOnly in {next(iter(s))}: {n}" for n, s in found.items() if len(s) == 1]
    report = "\n".join(lines)
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as out:
            out.write(report + "\n")

    slower = {n: r for n, r in ratios.items() if r > LIMIT}
    for name, ratio in slower.items():
        print(f"::error title=Slower than the base::{name} takes {ratio:.2f}x the time (limit {LIMIT:.2f}x)")
    if not ratios:
        print("::error title=Nothing compared::no benchmark ran on both the base and the head")
    else:
        print(f"{len(ratios)} benchmarks compared, {len(slower)} over {LIMIT:.2f}x, largest {max(ratios.values()):.2f}x")
    return 1 if slower or not ratios else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
