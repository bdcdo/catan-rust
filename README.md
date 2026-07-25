# catan-rust

An allocation-free Settlers of Catan rules engine in Rust, built so that CMA-ES
parameter tuning and statistically honest A/B testing between strong bots are
actually affordable.

Reference point: [Catanatron](https://github.com/bcollazo/catanatron) (Python)
does 26.2 random games/s and 0.0486 AlphaBeta-depth-2 games/s per core. That
makes any serious experiment impractical.

## The metric

**Measure actions/s, never games/s.**

Games/s conflates engine speed with policy strength: strong bots finish in ~86
turns, Catanatron's random bots in ~334. Swapping the agent changes games/s
without changing a single line of the engine. `actions/game` is the hidden
variable — a rules bug that lengthens games looks exactly like a performance
regression, and the two get diagnosed very differently. Every playout reports
both.

**Actions and decisions are different numbers**, and a playout reports both. An
action is anything the engine applies; a decision is a position a search would
have to branch at. 60% of positions are forced — rolling is 93% forced and half
of all `Main` positions offer nothing but `end_turn` — so `actions/game` is
960.7 against `decisions/game` 384.5. Engine work tracks actions; search work
tracks decisions. Hang a rules-bug check on `actions/game`: `decisions/game`
moves when the model changes what counts as a choice, without a rule having
moved at all.

`Discard` is the one carve-out: it always has exactly one legal action, and is
still counted as a decision, because which cards go is decided inside `apply`
and M3 has to turn that into a real choice. Counting it as forced would hide
that.

### Legality checks per generated position

The second metric, and the one that catches the failure mode that sank the one
prior Rust port we measured: it performed 362 legality checks to produce 4.3
legal actions, an 84x waste, because it generated everything and filtered.

A **check** is one evaluation of an instrumented predicate helper
(`can_afford`, `is_free_vertex`, `has_dev`, `trade_rate`, ...), each of which
calls `counters::bump(1)`. Without that definition the metric is unfalsifiable.

The bound, asserted inside `generate()` in every debug build:

```
checks <= 2 * n_legal_actions + 24
```

The additive constant is not slack for sloppiness. What the bound really
asserts is that checks are `O(n)` and never `O(action space)`. A pure `2n`
bound is unsatisfiable: `Phase::Roll` has exactly one legal action but still
costs a knight gate. The constant is the enumerated worst case — 22 gates in
`Phase::Main`, itemised in `counters.rs` — plus a little room.

It earns its keep. The first full run of this assertion found the bank
availability check sitting inside the maritime trade loop, costing 20 checks
per generated position where 5 would do.

## Where it landed

M0 through M2 are done. One core, Intel Xeon at 2.10 GHz, 20 000 games at
seed 1 (`catan-cli playout --games 20000 --seed 1`):

| | measured | gate | Catanatron |
|---|---:|---:|---:|
| `size_of::<GameState>()` | **304 B** | <= 320 B | 58 µs to copy |
| random games/s | **13 012** | >= 2000 | 26.2 |
| actions/s | **12.50 M** | — | — |
| decisions/s | **5.00 M** | — | — |
| turns/game | 313.3 | — | ~334 |

`turns/game` is the number that survives every change to the decision model,
which is why the Catanatron comparison hangs on it rather than on `actions/game`
or `decisions/game`.

**The games moved once, deliberately.** `play_many` used to reuse one policy array
across a whole batch, so game *i* was not the game its own seed produces on its
own — reproducing game 4237 of a 10 000-game run meant replaying the 4236 in front
of it. It now builds policies per game, which makes every game independently
replayable and changes the batch. Measured on one runner, before against after:
`actions/game` 960.7 → 966.9, `turns/game` 313.3 → 315.2, win rate by seat
24.7/25.2/25.1/25.0 → 24.6/25.1/25.6/24.8. Throughput is *not* claimed to have
moved: over three interleaved rounds of 20 000 games the baseline's own `actions/s`
spanned 9.35–10.30 M on this shared runner and the new build sat inside that
range, so the sample cannot separate them.

`turns/game` matching Catanatron's published figure for random agents is weak
but real evidence that the rules agree; the differential replay at M3 is what
will settle it. Full numbers and the profile breakdown are in
[PERF.md](PERF.md).

A later pass on a different machine took a further **+4.2%** by dropping the
victory-point recompute at end of turn, which was a provable no-op — the cached
totals are already current, and only the new owner has to be tested. Because it
was measured on another runner, the figure above is not restated here; see
[PERF.md](PERF.md#after-the-review-pass), which also records two optimisations
that were measured and rejected, and the one large win still on the table.

## Design invariants

These are load-bearing. Breaking one is a redesign, not a patch.

- **`GameState: Copy`, and `size_of::<GameState>() <= 320`.** No `Vec`, no
  `Box`, no heap anywhere in the state. This is what makes copying trivial and
  makes the entire undo machinery unnecessary.
- **Generate, never filter.** Legal action generation returns a fixed
  no-allocation struct of bitmasks. Cost gates run *first*: if a road is
  unaffordable, the road category is never generated at all.
- **No undo.** States are 304 bytes; copying beats unwinding and is vastly less
  bug-prone.
- **No `Box<dyn Player>` on the hot path.** Policies dispatch statically through
  generics.
- **Explicit seeded PRNG inside the state.** Never a thread RNG. Any game is
  replayable from its seed, which is a prerequisite for differential testing.
- **The development deck is stored as counts, not a shuffled `Vec`.** Drawing
  type `i` with probability `count[i]/total` is distributionally identical to
  taking the top card off a uniformly shuffled deck, and avoids the heap.

## Non-goals

Recorded here so nobody adds them later without redesigning `LegalActions`:

- **Player-to-player trading.** The offer space is enormous and cannot be
  expressed in a fixed-width `LegalActions`. Catanatron's default game is
  maritime-only too.
- **Undo / unmake-move.**
- **A scalar `step()` across the PyO3 boundary.** A Python↔Rust traversal costs
  hundreds of ns; at ~0.08 µs per action that destroys the entire gain. The
  boundary is thick or it is pointless.
- **AlphaZero / neural networks.**

## Milestones

| # | Deliverable | Gate |
|---|---|---|
| M0 | Static tables + state struct | `size_of::<GameState>() <= 320`, `GameState: Copy` |
| M1 | Transition + legal action generation | property tests pass; `checks <= 2n + 24` |
| M2 | Random playout loop | **>= 2000 games/s on one core** |
| M3 | Differential replay vs Catanatron + KS | 100k games replayed, zero divergence |
| M4 | Value function + alpha-beta | move choice identical to Catanatron on 10k positions |
| M5 | PyO3 + rayon | 10k-game A/B in under 2 min on 8 cores |
| M6 | CMA-ES over the weights | first statistically significant improvement |

**M2 is the gate that matters.** If a simple playout does not reach 2000
games/s, the representation is wrong and no additional feature fixes it.

## Layout

```
crates/catan-core   the engine: tables, state, rules, generation, playout
crates/catan-cli    driver binary: playout, dump, size  (perf and flamegraph need a real binary)
```

## Running

```sh
cargo test --workspace              # debug-assertions on: check-ratio and generate==filter active
cargo test --workspace --release    # catches bugs that only exist without assertions
cargo run -p catan-cli --release -- size
cargo run -p catan-cli --release -- playout --games 10000 --seed 42
cargo bench -p catan-core
cargo test --profile bench -- --ignored --nocapture   # the M2 throughput gate

scripts/coverage.sh                 # 100% regions/functions/lines, twice: default and +bmi2
scripts/coverage-branches.sh        # the fourth number; needs a nightly toolchain
PROPTEST_UNPINNED=1 PROPTEST_CASES=1500 cargo test --release --test proptest_rules
```

### Coverage

`scripts/coverage.sh` requires `cargo llvm-cov` and the `llvm-tools` component,
and it gates **two** reports at 100% rather than one: the default build and
`-C target-feature=+bmi2`. Two, because a `cfg` arm a build does not compile is
not in that build's denominator — `counters.rs` has a `debug_assertions` counter
and a release stub, and `select_bit_u64` has a `pdep` arm and a portable one, and
no single build contains both halves of either pair. Merging the runs does not
work: `llvm-cov report` given objects whose coverage mappings disagree reports
`N functions have mismatched data` and discards the records rather than unioning
them, so the totals do not move. Measured, not assumed.

Branch coverage needs `-Zcoverage-options=branch`, which is nightly-only, so it
has its own script and its own toolchain rather than unpinning the project.

The property tests are **seeded**. They used to draw from the operating system,
so the same commit could be green on one run and red on the next — a merge gate
that is also a coin flip. `PROPTEST_UNPINNED=1` is what does the exploring, and
`PROPTEST_CASES` scales either.

Coverage is not the same claim as correctness, and the two are tracked
separately: `tests/rules_of_catan.rs` opens with a table of every rule this engine
models and the test that holds it, because an engine that charged two cards for a
settlement would be 100% covered and completely wrong.

Benchmark numbers are only comparable within a single runner class. Do not set
`target-cpu=native` in `.cargo/config.toml`: it silently invalidates every
baseline comparison, and on Zen 1/2 it selects a `pdep` path that is microcoded
and 6-100x slower than the portable fallback.
