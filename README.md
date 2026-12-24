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
have to branch at. 57% of positions are forced — rolling is 94% forced and half
of all `Main` positions offer nothing but `end_turn` — so `actions/game` is
1180.5 against `decisions/game` 508.2. Engine work tracks actions; search work
tracks decisions. Hang a rules-bug check on `actions/game`: `decisions/game`
moves when the model changes what counts as a choice, without a rule having
moved at all.

The rule is uniform: one legal action is not a choice, in any phase. `Discard`
used to be carved out of it, because the engine picked the cards and counting
the position as forced would have hidden that. The player picks them now.

### Legality checks per generated position

The second metric, and the one that catches the failure mode that sank the one
prior Rust port we measured: it performed 362 legality checks to produce 4.3
legal actions, an 84x waste, because it generated everything and filtered.

A **check** is one evaluation of an instrumented predicate helper
(`can_afford`, `is_free_vertex`, `has_dev`, `trade_rates`, ...), each of which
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

M0 through M2 are done. One core, Intel Xeon at 2.80 GHz, 20 000 games at
seed 1 (`catan-cli playout --games 20000 --seed 1 --ports shifted`, the port
layout in force when these were measured):

| | measured | gate | Catanatron |
|---|---:|---:|---:|
| `size_of::<GameState>()` | **304 B** | <= 320 B | 58 µs to copy |
| random games/s | **8268** | >= 2000 | 26.2 |
| actions/s | **9.76 M** | — | — |
| decisions/s | **4.20 M** | — | — |
| turns/game | 360.2 | — | ~334 |

`turns/game` is the number that survives every change to the decision model,
which is why the Catanatron comparison hangs on it rather than on `actions/game`
or `decisions/game`. It sat at 313.3 until the M3 decision model, and the 15%
move is accounted for in [PERF.md](PERF.md#the-m3-decision-model-changed-the-denominators):
the engine used to pick every player's discards for them, which is a small piece
of competent play that a random bot no longer gets for free.

Games/s figures recorded before that commit are not comparable to it — the same
change took `actions/game` from 960.7 to 1180.5. Compare `actions/s`.

`play_many` also builds fresh policies per game (rather than reusing one policy
array across a batch), so game *i* of a batch is identical to running
`play_game(seed + i, ..)` on its own.

Full numbers and the profile breakdown are in [PERF.md](PERF.md); the decision
model itself, and what it may and may not share with Catanatron, is in
[docs/M3-adapter.md](docs/M3-adapter.md).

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
  expressed in a fixed-width `LegalActions`. Catanatron carries the action types
  but its `generate_playable_actions` never emits them, so its default game is
  maritime-only too — checked at `d3f4ad05`, not assumed.
- **Undo / unmake-move.**
- **A scalar `step()` across the PyO3 boundary.** A Python↔Rust traversal costs
  hundreds of ns; at ~0.08 µs per action that destroys the entire gain. The
  boundary is thick or it is pointless.
- **Training networks in Rust.** Training is Python's job; `catan-nn` only runs
  exported weights.

## Milestones

| # | Deliverable | Gate |
|---|---|---|
| M0 | Static tables + state struct | `size_of::<GameState>() <= 320`, `GameState: Copy` |
| M1 | Transition + legal action generation | property tests pass; `checks <= 2n + 24` |
| M2 | Random playout loop | **>= 2000 games/s on one core** |
| M3 | Differential replay vs Catanatron + KS | 100k games replayed, zero divergence |
| M4 | Value function + alpha-beta | move choice identical to Catanatron on 10k positions ([the ply convention that makes this reachable](docs/M3-adapter.md#9-a-catanatron-ply-is-one-of-our-actions-not-one-of-our-decisions)) |
| M5 | PyO3 + rayon | 10k-game A/B in under 2 min on 8 cores |
| M6 | CMA-ES over the weights | first statistically significant improvement |

**M2 is the gate that matters.** If a simple playout does not reach 2000
games/s, the representation is wrong and no additional feature fixes it.

## Layout

```
crates/catan-core   the engine: tables, state, rules, generation, playout
crates/catan-cli    driver binary: playout, dump, size  (perf and flamegraph need a real binary)
crates/catan-obs    what one seat can know: view, card counting, determinization, GNN features
crates/catan-bots   evaluator, search and the bots by name; their ladder is in docs/M4-bots.md
crates/catan-nn     pure-Rust inference for `.ctnn` checkpoints (FORMAT.md is the contract)
crates/catan-py     the Python extension: batched VecEnv and parallel playouts
crates/catan-arena  4-player evaluation: paired boards, SPRT, ratings, Open Seat Protocol
docs/               design decisions that outlive the code that implements them
```

A bot never sees the `GameState`, which holds every seat's cards: the engine's
`Policy` is handed a `PlayerView`, a borrow of the state that answers only for
what its seat may see. In `catan-obs`, `ObserverView` is that view as a value,
`BeliefTracker` counts cards from the log `rules::apply_observed` produces,
`determinize` samples a full state for search and `encode` fills the tensors.

How strength is measured is [docs/BENCHMARK.md](docs/BENCHMARK.md); what comes
next is [docs/ROADMAP.md](docs/ROADMAP.md).

## Python

```sh
pip install maturin numpy
maturin develop --release --manifest-path crates/catan-py/Cargo.toml   # inside a venv
```

```python
import numpy as np, catan_py

# 1024 games, one seat each driven from here; the rest advance inside Rust.
env = catan_py.VecEnv(1024, seed=0, opponents=["value", "mcts:iterations=200", "league/v3.ctnn"])
obs, info = env.reset()
while training:
    actions = policy(obs["flat"], obs["action_mask"])   # int64, one per env
    obs, reward, done, info = env.step(actions)         # same arrays, refilled

catan_py.simulate_batch(["a.ctnn", "b.ctnn", "alphabeta:depth=3", "value"], 100, seed=1)

# IS-MCTS for the seat to act in each game: visit counts over the 296 actions.
visits = env.search(simulations=600, evaluator="heuristic")   # or "net.ctnn", or a callable
```

The boundary is crossed once per batch of decisions, with the GIL released
inside. `catan_py.pyi` documents every array. Games finish and restart on their
own, on a freshly shuffled board with the lineup dealt to new seats. For
training, `board="random_tokens"` also shuffles the number tokens.

A seat played in Rust is any `catan-bots` bot by name (`first`, `random`,
`weighted`, `value`, `alphabeta`, `turn`, `mcts`), optionally with a search
budget (`"turn:node_budget=200"`), or a checkpoint. `("mcts:iterations=100",
"net.ctnn")` seats IS-MCTS judged by that checkpoint. The same seed gives the
same games on any number of threads, so a wall-clock budget is refused.

The nine harbors sit where the classic board has them. `ports="shifted"` (in
`VecEnv` and `simulate_batch`; `--ports shifted` in `catan-cli` and in
`catan-arena`'s `duel`, `sprt` and `compare`) moves that ring three coastal edges
forward, on any board.

`crates/catan-py/bench.py`, on a shared 4-vCPU AMD EPYC VM:

| what | measured |
|---|---:|
| 10 000 random games, 1 / 4 threads | 0.7–0.9 s / 0.24–0.26 s |
| 10 000 `value` games, 1 / 4 threads | 17–19 s / 4.4–5.8 s |
| `VecEnv` agent decisions/s, random opponents | 270k–420k |
| `VecEnv` agent decisions/s, `value` opponents | 38k–58k |
| `VecEnv` agent decisions/s, `alphabeta` opponents | 5k–8k |
| `VecEnv` agent decisions/s, `turn` / `mcts` opponents | 0.9k–1.5k / 0.5k–0.75k |
| `VecEnv` agent decisions/s, MLP 256x2 opponents | 28k–51k |
| `VecEnv` agent decisions/s, GNN 64x6 opponents | 4.7k–6k |

Checkpoint opponents are bounded by the CPU forward pass, so a league of GNNs is
some 50x slower than random opponents; `turn` and `mcts` at their default budgets
are slower still. 8 cores were not available to measure.
The rows were not all measured in one session: see [PERF.md](PERF.md) for the
checkpoint ones.

## Running

```sh
cargo test --workspace              # debug-assertions on: check-ratio and generate==filter active
cargo test --workspace --release    # catches bugs that only exist without assertions
cargo run -p catan-cli --release -- size
cargo run -p catan-cli --release -- playout --games 10000 --seed 42
cargo bench -p catan-core
cargo test --profile bench -- --ignored --nocapture   # the M2 throughput gate

PROPTEST_UNPINNED=1 PROPTEST_CASES=1500 cargo test --release --test proptest_rules
```

### Testing

The property tests are **seeded** by default so CI is reproducible (`PROPTEST_UNPINNED=1`
explores fresh seeds, and `PROPTEST_CASES` scales case counts). `tests/rules_of_catan.rs`
tracks every rule this engine models against the test that verifies it, and CI runs the
suite both on the default target and with `-C target-feature=+bmi2` so `_pdep_u64` is
actually compiled and cross-checked.

Benchmark numbers are only comparable within a single runner class. Do not set
`target-cpu=native` in `.cargo/config.toml`: it silently invalidates every
baseline comparison, and on Zen 1/2 it selects a `pdep` path that is microcoded
and 6-100x slower than the portable fallback.

### Benchmarks in CI

`.github/workflows/bench.yml` runs two jobs on every push to `main` and every
pull request. Both block on `main` and only report on a pull request.

- **`gate`** is the absolute floor: 1200 games/s, with no stalemate and
  `actions/game` inside its band.
- **`criterion`** asks whether `catan-core` got slower. On one machine it builds
  the base (`main` before the push, or the pull request's target; a manual run
  takes the last commit's parent) and the head,
  runs each benchmark 20 times a side in alternation, keeps each side's fastest
  and fails over 1.30x.

The target is that a red `bench` on `main` means the code changed speed, not that
it landed on a different runner. It is done when all of this holds:

- [x] No figure is compared across runs, and nothing is carried between them.
- [x] The same code, run repeatedly, raises no alert: 12 runs on 6 CPU
      models, largest ratio 1.09x.
- [x] Real changes to `catan-core` that did not slow it raise none: the merges of
      #34, #36, #38, #47 and #48, replayed in 7 runs, largest ratio 1.18x.
- [x] A deliberate slowdown is flagged: refreshing the score after every action
      in `apply`, flagged in 3 of 3 runs, up to 1.79x.
- [x] A run that compares nothing fails, and a benchmark that only one side has
      is listed.
- [x] Every push to `main` is measured: only pull request runs cancel each other.

Known limits:

- Anything under 1.30x passes, and each push is compared only with the one
  before, so small slowdowns can add up unseen.
- A microbenchmark can move without its source changing, because the compiler
  lays the new binary out differently. Read a lone alert next to `playout`.
- `apply/*`, `production/distribute` and `state/copy` run about 1.5x slower in
  some processes than in others. A side whose 20 processes all draw the slow
  case would raise a false alert; that should be rare, not impossible.
- The converse: the slowdown above costs `playout` only 7%, and it is the
  microbenchmarks that catch it.
- Each side runs its own benchmarks on positions from a seeded game. A change to
  the benchmarks, the rules or board generation makes the base and the head time
  different work, and longer games move `playout/random_4p_games`. A position
  the game never reaches is skipped without notice: since the ports moved (#46),
  that is `apply/city`.
- A red run is not repeated: the next push is compared with the slow code, so
  somebody has to act on the first one.
- Only `catan-core` is measured. CI does not run the `catan-bots` and `catan-nn`
  benchmarks.
- Runners do 9000 to 14 000 games/s, so the gate's floor only trips on a slowdown
  of about 8x.

## License

MIT ([LICENSE](LICENSE)), with one exception. These files are ported from
[Catanatron](https://github.com/bcollazo/catanatron) and stay under its licence,
GPL-3.0-or-later ([text](LICENSES/GPL-3.0-or-later.txt)); each says so in an SPDX
header:

- `crates/catan-bots/src/eval/features.rs`
- `crates/catan-bots/src/eval/value.rs`
- `crates/catan-bots/tests/catanatron.rs`
- `crates/catan-bots/tests/catanatron/dump.py`

`catan-bots` compiles in the two under `src/`, so redistributing anything that
links that crate has to follow the GPL. `catan-py` links it, for its Rust seats
and `VecEnv.search`, and `catan-arena` links it to seat its bots: a built
extension or `catan-arena` binary that is passed on to others is under
GPL-3.0-or-later. No other crate here depends on it.
