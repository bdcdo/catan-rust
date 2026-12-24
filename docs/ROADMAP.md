# Roadmap beyond M2: 4-player AI

The goal is a strong 4-player agent whose strength is measured honestly. Phase 1
of the AI work is **maritime trade only**. Issue #15 tracks progress; this file
holds the shape and the order.

**First, get this repository in order.** `catan-rust` has to be solid and tested
before anything is split out into another repository or announced.

## Where things stand

M0 to M2 are done: a 304-byte `Copy` state, generate-never-filter legality, and
random playouts far above the 2000 games/s gate ([README](../README.md)). The
arena and [the benchmark protocol](BENCHMARK.md) are the first pieces after it.

## Modules

Dependencies point only downwards.

```
python/catan_train        PyTorch training (#33)
        |
    catan-py              PyO3 VecEnv (#11)           catan-arena   evaluation, OSP (#32)
        |                                                  |
    catan-nn              native inference (#31)           |
        |                                                  |
    catan-bots            baselines, search (#26 #7 #8 #13)|
        |                                                  |
    catan-obs             events, beliefs, encoders (#30)  |
        |                                                  |
    catan-core            rules engine, zero runtime dependencies (#29, #20)
```

| Crate | Status | Holds |
|---|---|---|
| `catan-core` | exists | state, rules, generation, board |
| `catan-cli` | exists | playout and inspection binary |
| `catan-arena` | exists | paired-board duels, four-player comparisons, SPRT, ratings, Open Seat Protocol. Depends on `catan-core` only; seating the `catan-bots` searches is still to do |
| `catan-obs` | exists | `ObserverView`, `BeliefTracker`, `determinize()`, graph encoding; `Event` / `apply_observed` live in `catan-core` |
| `catan-bots` | exists | `Evaluator` (4-player vector value), alpha-beta, turn search, SO-ISMCTS and the baseline ladder, merged in #37 ([M4-bots.md](M4-bots.md)) |
| `catan-nn` | exists | inference for `MlpNet` and `BoardGNN` (`.ctnn`), no Python or GIL |
| `catan-py` | exists | thick `simulate()` and batched zero-copy `VecEnv` |
| `catanfish` | later, separate repository | agent and training experiments on top of the crates above |

Neural networks live in `catan-nn` and above; `catan-core` stays free of them.

## Order of work

Each phase ends at a gate.

### 1. Measurement

| Issue | Work |
|---|---|
| #22, #32 | protocol and arena |
| #20 | observation view (`catan-obs`, merged in #36). `Policy` still receives the whole state, so nothing enforces its use |
| #29 | random boards, no adjacent 6 and 8, the 12 board symmetries (merged in #34) |
| #26 | opponent ladder: random, weighted, value function, alpha-beta |

**Gate:** the permutation-invariance test of #20 is green for every policy, and a
ladder is published with board-level intervals.

### 2. Observation and search (System 2)

| Issue | Work |
|---|---|
| #30 | event log, belief tracking, graph observations |
| #7, #8, #9 | value function, alpha-beta, identity with Catanatron on 10k positions |
| #13 | turn search and SO-ISMCTS with belief-based determinization |

**Gate:** search beats the alpha-beta baseline at equal time per move, by SPRT.
The reference opponent of [BENCHMARK.md](BENCHMARK.md#ranking) is frozen here.

### 3. Learning (System 1, then both)

| Issue | Work |
|---|---|
| #10, #11 | parallel games, Python bridge |
| #31 | native inference, so learned agents play in the arena |
| #33 | imitation, then PPO, then expert iteration; speedrun tracks T-1 to T-3 |

**Gate:** a trained agent beats the phase 2 reference in an inference track, by
SPRT.

### 4. `catanfish`

Split out once phases 1 to 3 hold, the crate boundaries have stopped moving, and
there is a frozen reference that an outside contributor can reproduce.

### Alongside

#5, #6, #25 (differential replay against Catanatron and human games), #12
(CMA-ES), #14, #21, #23, #24 (profiling, fuzzing, cross-engine throughput, a
record of negative results).

## Known gaps

Found while building the arena; each belongs in `catan-core`.

- **Harbor positions.** `catan-core` spaces harbors 3-3-4 from coastline edge 0,
  which matches the classic board under none of its twelve symmetries (six of
  nine harbors coincide at best). The arena moves them (`board.rs`), so a policy
  trained on core boards meets a slightly different coast. Fix in core.
- **Dice.** The roll's two faces are not exposed, and dice share a generator with
  steals and development cards. The arena rolls its own stream and repeats the
  three lines of `apply` that resolve a roll, held to the engine by a test.
- **Discard order** starts at the player on turn; the Open Seat Protocol starts
  at the lowest seat.
