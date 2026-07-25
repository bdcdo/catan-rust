# Measured performance

All numbers from one core of an Intel Xeon at 2.80 GHz (avx2 + bmi2),
`rustc 1.94.1`, `--profile bench` (fat LTO, one codegen unit). Reproduce with:

```sh
cargo test --profile bench --test throughput_gate -- --ignored --nocapture
cargo bench -p catan-core
```

Benchmark numbers are only comparable within a single runner class.

## M2 gate

| | measured | target | Catanatron (Python) |
|---|---:|---:|---:|
| random games/s | **8309** | 2000 | 26.2 |
| decisions/s | **8.02 M** | — | — |
| decisions/game | 966 | — | — |
| turns/game | 315.7 | — | ~334 |

`turns/game` is the sanity check, not a performance figure: it lands close to
Catanatron's published number for random agents, which is weak but real evidence
that the rules agree. `decisions/game` is the hidden variable behind games/s —
a rules bug that lengthens games looks exactly like a performance regression,
and the two want different diagnoses. Read it first when the gate fails.

## Where the time goes

`generate` (ns per call, one call per decision):

| position | ns |
|---|---:|
| setup settlement | 9.2 |
| setup road | 9.8 |
| roll | 9.3 |
| discard | 9.3 |
| move robber | 9.3 |
| main, turn 8 | 12.7 |
| main, turn 40 | 15.3 |
| main, turn 70 | 15.0 |

Flat across positions, and that is the point: the cost gates mean a late-game
state with a full board costs about the same as an empty one, because
unaffordable categories are never generated. A generate-and-filter engine would
show this number climbing with board occupancy.

`apply` (ns, by action kind):

| kind | ns | | kind | ns |
|---|---:|---|---|---:|
| road | 62.7 | | discard | 76.1 |
| roll | 61.2 | | buy_dev | 43.3 |
| settlement | 43.3 | | trade | 36.3 |
| city | 40.2 | | end_turn | 36.1 |
| robber | 40.0 | | knight | 35.1 |
| steal | 38.8 | | monopoly | 34.6 |

`road` and `roll` are the expensive ones for understandable reasons: a road
triggers the longest-road recompute, and a roll runs production across every
player.

Other primitives:

| | ns |
|---|---:|
| `GameState` copy (304 B) | 22.8 |
| `fingerprint` | 30.9 |
| `longest_road` recompute, busiest seat | 80.1 |
| `production::distribute` | 54.6 |
| `LegalActions::count` | 11.0 |

The copy figure is what makes the no-undo decision hold: search can copy at
every node instead of maintaining unmake logic. It is measured through two
`black_box` calls, which force a round trip to memory, so it is an upper bound
on what search will actually pay.

`longest_road` runs only on the two documented triggers — a road built, or an
opponent's settlement cutting a network with two or more roads meeting at that
vertex. If it ever appears in a profile, suspect the triggers before the
algorithm.

## `pdep`, and why `target-cpu=native` is banned

Selecting the k-th set bit of a mask, 256 selects with `k = popcount - 1`:

| build | `select_bit_u64` | portable fallback |
|---|---:|---:|
| default (baseline x86-64) | 2.94 µs | 2.92 µs |
| `-C target-cpu=x86-64-v3` | **0.17 µs** | 1.68 µs |

Two things follow.

The default build does **not** get `pdep`: `target_feature = "bmi2"` is off on
baseline x86-64, so both names compile to the same portable loop. That is why
the two columns tie in the first row. With BMI2 enabled, `pdep` is about **10x**
faster — 0.66 ns per select against 6.6 ns.

But it must be opted into explicitly and consistently, never through
`target-cpu=native`, for two separate reasons. Native builds make every
benchmark number incomparable to CI, and on Zen 1 and Zen 2 `pdep` is
microcoded and *slower* than the fallback it would replace — so the same flag
that buys 10x on this Xeon costs several-fold on a machine the flag was chosen
by. A `#[test]` asserts the two implementations agree on 10 000 random
`(mask, k)` pairs, so switching between them is safe.

Selection is not currently on the critical path at these throughputs, so the
default build stays portable. Revisit if a profile says otherwise.
