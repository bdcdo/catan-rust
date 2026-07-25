# Measured performance

Everything down to [after the review pass](#after-the-review-pass) is from one
core of an Intel Xeon at 2.80 GHz (avx2 + bmi2), `rustc 1.94.1`,
`--profile bench` (fat LTO, one codegen unit). Reproduce with:

```sh
cargo test --profile bench --test throughput_gate -- --ignored --nocapture
cargo bench -p catan-core
```

Benchmark numbers are only comparable within a single runner class. **The
sections below are two separate measurement sessions on two different
machines**, and their absolute numbers must not be compared across the divide.
Each session is internally interleaved, so the before/after *within* a section
is real.

Two columns appear through the first half: **M2** is the state at the M2 gate,
**now** is after the review pass that gated the victory-point refresh and
narrowed the production payout. The second half, [after the review
pass](#after-the-review-pass), was measured later on a 2.10 GHz Xeon.

Every build described here plays **byte-identical games** — same
`decisions/game`, same `turns/game`, same per-seat win rates, same phase
histogram over 20 000 games. None of the changes alter a rule.

## M2 gate

| | M2 | now | target | Catanatron (Python) |
|---|---:|---:|---:|---:|
| random games/s | 8309 | **9350** | 2000 | 26.2 |
| decisions/s | 8.02 M | **9.35 M** | — | — |
| decisions/game | 965.8 | 965.8 | — | — |
| turns/game | 315.7 | 315.7 | — | ~334 |

Throughput is the mean of five interleaved 50 000-game runs of each build;
every round favoured `now`, with no overlap between the two ranges
(8.04–8.40 M against 9.00–9.64 M). That is **+15%**.

`turns/game` is the sanity check, not a performance figure: it lands close to
Catanatron's published number for random agents, which is weak but real evidence
that the rules agree. `decisions/game` is the hidden variable behind games/s —
a rules bug that lengthens games looks exactly like a performance regression,
and the two want different diagnoses. Read it first when the gate fails. It is
also the guard on this table: a speedup that moves it has changed a rule.

## Where the time goes

`generate` (ns per call, one call per decision):

| position | M2 | now |
|---|---:|---:|
| setup settlement | 9.2 | 8.9 |
| setup road | 9.8 | 9.6 |
| roll | 9.3 | 9.4 |
| discard | 9.3 | 9.4 |
| move robber | 9.3 | 9.3 |
| main, turn 8 | 12.7 | **11.4** |
| main, turn 40 | 15.3 | 15.9 |
| main, turn 70 | 15.0 | 15.5 |

Flat across positions, and that is the point: the cost gates mean a late-game
state with a full board costs about the same as an empty one, because
unaffordable categories are never generated. A generate-and-filter engine would
show this number climbing with board occupancy.

Turn 8 is the one that moved, and it is the one the cost gates had missed:
maritime trade used to scan all five bank stocks before asking whether the
player could give anything away. An early-game hand can afford nothing, so those
five checks always produced zero actions. Asking the hand first restores the
rule the rest of the file already followed.

`apply` (ns, by action kind). These are measured through two `black_box` calls,
so each carries roughly a `GameState` copy of fixed overhead:

| kind | M2 | now | | kind | M2 | now |
|---|---:|---:|---|---|---:|---:|
| road | 62.7 | 62.6 | | discard | 76.1 | **58.6** |
| roll | 61.2 | **41.8** | | buy_dev | 43.3 | 44.3 |
| settlement | 43.3 | 46.6 | | trade | 36.3 | **19.0** |
| city | 40.2 | 38.9 | | end_turn | 36.1 | 34.8 |
| robber | 40.0 | **22.0** | | knight | 35.1 | 34.9 |
| steal | 38.8 | **25.6** | | monopoly | 34.6 | **19.1** |

The kinds that halved are exactly the ones that cannot change the score. Every
`apply` used to end by recomputing all four players' victory points; now it does
so only after the kinds that can move a point — settlement, city, road (via
longest road), buy_dev (the card may be a victory point) and knight (largest
army). At this point end_turn was on that list too, on the grounds that a new
owner may already be on ten; the section below is about why it does not belong
there. Rolling, trading,
discarding, moving the robber, stealing, monopoly and year of plenty move
resources and phases around and cannot touch a single point.

That is worth the branch because of how the decisions are actually spread:

| phase | share of decisions |
|---|---:|
| main | 52.4% |
| roll | 32.7% |
| move robber | 6.5% |
| steal | 3.8% |
| discard | 2.2% |
| setup | 1.6% |
| dev-card phases | 0.8% |

Roll alone is a third of every game, and roll is one of the kinds that cannot
score. The safety net is that the property suite re-derives every player's total
at every decision of every game, so a missing entry in that list fails loudly
rather than producing a subtly wrong game.

`road` did not move, and that is expected: it triggers the longest-road
recompute, which dominates everything else in it.

Other primitives:

| | M2 | now |
|---|---:|---:|
| `GameState` copy (304 B) | 22.8 | 21.9 |
| `fingerprint` | 30.9 | 30.7 |
| `longest_road` recompute, busiest seat | 80.1 | 80.6 |
| `production::distribute` | 54.6 | **42.8** |
| `LegalActions::count` | 11.0 | 10.4 |
| static topology tables (bytes) | 4384 | **3232** |

`distribute` used to run its payout pass over all five resources. A roll turns
at most two hexes, so at most two resources are ever owed; it now carries a mask
of what actually came out and iterates that, with `owed` transposed to
`[resource][player]` so each pass reads four adjacent bytes instead of striding.

The static-table figure fell because `EDGE_ADJACENT` was dropped: it is one OR
away from `INTERSECTION_EDGE_MASK` and is now a `const fn`, which folds at every
call site exactly as the array did. No runtime effect — it is 1152 bytes of the
same fact held in a second place.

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

## After the review pass

A later session on a **different runner** — one core of an Intel Xeon at
2.10 GHz — so nothing in this section is comparable to the numbers above. It is
internally interleaved and self-consistent.

The build it compares against is the merge of the review pass, i.e. the `now`
column above. Games stay byte-identical: `decisions/game` 965.8 and `turns/game`
315.7 are unchanged, which is the guard that no rule moved.

| | before | after |
|---|---:|---:|
| random games/s | 10 627 | **11 074** |
| `apply/end_turn` | 37.7 ns | **25.1 ns** |
| `playout/random_4p_games` | 5.91 ms | **5.60 ms** |

Ten interleaved 50 000-game runs of each build. Every round favoured the new
one, with no overlap between the ranges (10 373–10 763 against 10 824–11 192):
**+4.2%**.

Almost all of it is one line. `apply` used to end a turn by recomputing all four
players' victory-point totals, on the grounds that the turn owner changes and
only the owner can win. The first half of that is true and the second does not
follow: `end_turn` changes *who* the owner is, not what anyone holds. Every
cached `vps` is already current, because every path that moves a victory-point
component — a settlement or city, a drawn victory-point card, largest army,
longest road from a road built or a network cut — is one of the kinds
`changes_score` lists and refreshes on the spot. The recompute was a provable
no-op, and a one-byte comparison replaces it.

It is worth 12.6 ns, and `end_turn` is about a third of every game — 316 turns
against 970 decisions — so it is roughly four of the five nanoseconds per
decision this pass saves. The rest is `LegalActions::count` and
`LegalActions::select` no longer doing the same six popcounts twice on every
decision.

### Measured and rejected

Two ideas that looked right and were not. Recorded so the next person does not
spend the afternoon re-deriving them.

**Skipping a producing hex that nobody has built on.** `distribute` runs all
four players through four ANDs and four popcounts per producing hex, and most
hexes are bare for much of a game, so gating on `corners & occupied == 0` looked
free. It measures at nothing: 11 184 against 11 191 games/s, ranges fully
overlapping. A roll turns at most two hexes, so the gate saves at most two
four-player passes and costs a branch on every hex that does produce. The idea
also makes `distribute` depend on `occupied` being current, which is a real
coupling to pay for a non-effect.

**Narrowing the longest-road DFS.** `apply/road` at 59.7 ns is the most
expensive kind by a wide margin, which makes the DFS look like the target. It
is not: a game builds at most 60 roads and 20 settlements against 970 decisions,
so the whole recompute is on the order of 2% of total time. The microbenchmark
is measuring a rare event. If it ever does matter, the cut is that a player's
longest road is monotone between cuts, so on building edge `e` the new length is
`max(old, longest path through e)` — a DFS from the two ends of `e` rather than
from every vertex in `road_ends`.

### Eliding forced positions: measured at zero

An earlier draft of this file claimed that auto-rolling — not treating a forced
`Phase::Roll` as a decision — would remove ~30% of all decisions and be "worth
far more than everything above put together". **That was wrong, and the mistake
is worth keeping written down**: it confused the share of *decisions* with the
share of *time*.

It has since been implemented and measured. Six interleaved 50 000-game rounds
of the build before and after are statistically indistinguishable — 11 124
against 11 033 games/s, ranges fully overlapping. **Zero.**

The reason is structural. There is no way to know a position is forced without
generating it, and once `generate` has run, `counts`, `select_with` and `apply`
all still run too. The only work that disappears is a policy call that returns 0
and two counter increments. Elided positions are the *cheapest* in the game, and
the expensive half of each one survives.

Two things it did buy. The Catanatron comparison was never at risk: `turns/game`
is counted from `s.turn`, not from decisions, so 315.7 against their ~334 stands
either way. And the split revealed what was previously invisible:

| phase | actions | of which forced |
|---|---:|---:|
| roll | 6 399 132 | **93.2%** |
| main | 10 107 760 | **49.8%** |
| steal | 738 529 | 84.2% |
| road building | 62 206 | 6.5% |
| move robber, year of plenty, monopoly, setup | — | 0% |

**60% of the positions in this engine are forced** — `decisions/game` 970.0
against `actions/game` 970.0 → 388.6. Half of all `Main` positions offer nothing
but `end_turn`, which nobody had measured. At M4 each of those 581 positions per
game is a search node that need not exist: an allocation, a 304-byte copy, and a
selection and backprop traversal. That is where it pays, and a playout has no
node to save.

The lesson for the next candidate: a change that removes *decisions* is a
modelling change until a measurement says otherwise. Only a change that removes
`generate` or `apply` calls can remove time.

Two other levers are untouched and worth naming: profile-guided optimisation,
which is the usual next ~10% on a workload this branchy, and running games
across cores — `play_many` is single-threaded because the M2 gate is defined on
one core, not because anything in the engine resists it.
