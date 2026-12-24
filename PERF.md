# Measured performance

All of it is one core, `rustc 1.94.1`, `--profile bench` (fat LTO, one codegen
unit). Reproduce with:

```sh
cargo run -p catan-cli --release -- playout --games 20000 --seed 1 --ports shifted
cargo test --profile bench --test throughput_gate -- --ignored --nocapture
cargo bench -p catan-core
```

Every game count below was measured with the ports in the layout now called
`shifted`, the only one there was then. `playout` deals the classic positions
unless told `--ports shifted`, and the two play different games. The throughput
gate and the benches play the default board, so they are on classic ports now.

Benchmark numbers are only comparable within a single runner class, and this
file holds **four separate measurement sessions on different machines**.
Their absolute numbers must not be compared across the divide. Each session is
internally interleaved, so the before/after *within* a section is real.

The machines are named rather than described, because two of them are Xeons
at the same 2.80 GHz and are not the same box. A clock speed is not an identifier.

| section | machine | what it is |
|---|---|---|
| [where it stands today](#where-it-stands-today) and [the M3 decision model](#the-m3-decision-model-changed-the-denominators) | **box C** — Xeon 2.80 GHz, 4 cores | this commit, against its parent |
| [M2 gate](#m2-gate) through [`pdep`](#pdep-and-why-target-cpunative-is-banned) | **box B** — Xeon 2.80 GHz, avx2 + bmi2 | **M2**, the state at the gate, against **after review**, the pass that gated the victory-point refresh and narrowed the production payout |
| [after the review pass](#after-the-review-pass) onward | **box A** — Xeon 2.10 GHz | the end-of-turn refresh, and everything up to the M3 model |
| [the networks on the CPU](#the-networks-on-the-cpu) | **box D** — AMD EPYC, and an Apple A18 Pro | `catan-nn`, against its parent |

The two historical sessions predate the split of `decisions` into `actions`
(every applied action, the engine-work denominator) and `decisions` (positions a
search would branch at). What they measured is `actions`, and their tables say
so; only [where it stands today](#where-it-stands-today) reports both.

**Everything before the M3 decision model is denominated in the old model.**
`actions/game` went 960.7 → 1180.5 and `turns/game` 313.3 → 360.2 when the
discard and the trade rate went back to the player, so any games/s figure above
that line is measuring shorter games as well as a different engine. Compare
`actions/s` across that divide, never `games/s`.

Most builds described here play **byte-identical games** — same `actions/game`,
same `turns/game`, same per-seat win rates. Three do not, and each says so where
it appears: not consulting the policy in a forced position shortens the policy's
random stream, the double-discard fix is a rules change, and so is the M3
decision model. Outside those, a performance change that moves `actions/game`
has moved a rule and is a bug.

## Where it stands today

Measured at this commit, on one core of **box C** — a third machine, not either
of the two below, and in particular not box B despite sharing its clock.
Reproduce with `catan-cli playout --games 20000 --seed 1 --ports shifted`.

| | measured | target | Catanatron (Python) |
|---|---:|---:|---:|
| random games/s | **8268** | 2000 | 26.2 |
| actions/s | **9.76 M** | — | — |
| decisions/s | **4.20 M** | — | — |
| actions/game | 1180.5 | — | — |
| decisions/game | 508.2 | — | — |
| turns/game | 360.2 | — | ~334 |

`actions/game` is the hidden variable behind games/s — a rules bug that
lengthens games looks exactly like a performance regression, and the two want
different diagnoses. Read it first when the gate fails, and read `actions`
rather than `decisions`: eliding forced positions moves `decisions/game` without
a rule having moved, which is why the gate's rules-bug band is on actions.

`turns/game` is the sanity check rather than a performance figure, and it is the
one figure counted from `s.turn` rather than from anything the decision model
touches. It used to sit at 313.3 against Catanatron's published ~334 for random
agents. It is now 360.2, on the other side, and the next section is why — the
short version is that the engine used to play a small part of every player's
turn for them.

## The M3 decision model changed the denominators

Two rules changes landed together: the discard became one action per card chosen
by the player, and maritime trade started emitting every rate the player holds
rather than only the best. Both are argued in [docs/M3-adapter.md](docs/M3-adapter.md).
Both change games on purpose, so they were measured one at a time, 20 000 games
at seed 1 on the same machine in the same session:

| | parent | + per-card discard | + all trade rates |
|---|---:|---:|---:|
| actions/game | 960.7 | 1149.8 | **1180.5** |
| decisions/game | 384.5 | 503.9 | **508.2** |
| turns/game | 313.3 | 348.2 | **360.2** |

**The discard accounts for four fifths of the move in game length**, and it is
not a rules bug. `choose_discard` took cards off the largest stack, which
preserves hand diversity — and a random bot needs one of each to afford a
settlement. The engine was quietly playing that part of every turn competently
on the policy's behalf. Removing it makes a random bot actually random, so it
wins more slowly, so games run longer. The middle column is the price of the
engine no longer playing for the player.

The trade widening adds the remaining 12 turns for a related reason: a uniform
policy over three times as many trade actions trades three times as often, at
worse rates. That has a consequence for #6 rather than for this file — our
random bot is no longer Catanatron's random bot, and the KS comparison has to
account for it.

Engine work itself barely moved. Five interleaved 50 000-game runs of each
build, alternating:

| | parent | this commit |
|---|---:|---:|
| actions/s, mean | 10.16 M | **9.90 M** |
| range | 10.07–10.28 M | 9.67–10.10 M |

**−2.6%**, with every round favouring the parent and the two ranges touching at
one point. Both causes are structural and expected: `generate` composes three
rate masks in `Phase::Main` where it composed one, and `LegalActions` went from
48 to 64 bytes, which every action now zeroes and copies. Neither is worth
chasing — this is the cost of two categories getting bigger, not of a slow path.

This commit's `actions/s` reads 9.90 M here and 9.76 M in [where it stands
today](#where-it-stands-today), a 1.4% spread between a 50 000-game run and a
20 000-game one on the same box. Neither is wrong; run length is simply part of
the configuration. **Take the A/B numbers from this table and the standing
numbers from that one, and never mix a figure from one with a figure from the
other** — the derivation below is the one place they are mixed, and it is why the
percentages there are approximate.

Note what *cannot* be read off this: `games/s` fell roughly 10 600 → 8268, or 22%,
and almost all of it is the 23% more actions each game now takes. (The 10 600 is
derived, not measured: 10.16 M / 960.7 from the parent column above. Doing it
consistently inside the A/B — 9.90 M / 1180.5 = 8386 against 10 576 — gives −21%,
the same story to within a point.) That is the exact confusion `actions/game`
exists to prevent, on the one commit where the denominator legitimately moved.

### Where the positions are now

20 000 games at seed 1, printed by `catan-cli playout` — a number in a document
that nothing can regenerate is a number nobody can check:

| phase | actions | share | decisions | share | of which forced |
|---|---:|---:|---:|---:|---:|
| main | 11 617 418 | 49.2% | 5 779 658 | 56.9% | 50.3% |
| roll | 7 280 860 | 30.8% | 433 747 | 4.3% | **94.0%** |
| discard | 1 991 389 | 8.4% | 1 937 153 | 19.1% | 2.7% |
| move robber | 1 403 500 | 5.9% | 1 403 500 | 13.8% | 0% |
| steal | 837 218 | 3.5% | 134 325 | 1.3% | 84.0% |
| setup | 320 000 | 1.4% | 320 000 | 3.1% | 0% |
| dev-card phases | 159 548 | 0.7% | 154 933 | 1.5% | 2.9% |
| **all** | **23 609 933** | 100% | **10 163 316** | 100% | **57.0%** |

Discard is the row that moved, from 2.1% of actions to 8.4%, and from a
placeholder to the second-largest source of real decisions. 2.7% of discards are
forced, which is a player down to one resource with cards still owed.

The forced share overall fell 60.0% → 57.0% for the same reason: the new
positions are mostly genuine choices.

## M2 gate

Historical, from the first session (2.80 GHz box). **M2** is the state at the M2
gate, **after review** is the pass that gated the victory-point refresh and
narrowed the production payout. Both predate the actions/decisions split, so
what they called `decisions` is what is now called `actions`.

| | M2 | after review | target | Catanatron (Python) |
|---|---:|---:|---:|---:|
| random games/s | 8309 | **9350** | 2000 | 26.2 |
| actions/s | 8.02 M | **9.03 M** | — | — |
| actions/game | 965.8 | 965.8 | — | — |
| turns/game | 315.7 | 315.7 | — | ~334 |

Throughput is the mean of five interleaved 50 000-game runs of each build; every
round favoured the later build, with no overlap between the two ranges. That is
**+12.5%** on games/s. The actions/s row is `games/s × actions/game`, derived
rather than separately measured — which is why it must not be quoted as an
independent confirmation.

## Where the time goes

`generate` (ns per call, one call per **action** — a forced position still has
to be generated to be discovered as forced):

| position | M2 | after review |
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

| kind | M2 | after review | | kind | M2 | after review |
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

That is worth the branch because of how the **actions** are actually spread —
every `apply` pays the refresh, forced or not, so actions and not decisions is
the denominator that decides whether the branch is worth having:

| phase | share of actions |
|---|---:|
| main | 52.1% |
| roll | 33.0% |
| move robber | 6.5% |
| steal | 3.8% |
| discard | 2.1% |
| setup | 1.7% |
| dev-card phases | 0.8% |

Roll alone is a third of every game, and roll is one of the kinds that cannot
score. The safety net is that the property suite re-derives every player's total
at every action of every game, so a missing entry in that list fails loudly
rather than producing a subtly wrong game.

`road` did not move, and that is expected: it triggers the longest-road
recompute, which dominates everything else in it.

Other primitives:

| | M2 | after review |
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

That last sentence was over-stated until the `bmi2` job in `ci.yml` existed.
`select_bit_u64` is `cfg`-gated, so on a default build *both names in that test
resolve to the portable loop* — it compared the fallback against itself and could
not have detected a divergence. No job compiled the `pdep` arm, so neither the one
`unsafe` block in the crate nor the test that guards it appeared in any binary CI
produced. There is now a job that builds and tests the whole workspace with
`-C target-feature=+bmi2`, so the `pdep` path is actually compiled and checked
against the portable fallback in CI.

Selection is not currently on the critical path at these throughputs, so the
default build stays portable. Revisit if a profile says otherwise.

## After the review pass

A later session on a **different runner** — one core of an Intel Xeon at
2.10 GHz — so nothing in this section is comparable to the numbers above. It is
internally interleaved and self-consistent.

The build it compares against is the merge of the review pass, i.e. the
`after review` column above. Games stay byte-identical: `actions/game` 965.8 and
`turns/game` 315.7 are unchanged, which is the guard that no rule moved.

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
against 970 actions — so it is roughly four of the five nanoseconds per action
this pass saves. The rest is `LegalActions::count` and `LegalActions::select` no
longer doing the same six popcounts twice on every action.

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
is not: a game builds at most 60 roads and 20 settlements against 970 actions,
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

Over 20 000 games at seed 1, from `catan-cli playout`, which prints this table
directly — a number in a document that nothing can regenerate is a number nobody
can check:

| phase | actions | share | decisions | of which forced |
|---|---:|---:|---:|---:|
| main | 10 016 119 | 52.1% | 5 025 365 | **49.8%** |
| roll | 6 340 930 | 33.0% | 428 611 | **93.2%** |
| move robber | 1 244 841 | 6.5% | 1 244 841 | 0% |
| steal | 730 797 | 3.8% | 113 932 | 84.4% |
| discard | 403 437 | 2.1% | 403 437 | 0% |
| setup | 320 000 | 1.7% | 320 000 | 0% |
| dev-card phases | 158 483 | 0.8% | 154 621 | 2.4% |
| **all** | **19 214 607** | 100% | **7 690 807** | **60.0%** |

**60% of the positions in this engine are forced**: `actions/game` 960.7 against
`decisions/game` 384.5. Half of all `Main` positions offer nothing but
`end_turn`, which nobody had measured. At M4 each of those ~576 positions per
game is a search node that need not exist: an allocation, a 304-byte copy, and a
selection and backprop traversal. That is where it pays, and a playout has no
node to save.

`Discard` shows 0% forced despite always having exactly one legal action. That
was the deliberate carve-out in `sim::is_decision`: which cards go was decided
inside `apply`, and counting the position as forced would have hidden that M3
had to turn it into a real choice.

> **Superseded.** M3 did turn it into a real choice — one action per card — so
> the carve-out is gone and `is_decision` is uniform again. In the current
> model `discard` is 8.4% of actions and 19.1% of decisions, and 2.7% of its
> positions are forced, which is the player having a single resource left.

The lesson for the next candidate: a change that removes *decisions* is a
modelling change until a measurement says otherwise. Only a change that removes
`generate` or `apply` calls can remove time.

### The double discard: the one change here that moved a rule

`choose_discard` takes `floor(n / 2)`, so a hand of fifteen keeps eight — still
over the seven-card limit — and the scan that picked the next discarder started
from the turn owner, so it picked that player again. Eleven of fifteen cards
went where the rules send seven.

It is in this file because it moved the numbers, and this file is where claims
about the numbers not moving live. Over 20 000 games at seed 1:

| | before | after |
|---|---:|---:|
| `discard` actions | 419 166 | 403 437 |
| `actions/game` | 970.0 | 960.7 |
| `decisions/game` | 388.6 | 384.5 |
| `turns/game` | 316.1 | 313.3 |
| win rate by seat | 25.1 / 24.5 / 25.5 / 24.9 | 24.7 / 25.2 / 25.1 / 25.0 |

The games diverge completely at the first sevens, so these are compound
differences and not a count of double discards — 15 729 fewer `discard` actions
is not 15 729 double discards avoided. What the aggregate does establish is that
the case was common, not a corner: fixing it moves every headline figure well
past run-to-run noise. Throughput is unchanged.

Two other levers are untouched and worth naming: profile-guided optimisation,
which is the usual next ~10% on a workload this branchy, and running games
across cores — `play_many` is single-threaded because the M2 gate is defined on
one core, not because anything in the engine resists it.

## The networks on the CPU

`catan-nn`'s forward pass, measured on a fourth machine and on a laptop, so none
of it compares with the engine figures above.

- **box D**: a cloud VM, AMD EPYC (family 26, Zen 5), 4 vCPUs, AVX-512.
- **A18 Pro**: Apple Silicon, NEON only. The build was cross-compiled on box D.

One forward pass on one core, in µs. Before and after interleaved in one
process, best of 30 rounds, over 32 observations from real games (82% zeros),
random weights. Box D is the median of three such runs, which spread by about
10%:

| box D | before | after, no AVX | after, AVX2 | after, AVX-512 |
|---|---:|---:|---:|---:|
| GNN 64x6 | 827 | 391 | 188 | **142** |
| GNN 72x6 | 1022 | 555 | 285 | **217** |
| MLP 256x2 | 34.9 | 23.3 | 18.4 | **15.6** |

| A18 Pro | before | after |
|---|---:|---:|
| GNN 64x6 | 1066 | **350** |
| GNN 72x6 | 1582 | **553** |
| MLP 256x2 | 51.1 | **17.9** |

A 64x6 pass is 12.3 M multiply-adds. What the change does, and nothing else:
all the nodes of a type are one matrix, so a pass over a layer's weights serves
2, 4 or 8 rows; the global embedding, which every node of a layer receives, is
multiplied once per layer; and the sums of `LayerNorm` run as 16 partial sums.

`VecEnv` with three checkpoint opponents, agent decisions/s inside `step()`,
`python crates/catan-py/bench.py` on box D, six alternating rounds:

| opponents | before | after |
|---|---:|---:|
| GNN 64x6 | 0.98 k to 1.14 k | 4.7 k to 6.0 k |
| MLP 256x2 | 15 k to 23 k | 28 k to 51 k |

`cargo bench -p catan-nn` times a single pass.

### Measured and not adopted

**FMA.** On box D it moves the whole pass by at most 2% (195 against 197 µs with
AVX2, 142 against 140 µs with AVX-512). On the A18 Pro a hand-written NEON
kernel goes from 31 to 58 GMAC/s with it, so there it is worth having; it is not
used because the outputs are now the same bits on x86-64 and AArch64, which
fusing only on ARM would end.

**A library.** The matrix product alone, GMAC/s on box D, one core. Both crates
choose FMA or AVX-512 at run time, so their results depend on the CPU. The "own"
columns are the intrinsics prototype of the kernel, with the same weight layout.

| rows x inputs x outputs | own, AVX2 | own, AVX-512 | `matrixmultiply` 0.3 | `gemm` 0.19 |
|---|---:|---:|---:|---:|
| 54 x 256 x 64 | 73 | 94 to 102 | 75 | 67 |
| 72 x 192 x 64 | 73 | 95 to 100 | 68 | 69 |
| 19 x 192 x 64 | 72 | 95 | 50 | 60 |
| 1 x 256 x 64 | 55 | 64 | 4.7 | 20 |

**Batching positions.** Not implemented. A pass already hands the kernel 19 to
72 rows at a time, so more rows could only help by reusing weights already in
cache. Running each layer over several positions before the next one, which is
what a batch would do, made a position slower, not faster (64x6, one thread, µs
per position: 154 alone, 181 in fours, 184 in sixteens, 213 in sixty-fours; four
threads tell the same story).

**Quantisation.** Rounding the weights alone, leaving all arithmetic in `f32`,
already misses the 1e-5 tolerance against PyTorch (random 64x6 weights, largest
output difference): `f16` 5.3e-5, `bf16` 4.4e-4, `int8` 1.1e-3.

### On the Mac's GPU (MLX)

`python/catan_train/mlx_eval.py` runs the BoardGNN from the same `.ctnn` on the
GPU. Measured from Python on the A18 Pro (5 GPU cores, 8 GB; MLX 0.33.0, torch
2.16.0), positions/s by positions per call, best of 3, with other processes
running (load average 3 to 5). "Rust" is `catan_py.Network.forward`, which
spreads a batch over the cores. Weights are random and inputs 82% zeros.

| batch | MLX GPU, 64x6 | torch MPS, 64x6 | Rust, 64x6 | MLX GPU, 72x6 | torch MPS, 72x6 | Rust, 72x6 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.1 k | 0.4 k | **1.8 k** | 1.0 k | 0.4 k | **1.5 k** |
| 4 | 4.1 k | 1.1 k | **4.4 k** | **4.4 k** | 1.0 k | 3.2 k |
| 8 | **7.3 k** | 1.9 k | 4.5 k | **6.6 k** | 1.9 k | 3.3 k |
| 16 | **11.7 k** | 3.7 k | 5.5 k | **8.6 k** | 3.1 k | 4.2 k |
| 32 | **13.7 k** | 4.9 k | 5.7 k | **10.1 k** | 6.4 k | 4.6 k |
| 64 | **15.8 k** | 9.2 k | 6.2 k | **11.1 k** | 7.6 k | 4.6 k |
| 128 | **16.7 k** | 9.8 k | 6.2 k | **11.4 k** | 8.4 k | 4.8 k |
| 256 | **13.4 k** | 9.2 k | 6.2 k | **9.8 k** | 8.0 k | 4.7 k |
| 512 | **12.7 k** | 7.9 k | 6.0 k | **9.4 k** | 6.5 k | 4.7 k |

With the machine loaded by other work (load average 8 to 11), every column fell
and MLX needed about 32 positions to pull clearly ahead.

The graph is compiled once per batch size. The first call at a new size takes 3
to 4 ms longer than the ones after it, so sizes need no padding. The largest
difference from the Rust outputs on 512 positions was 1.4e-6.

MLX keeps freed buffers, and after every batch size from 1 to 256 at 72x6 it was
holding 5.4 GB. The evaluator limits that cache to 512 MB, under which 100 calls
of random size run at 7.6 k to 8.2 k positions/s, against 4.1 k to 4.8 k
without the limit.

### Through `VecEnv.search`

Decisions/s of the IS-MCTS over 64 mid-game positions searched at once, with a
BoardGNN 72x6 of random weights. The VM is a shared 4-vCPU AMD EPYC (torch
2.16.0 on the CPU, two quiet runs); the Mac is the A18 Pro above, in use (load
average 2 to 6, two runs). No CUDA GPU was measured.

| who judges | sims | VM | Mac |
|---|---:|---:|---:|
| heuristic | 200 | 6.2 k–7.3 k | |
| heuristic | 600 | 2.2 k–2.3 k | |
| network, Rust (`cpu`) | 32 | 380–400 | 119–144 |
| network, Rust (`cpu`) | 100 | 114–115 | 38–41 |
| network, torch on the CPU | 32 | 52–67 | |
| network, torch on the CPU | 100 | 16–19 | |
| network, MLX on the GPU (`mlx`) | 32 | | 241–253 |
| network, MLX on the GPU (`mlx`) | 100 | | 63–74 |

A batch holds one position from each game still being searched, 44 to 50 of the
64 on average. A simulation costs 1.23 to 1.31 network positions, not one: a
node is judged again when a later deal offers an action that no earlier one did.

As an imitation teacher, the search with the heuristic (200 simulations) against
`BuildFirstPolicy`, 128 games each, then 240 s of training of a BoardGNN 32x3 on
the VM's CPU:

| teacher | records | move accuracy | wins against 3 random |
|---|---:|---:|---:|
| `BuildFirstPolicy` | 41 597 | 28% | 47% |
| search | 28 696 | 68% | 98% |

The net taught by the search won 96% of 256 games against three copies of the
other.
