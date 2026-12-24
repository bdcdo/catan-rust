# Benchmark protocol, version 1

How strength is measured in this repository. `crates/catan-arena` implements it;
a number produced any other way is not comparable with one produced under it.

```sh
cargo run --release -p catan-arena -- sprt --candidate weighted --baseline random
```

## The game

| | |
|---|---|
| Players, target | 4 players, 10 victory points |
| Trading | maritime only (4:1, 3:1, 2:1). **No trading between players** |
| Rules | `catan-core`, with the decisions in [M3-adapter.md](M3-adapter.md) |
| Board | `catan_arena::board::benchmark_board(seed)` |
| Turn limit | 1000 player turns after the setup, then a draw (`--turn-limit`) |

Because there is no trading between players, no result here is comparable with a
statistic from human games.

The board is `Board::shuffled(seed)` (resources and harbor kinds permuted,
number tokens in the canonical spiral order) with the nine harbors in the classic
positions. `--ports shifted` plays the other harbor layout of `catan-core`; a run
with it is outside this protocol, and its report says so. `Board::standard` is
not used: its desert is always in the centre. `catan-core` also has
`Board::random_spiral` and `Board::random_tokens`; version 1 uses neither, and
adopting them would be protocol version 2.

## The information set

A policy may read what a player at a real table knows: the board, everything
public, its own cards, and whatever can be counted from public events. It may not
read opponents' cards, the deck, or future dice.

- **External agents** with `needs: view` get exactly this.
- **External agents** with `needs: truth` see every hand. Their results are
  *open hand*: the report says so, and each `--out` line has an `open_hand`
  flag per seat.
- **In-process policies** are the bots of `catan-bots`
  ([M4-bots.md](M4-bots.md)), named with their search budget
  (`mcts:iterations=200`; `catan-arena help` lists the keys). They are handed a
  `PlayerView`: the public state and their own cards, with no path to the rest.
  They are not handed the event log, so
  what they can count is what successive views show. The view keeps an honest
  policy from reading what it should not; it is no sandbox for hostile code,
  which shares the referee's process and could, for one, work the game seed
  back out of its own. A policy that gets at hidden cards by any route is *open
  hand*, and **no open-hand result enters a track**.

## The comparison

One candidate plays against three copies of a baseline.

- **Paired boards, rotated seats.** Each board is played four times, the
  candidate once in each seat.
- **Common random numbers.** The four games share the dice sequence, the
  development-card seed and the board. Policy randomness belongs to the seat, so
  a candidate identical to the baseline plays one game four times and scores
  exactly 25% (short only of boards that hit the turn limit).
- **Same seed, same games.** Two candidates run with the same `--seed` against
  the same baseline meet the same boards and dice.

A bot given `time_ms` is the exception to the last two: it searches against the
clock, so the same seed need not replay its games. The report says so, and such a
run uses one thread unless `--threads` says otherwise.

For a result that will be ranked, the run seed is drawn **after** the entry is
frozen, from the whole 64-bit range. An agent that knows the run seed can compute
the dice.

### Four different players

`compare --player A --player B --player C --player D` plays every board in all 24
seating orders on the same dice and development-card seed, so each player meets
each seat, and each order of the others, equally often. It reports each player's win
rate, its difference from A's with a paired interval, places, and a Plackett-Luce
rating with A at 0. A failed seat loses the game and is placed last.

It is for comparing agents with one another. A ranked result uses the duel above.
Common dice reduce the noise but do not remove it: once two agents choose
differently, the games part ways.

## What is reported

| Quantity | Definition |
|---|---|
| Win rate | candidate wins / games. A draw at the turn limit is not a win |
| 95% by board | percentile bootstrap resampling **boards**, 10,000 samples. The interval to quote |
| 95% Wilson | per game, for comparison with other projects; it ignores that a board's four games are related |
| Elo from wins | `400 log10(3p / (1 - p))`, the Plackett-Luce strength against three equals. 25% is 0 |
| Plackett-Luce rating | fitted to whole finishing orders: the winner, then victory points; ties split evenly; baseline fixed at 0 |
| Victory points | mean final total, hidden cards included |
| Places | share of finished games in 1st to 4th |

The two Elo figures answer different questions and can differ a lot: a candidate
that wins often and otherwise finishes last rates higher on wins than on
finishing order. **The test and the ranking use wins**, because winning is the
goal of the game. The finishing-order rating is a diagnostic.

For reference, `weighted` against `random` over 2,500 boards (10,000 games,
`--seed 2026`): win rate 46.3%, by board [45.5, 47.0], Wilson [45.3, 47.3],
Elo from wins +165, finishing-order rating +106.

## The significance test

A generalised sequential probability ratio test, as in Stockfish's Fishtest.

- **Observation:** one board, scored by how many of its four games the candidate
  won (0 to 4). This keeps the test valid when the games of a board are related.
- **H0:** strength `elo0` (default 0, a 25% win rate). **H1:** `elo1` (default
  +30, 28.4%).
- **Errors:** `alpha = beta = 0.05`, so it stops at a log-likelihood ratio of
  -2.944 (H0) or +2.944 (H1).
- **Cap:** 20,000 boards, after which the result is *undecided*.

Name `elo0`, `elo1`, `alpha` and `beta` before running. Running again with a new
seed until a test passes is not a test.

The estimates printed after an early stop are biased towards the side accepted.
**Publish a strength figure from a separate fixed-length `duel` with a new seed.**

For a fixed-length test instead, the one-sided sample sizes at `alpha = beta =
0.05`, treating games as independent:

| Effect | Win rate | Games | Boards |
|---|---:|---:|---:|
| +10 Elo | 26.1% | 17,171 | 4,293 |
| +30 Elo | 28.4% | 1,855 | 464 |
| +50 Elo | 30.8% | 650 | 163 |

## Failures

Only external agents can fail: an illegal or malformed answer, a timeout, a
process that ends, a game turned down.

- **The candidate fails:** the game is a loss. It is excluded from victory
  points, places and the finishing-order rating, and counted as a *forfeit*.
- **A baseline seat fails:** the whole board is dropped and counted.
- **Too many:** the run stops past 3 failed games, or 1 in 100 of those played.

## Units

- **Action:** anything `catan-core` applies. **Decision:** a position with more
  than one legal action ([README](../README.md#the-metric)). In-process
  candidates are counted and timed per decision.
- **Move:** the Open Seat Protocol's unit, coarser than an action (robber and
  steal are one move, so is a whole discard). External candidates are counted and
  timed per move, forced moves included, transport included.

A throughput figure says which of the three it counts.

## Tracks

A submission names one **inference track** and, if it was trained, one **training
track**.

### Inference: the budget per move

| Track | Kind | Limit per decision |
|---|---|---|
| I-1 | System 1, zero search | one forward pass, at most 1M parameters (or at most 5 ms on 1 CPU core) |
| I-2a | System 2, light search | deterministic, at most 256 network evaluations (or at most 50 ms on 1 CPU core) |
| I-2b | System 2, deep search | deterministic, at most 2048 network evaluations (or at most 250 ms on 1 CPU core) |

State which of the two limits is claimed. The arena **measures** decision time and
enforces `--decide-ms` on external agents; it does not count parameters or
network evaluations, and does not pin cores. Those are declared by the entrant
and checked from the code. Time timed tracks with `--threads 1`. A search that
enters I-2 is budgeted by count (`iterations`, `depth`, `node_budget`):
`time_ms` is not deterministic.

### Training: the compute budget

| Track | Name | Budget |
|---|---|---|
| T-1 | Entry | at most 15 min on one L4 or T4 (or an Apple Silicon equivalent) |
| T-2 | Mid | at most 2 h on one A100 or H100 (for example on Modal) |
| T-3 | Flagship / Open | no limit; hardware, wall-clock time and seeds declared |

The budget is the wall-clock time of everything that turns the repository and
public inputs into the submitted weights, data generation included. All tracks
obey the information set above (#20) and are evaluated under an inference track.

### Ranking

Entries in the same pair of tracks are ranked by Elo from wins against the
reference opponent over 2,500 boards (10,000 games), all on the same seed.

**The reference opponent is `alphabeta:depth=2`** (#26), the `catan-bots`
alpha-beta over Catanatron's value function, in the other three seats:

```sh
catan-arena duel --candidate ENTRY --baseline alphabeta:depth=2 --boards 2500 --seed N
```

Its games are pinned by `crates/catan-arena/tests/reference.rs`. A change to the
bot, the rules or the boards that moves them makes a different reference, and
results from before it do not compare with results after.

For scale, against three of it `turn` wins 53.3% and `mcts` 52.8% with their
default budgets ([M4-bots.md](M4-bots.md#ladder)); 25% is even.

## Reporting a result

Give the commit, the full command line (seed included), the arena's output, the
`--out` file, the hardware, the tracks, and whether the agent is open hand.

## Playing against other engines

The arena speaks the [Open Seat Protocol](https://github.com/OfficialLahusa/Lanzenbrecher/blob/main/Bridges/PROTOCOL.md),
version 2, in both roles. Coordinates are SGN 1.0.

```sh
# Referee: an external agent takes a seat (--baseline accepts osp: too)
catan-arena duel --candidate 'osp:python open_seat_agent.py --bot AB:2 --needs truth' --baseline weighted

# Agent: any catan-bots bot under another referee
catan-arena agent --policy weighted
```

The text after `osp:` runs through `sh`. A single program takes the shell's
place; in a chain such as `cd bots && exec ./agent`, write `exec` before the
agent so that the arena can stop it.

The arena referees the `standard` preset with `player_trading: none`,
`robber_victims: with_cards`, `road_building: forced` and `turn_limit`, to
built-in and external seats alike.

As agent it plays `standard` and `catanatron`, picking only from the moves the
referee lists, and declines every trade offer. Not supported: `world` views,
trading between players, a game clock.

| Checked against | Arena referees its agent | Our agent under its referee |
|---|---|---|
| Catanatron `ecf9311` | 120 games | 100 games |
| Lanzenbrecher `30f8844` | 40 games open hand, 40 on its own view | 20 games |
| JSettlers 2.6.10 | no such adapter | 40 games |
| StacSettlers `8185c5e` | no such adapter | 20 games |

No game had a failed seat. The adapters are the ones in Lanzenbrecher's
`Bridges/`, run as separate programs, with trading between players off. This
shows that the engines can play each other, not how strong any of them is.
