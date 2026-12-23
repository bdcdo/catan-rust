# Bots: evaluator, search and the baseline ladder

`crates/catan-bots` builds on `catan-core` without changing it.

## The two interfaces

- `Evaluator` judges a position without looking ahead: priors over the legal
  actions and a four-seat value vector (each seat's probability of winning).
  This is where a network would plug in. `HeuristicEvaluator` is the
  hand-written one.
- `Search` picks a move from a `PlayerView`. `Seated<S>` adapts it to the
  engine's `Policy`.

| search | what it does | judged by |
|---|---|---|
| `ValueFunctionBot` | one ply, greedy | `Score` |
| `ExpectiAlphaBetaBot` | paranoid alpha-beta, depth 2, chance nodes | `Score` |
| `TurnSearchBot` | rest of its own turn, pruned by priors | `Evaluator` |
| `SoIsmctsBot` | single-observer IS-MCTS, PUCT, `max^n` | `Evaluator` |

`Score` is one number for one seat. It is implemented by `ValueWeights`, on
Catanatron's scale, and by every `Evaluator`, so a network drives all four.

## Hidden information

A search never receives a `GameState`. `PlayerView` keeps its reference private
and exposes the public record plus the seat's own cards.
`PlayerView::world` builds the state a search simulates in, from that and a
`Hidden` guess, on a generator the search seeds, so neither rivals' cards nor
the next roll can reach it. The guess comes from a `Determinizer`, which also
sees only the view; the default deals the unseen cards uniformly.

`tests/information.rs` reshuffles rivals' cards, the deck and the dice behind an
unchanged public position and requires every bot to answer the same.

## Where this departs from Catanatron

The value function follows `players/value.py` and `features.py` at `d3f4ad05`,
term by term and in the same order of addition. It has **not** been checked
against Catanatron's output: the feature-by-feature gate of #7 and the identity
gate of #9 are still open. Known differences:

- Rivals' `hand_synergy` is zero. Catanatron only scores its own seat.
- `ValueFunctionBot` averages over chance outcomes; theirs plays one out and
  scores what came up.
- A steal is weighted by the cards all rivals hold together; theirs gives each
  resource one fifth.
- Alpha-beta reopens its window below a chance node. `catanatron_pruning`
  restores their behaviour.
- Maritime trades are limited to the best rate (`M3-adapter.md` §6).
- Inside a search a discard drops from the largest stack and costs no depth
  (§9).

`ValueWeights::WIN_PROB`, the weights behind the value head, and the priors are
hand-set and untuned.

## Ladder

One challenger against three copies of the field, seats and shuffled boards
rotated, seed 1, 400 games per row. A fair share is 25%.

| challenger | field (x3) | win % | Wilson 95% | decisions/game | ms/game |
|---|---|---:|---|---:|---:|
| weighted | random | 41.5 | 36.8-46.4 | 428 | 0.1 |
| value | random | 100.0 | 99.0-100.0 | 142 | 0.4 |
| value | weighted | 98.5 | 96.8-99.3 | 141 | 0.4 |
| alphabeta | random | 100.0 | 99.0-100.0 | 127 | 3.4 |
| alphabeta | weighted | 98.5 | 96.8-99.3 | 125 | 3.4 |
| alphabeta | value | 31.8 | 27.4-36.5 | 213 | 3.6 |
| turn | random | 100.0 | 99.0-100.0 | 121 | 28.6 |
| turn | weighted | 99.8 | 98.6-100.0 | 121 | 26.0 |
| turn | value | 53.8 | 48.9-58.6 | 218 | 40.0 |
| turn | alphabeta | 42.2 | 37.5-47.1 | 189 | 44.3 |
| mcts | random | 100.0 | 99.0-100.0 | 123 | 130.0 |
| mcts | weighted | 99.5 | 98.2-99.9 | 124 | 146.3 |
| mcts | value | 54.5 | 49.6-59.3 | 215 | 165.5 |
| mcts | alphabeta | 46.8 | 41.9-51.6 | 183 | 162.7 |
| mcts | turn | 27.5 | 23.4-32.1 | 243 | 255.7 |

These rungs do not get equal thinking time, so the table orders the bots as
configured, not the algorithms. #13's gate asks for equal wall-clock.

`ms/game` is one game on one thread, with four games running on a 4-vCPU VM.
Four `alphabeta` seats at one table took 10.3 ms/game on a single thread (100
games), against the floor of 5 games/s in #8. The work is not identical to
Catanatron's, so it is not a speedup figure.

```sh
cargo run -p catan-bots --release --bin ladder -- --games 400 --seed 1
cargo run -p catan-bots --release --bin ladder -- mcts:turn
cargo bench -p catan-bots
```
