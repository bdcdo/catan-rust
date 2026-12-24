# Bots: evaluator, search and the baseline ladder

`crates/catan-bots` builds on `catan-core` and `catan-obs` without changing
either.

## The two interfaces

- `Evaluator` judges a position without looking ahead: priors over the legal
  actions and a four-seat value vector (each seat's probability of winning).
  This is where a network would plug in. `HeuristicEvaluator` is the
  hand-written one.
- `Search` picks a move from an `ObserverView`. `Seated<S>` adapts it to the
  engine's `Policy`, which is handed a borrowed `PlayerView`.

| search | what it does | judged by |
|---|---|---|
| `FirstBot` | the first legal action, for debugging | nothing |
| `RandomBot` | uniform over the legal actions | nothing |
| `WeightedRandomBot` | random, with Catanatron's weights towards building | nothing |
| `ValueFunctionBot` | one ply, greedy | `Score` |
| `ExpectiAlphaBetaBot` | paranoid alpha-beta, depth 2, chance nodes | `Score` |
| `TurnSearchBot` | rest of its own turn, pruned by priors | `Evaluator` |
| `SoIsmctsBot` | single-observer IS-MCTS, PUCT, `max^n` | `Evaluator` |

`Score` is one number for one seat. It is implemented by `ValueWeights`, on
Catanatron's scale, and by every `Evaluator`, so a network drives all four
searches.

`ExpectiAlphaBetaBot` and `SoIsmctsBot` also take a time budget per decision in
place of their fixed depth and iteration count.

`BotSpec` names each bot, with its search budget (`mcts:iterations=200`), and
`catan-arena` and `catan-py` seat bots from it. A bot chooses among the actions
it is offered, which can be fewer than the rules allow (`tests/offered.rs`): the
arena's referee rules some out.

## Hidden information

No bot receives a `GameState`. The engine hands a `Policy` a `PlayerView`, and
`Seated` copies it into the `catan_obs::ObserverView` a search reads: the public
record plus the seat's own cards. To apply
actions, a search simulates in a state that a `Determinizer` samples from that
view, on a generator the search seeds, so neither rivals' cards nor the next
roll can reach it.

The default, `FromView`, deals the unseen cards from what the view alone
implies. A `BeliefTracker` that has been fed the game's events is also a
`Determinizer` and knows more; `TurnSearchBot` and `SoIsmctsBot` take one
through `with_determinizer`. `Seated` does not feed one events, so no rung of the
ladder counts cards.

`tests/information.rs` changes rivals' cards, the deck and the dice behind an
unchanged view and requires every bot to answer the same. `catan-arena` asks the
same of each bot through the seat it plays in.

## Agreement with Catanatron

`tests/catanatron/dump.py` plays games in Catanatron (`d3f4ad05`) and records
positions with what Catanatron sees, offers and chooses there.
`tests/catanatron.rs` rebuilds each one as a `GameState` and compares. On 10,000
positions:

| compared | cases | differed |
|---|---:|---:|
| each of the 12 features, per seat | 40,000 | 0 |
| value function, per seat (within 4 epsilon) | 40,000 | 0 |
| set of legal actions | 10,000 | 0 |
| value after each deterministic action | 76,200 | 0 |
| depth-2 search: best value | 10,000 | 0 |
| depth-2 search: move | 10,000 | 0 |

CI runs a committed slice of 104 positions. To run the whole set:

```sh
pip install "git+https://github.com/bcollazo/catanatron@d3f4ad05"
PYTHONHASHSEED=0 python crates/catan-bots/tests/catanatron/dump.py \
    --positions 10000 > /tmp/corpus.jsonl
CATANATRON_CORPUS=/tmp/corpus.jsonl cargo test --release -p catan-bots \
    --test catanatron -- --nocapture
```

**What the search rows do and do not say.** The search compared with theirs is a
reference tree inside the test. It runs on `catan-core` with their chance model
and their road bookkeeping, and it sees the whole state as
theirs does. The bot that ships sees only its seat's view and has its own chance
model, and it starts the same play as the reference in 8,817 of the 10,000
positions. So the gate in the README's M4 row holds for the value function and
the tree semantics, not for `ExpectiAlphaBetaBot` move for move.

### Where Catanatron departs from the rules

The test reproduces these; `catan-core` keeps to the rules.

- Setup roads do not count in the recorded road length until something else is
  built: 3,401 of 40,000 seats had roads and no length on record.
- A road segment that ends at a rival's building is usually left out of the
  longest path. 1,511 of the 35,440 lengths they do record differ from the
  rules'.
- When the bank cannot pay everybody owed a resource, nobody gets it, even if
  only one player is owed.
- Road Building is not offered when it could place nothing (31 of 10,000).
- A development card that is only in a rival's hand is counted as a possible
  draw, and that outcome leaves the position unchanged.
- A steal gives each resource one fifth.

Two faults in their search are mended in the reference rather than reproduced:

- `execute_spectrum` passes no outcome for a roll or a purchase, so each of the
  eleven roll "outcomes" throws random dice, and every purchase outcome draws
  the card really on top of the deck.
- The alpha-beta window is passed into the children of a chance node. Their own
  player starts a different play from the reference in 79 of 10,000 positions.

## Where the bots depart from Catanatron

- The value head sees a rival only through public information, so a rival's
  `hand_synergy` is zero.
- `ValueFunctionBot` averages over chance outcomes; theirs plays one out and
  scores what came up.
- A steal is weighted by the cards the rivals other than the thief hold.
- Alpha-beta reopens its window below a chance node. `catanatron_pruning`
  restores their behaviour.
- Inside a search a discard drops from the largest stack and costs no depth
  (`M3-adapter.md` §9).

## Weights

`ValueWeights::CATANATRON` is Catanatron's. `ValueWeights::WIN_PROB`, behind the
value head, is fitted by `examples/tune.rs`: a conditional logit that predicts
the winner from positions of 8,000 games between the current bots. Three rounds
were run, each starting from the weights of the one before and measured against
them, one seat against three, over 1,000 games (25% is even):

| round | held-out log-loss, before and after | `turn` win % | `mcts` win % |
|---|---|---:|---:|
| 1, from hand-set weights | 1.313 to 1.100 | 29.8 | 29.5 |
| 2 | 1.167 to 1.123 | 36.1 | 31.4 |
| 3 (discarded) | 1.081 to 1.054 | 22.3 | 21.6 |

The code has the weights of round 2. Log-loss compares within a row only, since
each round plays its own games. The priors are still hand-set. These games had
the ports in the layout now called `shifted`, the only one there was then.

## Ladder

One challenger against three copies of the field, seats and shuffled boards
rotated, seed 1, 400 games per row. A fair share is 25%. Both tables were
measured with the ports in the layout now called `shifted`; the commands below
deal the classic positions, so they play other games.

| challenger | field (x3) | win % | Wilson 95% | decisions/game | ms/game |
|---|---|---:|---|---:|---:|
| first | random | 1.2 | 0.5-2.9 | 432 | 0.2 |
| weighted | random | 41.5 | 36.8-46.4 | 428 | 0.2 |
| value | random | 100.0 | 99.0-100.0 | 142 | 0.6 |
| value | weighted | 98.5 | 96.8-99.3 | 141 | 0.6 |
| alphabeta | random | 100.0 | 99.0-100.0 | 126 | 3.8 |
| alphabeta | weighted | 98.5 | 96.8-99.3 | 126 | 3.7 |
| alphabeta | value | 31.5 | 27.1-36.2 | 213 | 4.6 |
| turn | random | 100.0 | 99.0-100.0 | 115 | 30.6 |
| turn | weighted | 99.0 | 97.5-99.6 | 117 | 31.7 |
| turn | value | 64.0 | 59.2-68.6 | 209 | 56.9 |
| turn | alphabeta | 49.2 | 44.4-54.1 | 186 | 59.1 |
| mcts | random | 100.0 | 99.0-100.0 | 122 | 185.0 |
| mcts | weighted | 100.0 | 99.0-100.0 | 121 | 172.6 |
| mcts | value | 63.5 | 58.7-68.1 | 205 | 214.0 |
| mcts | alphabeta | 52.0 | 47.1-56.9 | 182 | 222.8 |
| mcts | turn | 22.8 | 18.9-27.1 | 256 | 358.4 |

These rungs do not get equal thinking time, so the table orders the bots as
configured, not the algorithms.

### At equal wall-clock

`mcts` and `alphabeta` with the same time per decision (#13). Alpha-beta deepens
one ply at a time and throws away the depth it could not finish, which costs it
part of its budget.

| ms per decision | games | `mcts` against 3 `alphabeta` | `alphabeta` against 3 `mcts` |
|---:|---:|---|---|
| 2 | 1000 | 46.5 (43.4-49.6) | 11.7 (9.9-13.8) |
| 10 | 1000 | 53.1 (50.0-56.2) | 10.7 (8.9-12.8) |
| 50 | 400 | 59.8 (54.9-64.4) | 7.8 (5.5-10.8) |

With equal time, `mcts` wins well over its share at every budget and the margin
grows with the budget.

`ms/game` is one game on one thread, with four games running on a 4-vCPU VM.
Four
`alphabeta` seats at one table took 11.9 ms/game on a single thread (100 games),
against the floor of 5 games/s in #8. The work is not identical to Catanatron's,
so it is not a speedup figure.

```sh
cargo run -p catan-bots --release --bin ladder -- --games 400 --seed 1
cargo run -p catan-bots --release --bin ladder -- --budget-ms 10 mcts:alphabeta
cargo bench -p catan-bots
```
