# Catan training pipeline

A graph network over the board, trained in three stages, with a ledger of
experiments under fixed budgets (issue #33).

```
catan_train/    topology, actions, features, model, .ctnn export, MLX evaluator,
                imitation -> ppo -> exiter, environment interface
experiments/    tiers, SPRT, seat-rotated evaluation, run, Modal runner, records/
tests/          pytest
docs/ctnn.md    the .ctnn weight files read by catan-nn (#31)
```

```sh
cd python
pip install -e '.[dev]'
pip install ../crates/catan-py   # needs Rust; without it the engine tests skip
pytest
python -m experiments.run experiments/configs/t1_smoke.json
```

## What is real and what is a stand-in

The board graph, hex/vertex/edge numbering and the 296-action encoding are the
engine's.

- **Environments.** `"env": "catan"` is the engine, through the `catan-py`
  extension (`catan_train/catan_env.py`); install it first. `"env": "mock"` is
  `MockCatanEnv`, a reduced game (no development cards, discards, longest road
  or largest army; 5 VP) for tests without a Rust build. Its records are
  `smoke`.
- **Ports.** A config's `"ports"` key is `"classic"` (the default) or
  `"shifted"`, the engine's two harbor layouts, for training and evaluation on
  both environments. A config that reads weights or datasets must write it out.
- **Starting weights.** `"init": "<weights.ctnn>"` starts the run from a trained
  model instead of a new one, for instance to train on `classic` and then on
  `shifted` (`experiments/records/README.md`).
- **Expert Iteration** runs on both. On the engine it searches inside Rust
  (`VecEnv.search`, see below); on the mock, with `exiter.RootSearch`, a one-ply
  PUCT over copies of the game.
- **Modal** builds `catan-py` into its image from the local checkout, so both
  environments run there. It does not upload files: a config that sets `init`,
  `ppo.anchor` or `imitation.data`, or a weights `baseline`, has to run
  elsewhere.
- **Features.** The model defaults to the widths of `catan_obs::encode` (#30,
  schema 1: 19/25/6/190). The mock has its own smaller layout, schema 0, and
  weights trained on it cannot be mistaken for real ones.
- **Arena.** `experiments/evaluate.py` is a stopgap for `catan-arena` (#32).

## Search on the engine

`VecEnv.search` runs the IS-MCTS of `catan-bots` for the seat to act: it sees
what that seat sees, with the environment's card counting, and guesses the rest
anew in every simulation. No copy of the game reaches Python, so none can carry
the opponents' cards. `exiter.NativeSearch` wraps it.

The `exit` stage takes `"evaluator"`, which says who runs the network:

| `evaluator` | the network runs | positions per call |
|---|---|---|
| `"torch"` | on the training device | up to `num_envs` |
| `"mlx"` | on an Apple GPU | up to `num_envs` |
| `"cpu"` | in Rust, one game per core | 1 |

The default is `"cpu"` when the model trains on the CPU and `"torch"` otherwise.

A batch holds one question from each game being searched, so `num_envs` is what
sets its size. A single game asks one position at a time.

The imitation stage takes `"teacher": "search"`, which records games of the
search with the engine's hand-written evaluator in every seat
(`teacher_simulations`, 200 by default) instead of `BuildFirstPolicy`.

## Evaluating on a Mac's GPU

`catan_train.mlx_eval.MlxEvaluator("weights.ctnn")` runs the same network on an
Apple silicon GPU with MLX (`pip install -e '.[mlx]'`). It takes a batch of
`VecEnv`'s `obs["flat"]` and returns what `catan_py.Network.forward` does, so
either can evaluate a search's leaves. It pays from a few positions per call;
alone, a position is faster on the CPU (figures in `PERF.md`).

## The model

`BoardGNN`: 6 residual message-passing blocks, width 72, about 0.48M parameters
(the architecture `catan-nn` runs; width 64 would give about 0.39M).
Settlement and city logits come from the 54 vertex embeddings, roads from the
72 edges, the robber from the 19 hexes, everything else from the global node.
Value is a softmax over the four seats in turn order starting at the actor, with
auxiliary placement and final-VP heads.

It is exactly equivariant to the board's 12 symmetries, so D6 augmentation is
implemented but changes nothing for this model.
