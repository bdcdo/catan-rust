# Catan training pipeline

A graph network over the board, trained in three stages, with a ledger of
experiments under fixed budgets (issue #33).

```
catan_train/    topology, actions, features, model, .ctnn export,
                imitation -> ppo -> exiter, environment interface
experiments/    tiers, SPRT, seat-rotated evaluation, run, Modal runner, records/
tests/          pytest
docs/ctnn.md    the .ctnn weight files read by catan-nn (#31)
```

```sh
cd python
pip install -e '.[dev]'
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
  both environments.
- **Expert Iteration runs on the mock only.** `catan-py` has no `clone_game`
  that resamples the hidden state, so `exit` waits for native search.
- **Modal** runs the mock only: its image does not build `catan-py` yet.
- **Features.** The model defaults to the widths of `catan_obs::encode` (#30,
  schema 1: 19/25/6/190). The mock has its own smaller layout, schema 0, and
  weights trained on it cannot be mistaken for real ones.
- **Search.** `exiter.RootSearch` is one-ply PUCT, not SO-ISMCTS.
- **Arena.** `experiments/evaluate.py` is a stopgap for `catan-arena` (#32).

## The model

`BoardGNN`: 6 residual message-passing blocks, width 72, about 0.48M parameters
(the architecture `catan-nn` runs; width 64 would give about 0.39M).
Settlement and city logits come from the 54 vertex embeddings, roads from the
72 edges, the robber from the 19 hexes, everything else from the global node.
Value is a softmax over the four seats in turn order starting at the actor, with
auxiliary placement and final-VP heads.

It is exactly equivariant to the board's 12 symmetries, so D6 augmentation is
implemented but changes nothing for this model.
