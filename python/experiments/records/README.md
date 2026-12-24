# Ledger

One directory per finished experiment, `NNNN-name/record.json`, written by
`experiments.run`. Records are append-only: a rerun is a new record.

A record carries its full `config`, `seed`, `tier`, `budget_seconds` and the
time actually used, `hardware`, `commit`, per-stage `metrics`, the SHA-256 of
the exported weights, `init` (the file name and SHA-256 of the weights the run
started from, or `null` for a new model), and `eval`: win rate, Elo and 95%
interval against `eval.baseline`, plus the SPRT verdict.

`status` is `accepted` (SPRT reached H1), `rejected` (reached H0),
`inconclusive`, or `smoke` for anything run on the mock environment. A smoke
record shows that the harness works and says nothing about playing strength.

`ports` is the harbor layout the run played. An engine record without the field
predates the option and played the layout now called `shifted`, so add
`"ports": "shifted"` to its config to repeat it. Win rates on different layouts
do not compare.

## Starting from a trained model

A config's `"init": "<weights.ctnn>"` loads that model before the first stage.
The observation schema must be the environment's, and a `"model"` key, if any,
must agree with the weights. `init.sha256` is the `weights.sha256` of the record
they came from.

- PPO's anchor is `stages.ppo.anchor` if set, else the model as the imitation
  stage left it, else the `init` weights. `"kl_coef": 0` turns it off.
- Leave `imitation` out unless you mean to pull the model back toward its
  teacher, and give its share to the other stages.
- `budget_seconds` covers this run only. A model from `init` has also had what
  the runs before it spent, so it does not compare with a new model on budget.

## Making a change count

1. Start from the config of the best accepted record in the same tier, with the
   same `ports`. A baseline that learned the other layout is handicapped; to move
   to a new layout, see below.
2. Change one thing. Set `baseline` to that record's weights and `parent` to its
   id. To go on training that model rather than start a new one, set `init` to
   the same weights. The copied config may already hold an `init`, from the run
   before: update it, or remove it to start a new model.
3. Run it at the same tier budget. Commit the record whatever the verdict.
4. Only an `accepted` record becomes the new baseline.

The budget is checked between moves and between optimisation steps, so a run
ends at most one step over it; `train_seconds` is what it actually used. The Modal runner adds a hard timeout.

Weights are not in git. A budget in seconds buys different amounts of training
on different machines, so compare records from the same hardware.

| tier | budget (training) | hardware |
|---|---|---|
| T1 Entry | <= 15 min | 1x L4 or T4, or a laptop/Colab |
| T2 Mid | <= 2 h | 1x A100 or H100 |
| T3 Flagship / Open | open | anything, disclosed in the record |

`hardware_in_tier` says whether the GPU is one the table names. A laptop run
records `false`, and its `hardware` block says what it was.

## From `classic` to `shifted`

1. Record a model on `classic` and keep its weights. `configs/t1_catan.json`
   trains one from scratch. Record `0001` cannot serve: it played `shifted`.
2. Copy that record's config and set `"ports": "shifted"`, `init` and `baseline`
   both to those weights, and `parent` to its id. In `stages`, drop `imitation`
   and give `ppo` the whole share.
3. An `accepted` record means training on `shifted` beat the `classic` model
   playing there unchanged. It is the first baseline on `shifted`; its weights
   are the next `init` and `baseline`.
