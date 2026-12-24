# Ledger

One directory per finished experiment, `NNNN-name/record.json`, written by
`experiments.run`. Records are append-only: a rerun is a new record.

A record carries its full `config`, `seed`, `tier`, `budget_seconds` and the
time actually used, `hardware`, `commit`, per-stage `metrics`, the SHA-256 of
the exported weights, and `eval`: win rate, Elo and 95% interval against
`eval.baseline`, plus the SPRT verdict.

`status` is `accepted` (SPRT reached H1), `rejected` (reached H0),
`inconclusive`, or `smoke` for anything run on the mock environment. A smoke
record shows that the harness works and says nothing about playing strength.

`ports` is the harbor layout the run played. An engine record without the field
predates the option and played the layout now called `shifted`, so add
`"ports": "shifted"` to its config to repeat it. Win rates on different layouts
do not compare.

## Making a change count

1. Start from the config of the best accepted record in the same tier, with the
   same `ports`. A baseline that learned the other layout is handicapped, so to
   move to a new layout, first record a baseline on it.
2. Change one thing. Set `baseline` to that record's weights and `parent` to its id.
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
