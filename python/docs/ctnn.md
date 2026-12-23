# `.ctnn` files

The format and the network arithmetic are specified in
`crates/catan-nn/FORMAT.md` (issue #31). `catan_train/ctnn.py` writes and reads
the BoardGNN architecture (`arch = 2`). What the format leaves to the trainer:

| field | value |
|---|---|
| observation schema | 1 = `catan_obs::encode`; 0 = `MockCatanEnv`, not loadable for play |
| width, layers | 72 and 6 by default |
| auxiliary head `A` | 20 |
| `aux[0..16]` | logits, seat (egocentric) by finishing place, row-major |
| `aux[16..20]` | expected final VPs per seat / 10 |

`tests/test_ctnn.py` compares these files byte for byte with
`crates/catan-nn/tools/ctnn_reference.py` once that file is in the tree (or
`CATAN_NN_TOOLS` points at it).
