# `.ctnn` v1: weight file and network definition

This is the contract between whatever trains a network (PyTorch) and `catan-nn`,
which runs it. `tools/ctnn_reference.py` is the executable form of this page: it
defines both networks in PyTorch, writes the file, and generates the fixtures the
Rust tests compare against.

## Header (64 bytes, little-endian)

| offset | type | field |
|---:|---|---|
| 0 | `[u8; 4]` | magic `CTNN` |
| 4 | u32 | format version, `1` |
| 8 | u32 | architecture: `1` MLP, `2` BoardGNN |
| 12 | u32 | observation schema id (which encoder the weights were trained on) |
| 16 | u32 | `f_hex`, features per hex |
| 20 | u32 | `f_vertex`, features per vertex |
| 24 | u32 | `f_edge`, features per edge |
| 28 | u32 | `f_global`, global features |
| 32 | u32 | width `D` |
| 36 | u32 | layers `L` (GNN blocks, or MLP hidden layers) |
| 40 | u32 | action space, `296` |
| 44 | u32 | `A`, width of the auxiliary head (at least 1) |
| 48 | u64 | number of `f32` parameters in the payload |
| 56 | u32 | CRC-32 (IEEE, `zlib.crc32`) of bytes `0..56` followed by the payload |
| 60 | u32 | reserved, `0` |

The payload is every tensor below, in order, as `f32` little-endian, row-major.
A `Linear` is its PyTorch `weight` (`[out, in]`) then its `bias` (`[out]`). A
`LayerNorm` is `weight` (`[D]`) then `bias` (`[D]`).

The loader rejects a file whose magic, version, dimensions, parameter count,
length or checksum is wrong, or that holds a non-finite weight.

## Inputs and ids

Four arrays, row-major: `hex[19, f_hex]`, `vertex[54, f_vertex]`,
`edge[72, f_edge]`, `global[f_global]`. Hex, vertex and edge ids are
`catan-core`'s; their adjacency is in `tools/topology.json`, which a test keeps
equal to the engine's tables. Features are egocentric: seat order
`(me, +1, +2, +3)`.

## Outputs

- `policy[296]`: unmasked logits, indexed by cumulative `KIND_ARITY`:

  | range | actions |
  |---|---|
  | 0..54 | settlement at vertex |
  | 54..108 | city at vertex |
  | 108..180 | road at edge |
  | 180..199 | robber to hex |
  | 199..274 | maritime trade, `rate_index * 25 + give * 5 + get` |
  | 274..281 | roll, end turn, buy dev, knight, road building, year of plenty, monopoly |
  | 281..286 | discard resource |
  | 286..291 | choose resource |
  | 291..295 | steal from seat, **relative**: `(victim - me) mod 4` |
  | 295 | skip |

- `value[4]`: logits; `softmax` gives win probabilities in egocentric order.
- `aux[A]`: raw outputs; their meaning belongs to the trainer (the suggested use
  is `A = 16`, seat by finishing place).

Everything is egocentric, the steal block included: index `291 + r` is the
seat `r` places after the one to act. `catan_obs::action_index` and
`action_from_index` convert to and from the engine's absolute `Action`, and the
encoder writes the matching legal mask. `291 + 0` is never legal.

## BoardGNN (`arch = 2`)

Embeddings, one `Linear` + ReLU each: `h = relu(embed_hex(hex))`,
`v = relu(embed_vertex(vertex))`, `e = relu(embed_edge(edge))`,
`g = relu(embed_global(global))`.

Then `L` blocks. Every message is computed from the **previous** block's values,
all means are unweighted, and `[..]` is concatenation:

```
v' = LN(v + relu(Wv [v, mean_adjacent_hexes(h), mean_incident_edges(e), g]))
e' = LN(e + relu(We [e, mean_endpoints(v), g]))
h' = LN(h + relu(Wh [h, mean_corners(v), g]))
g' = LN(g + relu(Wg [g, mean_all(v), mean_all(e), mean_all(h)]))
```

`LN` is `torch.nn.LayerNorm(D)` with the default `eps = 1e-5`.

Heads: `vertex_policy(v)` has 2 outputs per vertex (settlement, city),
`edge_policy(e)` 1 (road), `hex_policy(h)` 1 (robber), `global_policy(g)` 97
(everything from index 199 up). `value = value_out(relu(value_hidden(g)))` and
`aux = aux_out(relu(aux_hidden(g)))`.

Tensor order: `embed_hex`, `embed_vertex`, `embed_edge`, `embed_global`; then per
block `vertex_update`, `vertex_norm`, `edge_update`, `edge_norm`, `hex_update`,
`hex_norm`, `global_update`, `global_norm`; then `vertex_policy`, `edge_policy`,
`hex_policy`, `global_policy`, `value_hidden`, `value_out`, `aux_hidden`,
`aux_out`.

With `D = 64`, `L = 6` this is about 370k parameters; `D = 72` is about 470k.

## MLP (`arch = 1`)

`x = [hex, vertex, edge, global]` flattened in that order, then `L >= 1` times
`x = relu(Linear(x))` (the first maps the input width to `D`), then
`policy`, `value` and `aux` are one `Linear` each off `x`.

Tensor order: the `L` hidden layers, `policy`, `value`, `aux`.
