"""Evaluate a BoardGNN with MLX, on the GPU of an Apple silicon Mac.

The forward pass of :class:`~catan_train.model.BoardGNN` from the same ``.ctnn``
that ``catan-nn`` reads. Training stays in torch; this only evaluates, for search
leaves collected into batches: one position at a time, the CPU is faster.

Needs the ``mlx`` extra: ``pip install -e './python[mlx]'``.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from . import ctnn
from . import topology as topo

# MLX keeps freed buffers to reuse, per size. With a batch size that varies, the
# default limit let 5 GB pile up on an 8 GB Mac.
CACHE_BYTES = 512 << 20


class MlxEvaluator:
    """``evaluator(flat) -> (policy, value, aux)``, like ``catan_py.Network.forward``.

    ``flat`` is ``[B, flat_dim]`` float32, one position per row as in
    ``VecEnv``'s ``obs["flat"]``: hex, vertex, edge and global features. The
    outputs are NumPy float32 logits, unmasked: policy ``[B, 296]``, value
    ``[B, 4]`` in the seat order of the features, aux ``[B, A]``.

    ``B`` may change from call to call; MLX compiles the graph once per size.
    Call it from one thread. Build a new one to pick up new weights. Building one
    caps MLX's buffer cache at ``CACHE_BYTES``, for the whole process.
    """

    def __init__(self, path: str | Path):
        model = ctnn.load_ctnn(path)  # every check the format asks for
        self.config = c = model.config
        self._sizes = (
            topo.N_HEXES * c.f_hex,
            topo.N_VERTICES * c.f_vertex,
            topo.N_EDGES * c.f_edge,
            c.f_global,
        )
        self.flat_dim = sum(self._sizes)
        self._w = {name: mx.array(t.numpy()) for name, t in model.state_dict().items()}
        self._vh, self._ve, self._ev, self._hv = (
            mx.array(getattr(model, name).numpy()) for name in ("vh", "ve", "ev", "hv")
        )
        self._run = mx.compile(self._forward)
        mx.set_cache_limit(CACHE_BYTES)

    def __call__(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if flat.ndim != 2 or flat.shape[1] != self.flat_dim:
            raise ValueError(f"expected [B, {self.flat_dim}], got {list(flat.shape)}")
        # MLX takes no negative strides, and `flat` may be any view.
        outputs = self._run(mx.array(np.ascontiguousarray(flat, np.float32)))
        mx.eval(*outputs)
        return tuple(np.array(x) for x in outputs)

    def _linear(self, name: str, x: mx.array) -> mx.array:
        return x @ self._w[f"{name}.weight"].T + self._w[f"{name}.bias"]

    def _norm(self, name: str, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self._w[f"{name}.weight"], self._w[f"{name}.bias"], 1e-5)

    def _update(
        self, block: str, kind: str, own: mx.array, others: list[mx.array], shared: mx.array | None
    ) -> mx.array:
        """``LN(own + relu(W [own, *others, shared] + b))``.

        ``shared`` is the same for every node, so its share of the product is
        computed once per position and broadcast over them.
        """
        x = mx.concatenate((own, *others), -1)
        name = f"{block}.{kind}_update"
        if shared is None:
            y = self._linear(name, x)
        else:
            w, k = self._w[f"{name}.weight"], x.shape[-1]
            common = shared @ w[:, k:].T + self._w[f"{name}.bias"]
            y = x @ w[:, :k].T + common[:, None, :]
        return self._norm(f"{block}.{kind}_norm", own + mx.maximum(y, 0))

    def _forward(self, flat: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        c, batch = self.config, flat.shape[0]
        ends = np.cumsum(self._sizes).tolist()
        hex_, vertex, edge, global_ = mx.split(flat, ends[:-1], axis=1)

        def embed(name, x):
            return mx.maximum(self._linear(name, x), 0)

        h = embed("embed_hex", hex_.reshape(batch, topo.N_HEXES, c.f_hex))
        v = embed("embed_vertex", vertex.reshape(batch, topo.N_VERTICES, c.f_vertex))
        e = embed("embed_edge", edge.reshape(batch, topo.N_EDGES, c.f_edge))
        g = embed("embed_global", global_)

        for i in range(c.layers):
            block = f"blocks.{i}"
            new_v = self._update(block, "vertex", v, [self._vh @ h, self._ve @ e], g)
            new_e = self._update(block, "edge", e, [self._ev @ v], g)
            new_h = self._update(block, "hex", h, [self._hv @ v], g)
            g = self._update(block, "global", g, [v.mean(1), e.mean(1), h.mean(1)], None)
            h, v, e = new_h, new_v, new_e

        per_vertex = self._linear("vertex_policy", v)
        policy = mx.concatenate(
            (
                per_vertex[..., 0],
                per_vertex[..., 1],
                self._linear("edge_policy", e)[..., 0],
                self._linear("hex_policy", h)[..., 0],
                self._linear("global_policy", g),
            ),
            -1,
        )
        value = self._linear("value_out", mx.maximum(self._linear("value_hidden", g), 0))
        aux = self._linear("aux_out", mx.maximum(self._linear("aux_hidden", g), 0))
        return policy, value, aux
