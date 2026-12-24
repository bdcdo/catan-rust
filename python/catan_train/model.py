"""BoardGNN: residual message passing over hexes, vertices, edges and a global node.

The architecture is ``catan-nn``'s ``arch = 2``: module names, order and
arithmetic follow ``crates/catan-nn/FORMAT.md`` (issue #31), so a state dict
here is a ``.ctnn`` payload there. Each of the ``layers`` blocks updates the
four node sets from the previous block's values, with unweighted means::

    v' = LN(v + relu(Wv [v, mean_adjacent_hexes(h), mean_incident_edges(e), g]))
    e' = LN(e + relu(We [e, mean_endpoints(v), g]))
    h' = LN(h + relu(Wh [h, mean_corners(v), g]))
    g' = LN(g + relu(Wg [g, mean_all(v), mean_all(e), mean_all(h)]))

Policy logits come from the node that the action acts on. Because every
aggregation is symmetric, the network is exactly equivariant to the 12 board
symmetries: D6 augmentation cannot change what this model learns.

The default width is 72, about 0.48M parameters on ``catan-obs`` inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import actions as A
from . import features as F
from . import topology as topo

# 4 seats x 4 finishing places, then the 4 final VP totals / 10.
AUX_DIM = 20


@dataclass(frozen=True)
class ModelConfig:
    width: int = 72
    layers: int = 6
    f_hex: int = F.CATAN_OBS.f_hex
    f_vertex: int = F.CATAN_OBS.f_vertex
    f_edge: int = F.CATAN_OBS.f_edge
    f_global: int = F.CATAN_OBS.f_global
    obs_schema: int = F.CATAN_OBS.schema
    aux_dim: int = AUX_DIM

    @staticmethod
    def for_spec(spec: F.ObsSpec, **kwargs) -> ModelConfig:
        return ModelConfig(
            f_hex=spec.f_hex,
            f_vertex=spec.f_vertex,
            f_edge=spec.f_edge,
            f_global=spec.f_global,
            obs_schema=spec.schema,
            **kwargs,
        )

    def input_shapes(self) -> list[tuple[int, ...]]:
        """One row of hex, vertex, edge and global features, in the order the
        flat observation holds them."""
        spec = F.ObsSpec(
            self.obs_schema, self.f_hex, self.f_vertex, self.f_edge, self.f_global
        )
        shapes = spec.shapes()
        return [shapes[kind] for kind in F.OBS_KEYS[:4]]


def mean_adjacency(incidence: np.ndarray) -> torch.Tensor:
    """Row-normalise an incidence matrix so that ``A @ x`` is a mean."""
    return torch.from_numpy(incidence / incidence.sum(axis=1, keepdims=True))


class _Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.vertex_update, self.vertex_norm = nn.Linear(4 * d, d), nn.LayerNorm(d)
        self.edge_update, self.edge_norm = nn.Linear(3 * d, d), nn.LayerNorm(d)
        self.hex_update, self.hex_norm = nn.Linear(3 * d, d), nn.LayerNorm(d)
        self.global_update, self.global_norm = nn.Linear(4 * d, d), nn.LayerNorm(d)


@dataclass
class ModelOutput:
    logits: torch.Tensor  # [B, 296], illegal entries set to the dtype minimum
    value_logits: torch.Tensor  # [B, 4], softmax = P(seat wins), egocentric
    aux: torch.Tensor  # [B, aux_dim], raw

    @property
    def placement_logits(self) -> torch.Tensor:
        """``[B, 4, 4]``: per seat, over 1st..4th."""
        return self.aux[:, :16].reshape(-1, 4, 4)

    @property
    def vps(self) -> torch.Tensor:
        """``[B, 4]``: expected final VPs / 10."""
        return self.aux[:, 16:20]

    def win_probs(self) -> torch.Tensor:
        return self.value_logits.softmax(-1)

    def log_probs(self) -> torch.Tensor:
        return self.logits.log_softmax(-1)


class BoardGNN(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        d = config.width
        self.embed_hex = nn.Linear(config.f_hex, d)
        self.embed_vertex = nn.Linear(config.f_vertex, d)
        self.embed_edge = nn.Linear(config.f_edge, d)
        self.embed_global = nn.Linear(config.f_global, d)
        self.blocks = nn.ModuleList(_Block(d) for _ in range(config.layers))
        self.vertex_policy = nn.Linear(d, 2)  # settlement, city
        self.edge_policy = nn.Linear(d, 1)  # road
        self.hex_policy = nn.Linear(d, 1)  # robber
        self.global_policy = nn.Linear(d, A.N_GLOBAL_ACTIONS)
        self.value_hidden, self.value_out = nn.Linear(d, d), nn.Linear(d, 4)
        self.aux_hidden, self.aux_out = nn.Linear(d, d), nn.Linear(d, config.aux_dim)
        vh, ve = topo.incidence_vertex_hex(), topo.incidence_vertex_edge()
        for name, m in (("vh", vh), ("ve", ve), ("ev", ve.T), ("hv", vh.T)):
            # "ab" aggregates b nodes into a nodes.
            self.register_buffer(name, mean_adjacency(m), persistent=False)

    def forward(
        self,
        hex: torch.Tensor,
        vertex: torch.Tensor,
        edge: torch.Tensor,
        global_: torch.Tensor,
        mask: torch.Tensor,
    ) -> ModelOutput:
        h = self.embed_hex(hex).relu()
        v = self.embed_vertex(vertex).relu()
        e = self.embed_edge(edge).relu()
        g = self.embed_global(global_).relu()
        for b in self.blocks:
            to_v, to_e, to_h = (g.unsqueeze(1).expand_as(x) for x in (v, e, h))
            new_v = b.vertex_update(torch.cat((v, self.vh @ h, self.ve @ e, to_v), -1))
            new_e = b.edge_update(torch.cat((e, self.ev @ v, to_e), -1))
            new_h = b.hex_update(torch.cat((h, self.hv @ v, to_h), -1))
            new_g = b.global_update(torch.cat((g, v.mean(1), e.mean(1), h.mean(1)), -1))
            v = b.vertex_norm(v + new_v.relu())
            e = b.edge_norm(e + new_e.relu())
            h = b.hex_norm(h + new_h.relu())
            g = b.global_norm(g + new_g.relu())

        per_vertex = self.vertex_policy(v)
        logits = torch.cat(
            (
                per_vertex[..., 0],
                per_vertex[..., 1],
                self.edge_policy(e).squeeze(-1),
                self.hex_policy(h).squeeze(-1),
                self.global_policy(g),
            ),
            -1,
        )
        return ModelOutput(
            # The most negative float: an illegal action has probability exactly 0.
            logits=logits.masked_fill(~mask, torch.finfo(logits.dtype).min),
            value_logits=self.value_out(self.value_hidden(g).relu()),
            aux=self.aux_out(self.aux_hidden(g).relu()),
        )

    def forward_obs(self, obs: F.Obs) -> ModelOutput:
        if obs.schema != self.config.obs_schema:
            raise ValueError(
                f"model expects observation schema {self.config.obs_schema}, got {obs.schema}"
            )
        if not obs.mask.any(-1).all():  # checked here, before the arrays leave the host
            raise ValueError("every row needs at least one legal action")
        device = next(self.parameters()).device
        return self(*(torch.from_numpy(a).to(device) for a in obs.arrays().values()))

    def ordered_modules(self):
        """Every weighted module, in ``.ctnn`` payload order."""
        yield from (self.embed_hex, self.embed_vertex, self.embed_edge, self.embed_global)
        for b in self.blocks:
            yield from (b.vertex_update, b.vertex_norm, b.edge_update, b.edge_norm)
            yield from (b.hex_update, b.hex_norm, b.global_update, b.global_norm)
        yield from (self.vertex_policy, self.edge_policy, self.hex_policy, self.global_policy)
        yield from (self.value_hidden, self.value_out, self.aux_hidden, self.aux_out)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
