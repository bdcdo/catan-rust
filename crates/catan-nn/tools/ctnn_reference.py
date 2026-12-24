"""PyTorch reference for the two `.ctnn` networks, and the exporter.

The executable form of ../FORMAT.md. A training pipeline can import `BoardGNN`,
`MlpNet` and `export` from here, or reimplement them and check itself against the
same fixtures.

Regenerate the Rust fixtures (needs torch and numpy):

    python crates/catan-nn/tools/ctnn_reference.py crates/catan-nn/tests/fixtures
"""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

N_HEXES, N_VERTICES, N_EDGES, ACTION_SPACE = 19, 54, 72, 296
ARCH_MLP, ARCH_GNN = 1, 2
GLOBAL_POLICY = ACTION_SPACE - (2 * N_VERTICES + N_EDGES + N_HEXES)

_TOPOLOGY = json.loads((Path(__file__).with_name("topology.json")).read_text())


def _mean_matrix(rows: list[list[int]], n_src: int) -> torch.Tensor:
    """`M @ x` is the mean of the source rows each destination is adjacent to."""
    m = torch.zeros(len(rows), n_src)
    for dst, srcs in enumerate(rows):
        for src in srcs:
            m[dst, src] = 1.0 / len(srcs)
    return m


def _incidence():
    edge_ends = _TOPOLOGY["edge_ends"]
    hex_vertices = _TOPOLOGY["hex_vertices"]
    vertex_hexes = [
        [h for h in range(N_HEXES) if v in hex_vertices[h]] for v in range(N_VERTICES)
    ]
    vertex_edges = [
        [e for e in range(N_EDGES) if v in edge_ends[e]] for v in range(N_VERTICES)
    ]
    return (
        _mean_matrix(vertex_hexes, N_HEXES),
        _mean_matrix(vertex_edges, N_EDGES),
        _mean_matrix(edge_ends, N_VERTICES),
        _mean_matrix(hex_vertices, N_VERTICES),
    )


class Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.vertex_update, self.vertex_norm = nn.Linear(4 * d, d), nn.LayerNorm(d)
        self.edge_update, self.edge_norm = nn.Linear(3 * d, d), nn.LayerNorm(d)
        self.hex_update, self.hex_norm = nn.Linear(3 * d, d), nn.LayerNorm(d)
        self.global_update, self.global_norm = nn.Linear(4 * d, d), nn.LayerNorm(d)


class BoardGNN(nn.Module):
    """Inputs are batched: [B, 19, f_hex], [B, 54, f_vertex], [B, 72, f_edge], [B, f_global]."""

    arch = ARCH_GNN

    def __init__(self, dims, width=64, layers=6, aux_dim=16, obs_schema=0):
        super().__init__()
        f_hex, f_vertex, f_edge, f_global = dims
        self.dims, self.width, self.aux_dim, self.obs_schema = dims, width, aux_dim, obs_schema
        d = width
        self.embed_hex = nn.Linear(f_hex, d)
        self.embed_vertex = nn.Linear(f_vertex, d)
        self.embed_edge = nn.Linear(f_edge, d)
        self.embed_global = nn.Linear(f_global, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(layers)])
        self.vertex_policy = nn.Linear(d, 2)
        self.edge_policy = nn.Linear(d, 1)
        self.hex_policy = nn.Linear(d, 1)
        self.global_policy = nn.Linear(d, GLOBAL_POLICY)
        self.value_hidden, self.value_out = nn.Linear(d, d), nn.Linear(d, 4)
        self.aux_hidden, self.aux_out = nn.Linear(d, d), nn.Linear(d, aux_dim)
        for name, m in zip(("vh", "ve", "ev", "hv"), _incidence()):
            self.register_buffer(name, m, persistent=False)

    @property
    def layers(self):
        return len(self.blocks)

    def forward(self, hexes, vertices, edges, glob):
        h = F.relu(self.embed_hex(hexes))
        v = F.relu(self.embed_vertex(vertices))
        e = F.relu(self.embed_edge(edges))
        g = F.relu(self.embed_global(glob))
        for b in self.blocks:
            gv = g.unsqueeze(1).expand(-1, N_VERTICES, -1)
            ge = g.unsqueeze(1).expand(-1, N_EDGES, -1)
            gh = g.unsqueeze(1).expand(-1, N_HEXES, -1)
            new_v = b.vertex_update(torch.cat([v, self.vh @ h, self.ve @ e, gv], -1))
            new_e = b.edge_update(torch.cat([e, self.ev @ v, ge], -1))
            new_h = b.hex_update(torch.cat([h, self.hv @ v, gh], -1))
            new_g = b.global_update(torch.cat([g, v.mean(1), e.mean(1), h.mean(1)], -1))
            v = b.vertex_norm(v + F.relu(new_v))
            e = b.edge_norm(e + F.relu(new_e))
            h = b.hex_norm(h + F.relu(new_h))
            g = b.global_norm(g + F.relu(new_g))
        vp = self.vertex_policy(v)
        policy = torch.cat(
            [
                vp[..., 0],
                vp[..., 1],
                self.edge_policy(e).squeeze(-1),
                self.hex_policy(h).squeeze(-1),
                self.global_policy(g),
            ],
            -1,
        )
        value = self.value_out(F.relu(self.value_hidden(g)))
        aux = self.aux_out(F.relu(self.aux_hidden(g)))
        return policy, value, aux

    def ordered_modules(self):
        yield from (self.embed_hex, self.embed_vertex, self.embed_edge, self.embed_global)
        for b in self.blocks:
            yield from (b.vertex_update, b.vertex_norm, b.edge_update, b.edge_norm)
            yield from (b.hex_update, b.hex_norm, b.global_update, b.global_norm)
        yield from (self.vertex_policy, self.edge_policy, self.hex_policy, self.global_policy)
        yield from (self.value_hidden, self.value_out, self.aux_hidden, self.aux_out)


class MlpNet(nn.Module):
    arch = ARCH_MLP

    def __init__(self, dims, width=256, layers=2, aux_dim=16, obs_schema=0):
        super().__init__()
        f_hex, f_vertex, f_edge, f_global = dims
        self.dims, self.width, self.aux_dim, self.obs_schema = dims, width, aux_dim, obs_schema
        n_in = N_HEXES * f_hex + N_VERTICES * f_vertex + N_EDGES * f_edge + f_global
        self.hidden = nn.ModuleList(
            [nn.Linear(n_in if i == 0 else width, width) for i in range(layers)]
        )
        self.policy = nn.Linear(width, ACTION_SPACE)
        self.value = nn.Linear(width, 4)
        self.aux = nn.Linear(width, aux_dim)

    @property
    def layers(self):
        return len(self.hidden)

    def forward(self, hexes, vertices, edges, glob):
        x = torch.cat([hexes.flatten(1), vertices.flatten(1), edges.flatten(1), glob], -1)
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.policy(x), self.value(x), self.aux(x)

    def ordered_modules(self):
        yield from self.hidden
        yield from (self.policy, self.value, self.aux)


def export(model: BoardGNN | MlpNet, path: str | Path) -> None:
    """Write `model` as a `.ctnn` v1 file."""
    chunks = []
    for m in model.ordered_modules():
        for t in (m.weight, m.bias):
            chunks.append(t.detach().cpu().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())
    payload = b"".join(chunks)
    head = struct.pack(
        "<4s11IQ",
        b"CTNN",
        1,
        model.arch,
        model.obs_schema,
        *model.dims,
        model.width,
        model.layers,
        ACTION_SPACE,
        model.aux_dim,
        len(payload) // 4,
    )
    crc = zlib.crc32(payload, zlib.crc32(head))
    Path(path).write_bytes(head + struct.pack("<II", crc, 0) + payload)


def _f32(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().numpy().astype("<f4").tobytes()


def write_fixtures(out: Path) -> None:
    """Small networks, fixed inputs, and what PyTorch computes for them.

    `<name>.input.f32` is hex, vertex, edge, global; `<name>.output.f32` is
    policy, value, aux.
    """
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261223)
    dims = (3, 4, 2, 5)
    models = {
        "gnn": BoardGNN(dims, width=8, layers=3, aux_dim=16),
        "mlp": MlpNet(dims, width=8, layers=2, aux_dim=16),
    }
    for name, model in models.items():
        model.eval()
        inputs = [
            torch.randn(1, N_HEXES, dims[0]),
            torch.randn(1, N_VERTICES, dims[1]),
            torch.randn(1, N_EDGES, dims[2]),
            torch.randn(1, dims[3]),
        ]
        with torch.no_grad():
            outputs = model(*inputs)
        export(model, out / f"{name}.ctnn")
        (out / f"{name}.input.f32").write_bytes(b"".join(_f32(t) for t in inputs))
        (out / f"{name}.output.f32").write_bytes(b"".join(_f32(t) for t in outputs))


if __name__ == "__main__":
    write_fixtures(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
