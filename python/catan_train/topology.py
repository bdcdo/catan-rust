"""Board graph of the engine, derived with the same numbering.

A port of ``crates/catan-core/src/topology/{coords,derive}.rs``. Hex, vertex and
edge ids are identical to the Rust ones; ``tests/test_topology.py`` checks them
against the snapshot in ``crates/catan-core/tests/topology_golden.rs``.

Also holds the 12 symmetries of the hexagon (D6) as index permutations. Every
``*_PERM[k]`` maps an old id to the id it lands on under symmetry ``k``.
"""

from __future__ import annotations

import math

import numpy as np

N_HEXES = 19
N_VERTICES = 54
N_EDGES = 72
N_SYMMETRIES = 12

# Corner offsets from a hex centre: N, NE, SE, S, SW, NW.
_CORNERS = ((0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1))


def _hex_axial() -> list[tuple[int, int]]:
    return [(q, r) for r in range(-2, 3) for q in range(max(-2, -2 - r), min(2, 2 - r) + 1)]


def _hex_center(q: int, r: int) -> tuple[int, int]:
    return 2 * q + r, -3 * r


HEX_AXIAL = _hex_axial()
HEX_CENTERS = [_hex_center(q, r) for q, r in HEX_AXIAL]

_RAW = [[(cx + dx, cy + dy) for dx, dy in _CORNERS] for cx, cy in HEX_CENTERS]

# Top row first (y descending), then left to right.
VERTEX_COORDS = sorted({p for corners in _RAW for p in corners}, key=lambda p: (-p[1], p[0]))
_VERTEX_ID = {p: i for i, p in enumerate(VERTEX_COORDS)}

HEX_VERTICES = [[_VERTEX_ID[p] for p in corners] for corners in _RAW]

EDGE_ENDS = sorted(
    {tuple(sorted((vs[c], vs[(c + 1) % 6]))) for vs in HEX_VERTICES for c in range(6)}
)
_EDGE_ID = {e: i for i, e in enumerate(EDGE_ENDS)}

HEX_EDGES = [
    [_EDGE_ID[tuple(sorted((vs[c], vs[(c + 1) % 6])))] for c in range(6)] for vs in HEX_VERTICES
]

assert len(HEX_AXIAL) == N_HEXES
assert len(VERTEX_COORDS) == N_VERTICES
assert len(EDGE_ENDS) == N_EDGES


def _coastline() -> list[int]:
    """The 30 one-hex edges in walk order, as ``derive.rs`` walks them."""
    sides = [e for es in HEX_EDGES for e in es]
    coast = [e for e in range(N_EDGES) if sides.count(e) == 1]
    walk = [coast[0]]
    at = EDGE_ENDS[coast[0]][1]
    while len(walk) < len(coast):
        walk.append(next(e for e in coast if e != walk[-1] and at in EDGE_ENDS[e]))
        a, b = EDGE_ENDS[walk[-1]]
        at = b if a == at else a
    return walk


COASTLINE = _coastline()

# ``PortLayout::edges`` of the engine.
PORT_EDGES = {
    name: [COASTLINE[i] for i in at]
    for name, at in (
        ("classic", (0, 3, 7, 10, 13, 17, 20, 23, 27)),
        ("shifted", (0, 3, 6, 10, 13, 16, 20, 23, 26)),
    )
}


def incidence_vertex_hex() -> np.ndarray:
    """``[54, 19]`` matrix, 1 where the vertex is a corner of the hex."""
    m = np.zeros((N_VERTICES, N_HEXES), dtype=np.float32)
    for h, vs in enumerate(HEX_VERTICES):
        m[vs, h] = 1.0
    return m


def incidence_vertex_edge() -> np.ndarray:
    """``[54, 72]`` matrix, 1 where the vertex is an endpoint of the edge."""
    m = np.zeros((N_VERTICES, N_EDGES), dtype=np.float32)
    for e, (a, b) in enumerate(EDGE_ENDS):
        m[a, e] = 1.0
        m[b, e] = 1.0
    return m


def incidence_edge_hex() -> np.ndarray:
    """``[72, 19]`` matrix, 1 where the edge is a side of the hex."""
    m = np.zeros((N_EDGES, N_HEXES), dtype=np.float32)
    for h, es in enumerate(HEX_EDGES):
        m[es, h] = 1.0
    return m


def _transform(p: tuple[int, int], k: int) -> tuple[int, int]:
    """Apply symmetry ``k`` to a point in vertex units.

    ``k < 6`` rotates by ``60 k`` degrees; ``k >= 6`` mirrors first. Vertex units
    are half a hex width in x and half a hex side in y, hence the ``sqrt(3)``.
    """
    x, y = p[0] * math.sqrt(3) / 2, p[1] / 2
    if k >= 6:
        x = -x
    a = math.radians(60 * (k % 6))
    x, y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    fx, fy = x * 2 / math.sqrt(3), y * 2
    ix, iy = round(fx), round(fy)
    assert abs(fx - ix) < 1e-6 and abs(fy - iy) < 1e-6, "not a lattice symmetry"
    return ix, iy


def _perms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_id = {p: i for i, p in enumerate(HEX_CENTERS)}
    hexes, vertices, edges = [], [], []
    for k in range(N_SYMMETRIES):
        vp = [_VERTEX_ID[_transform(p, k)] for p in VERTEX_COORDS]
        hexes.append([center_id[_transform(p, k)] for p in HEX_CENTERS])
        vertices.append(vp)
        edges.append([_EDGE_ID[tuple(sorted((vp[a], vp[b])))] for a, b in EDGE_ENDS])
    return tuple(np.array(x, dtype=np.int64) for x in (hexes, vertices, edges))


HEX_PERM, VERTEX_PERM, EDGE_PERM = _perms()
