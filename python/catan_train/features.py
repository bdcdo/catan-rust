"""Observations and their widths.

Two layouts exist:

- ``CATAN_OBS`` (schema 1) is ``catan_obs::encode``, the encoder of issue #30.
  Only its widths are recorded here; its columns are defined in Rust.
- ``MOCK_OBS`` (schema 0) is what ``MockCatanEnv`` produces, laid out below.

The schema id travels with the data and into ``.ctnn`` files, and a model
refuses observations of another schema.

Both are egocentric, seats ``(me, +1, +2, +3)``, and hold nothing about an
opponent's hidden cards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import actions as A
from . import topology as topo


@dataclass(frozen=True)
class ObsSpec:
    schema: int
    f_hex: int
    f_vertex: int
    f_edge: int
    f_global: int

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "hex": (topo.N_HEXES, self.f_hex),
            "vertex": (topo.N_VERTICES, self.f_vertex),
            "edge": (topo.N_EDGES, self.f_edge),
            "global": (self.f_global,),
            "mask": (A.ACTION_SPACE,),
        }


CATAN_OBS = ObsSpec(schema=1, f_hex=19, f_vertex=25, f_edge=6, f_global=190)

HEX_FIELDS = (
    ("resource", 6),  # wood, brick, sheep, wheat, ore, desert
    ("number", 10),  # 2..6, 8..12
    ("pips", 1),  # pips / 5
    ("robber", 1),
)
VERTEX_FIELDS = (
    ("settlement_seat", 4),
    ("city_seat", 4),
    ("port", 6),  # five 2:1 kinds, then 3:1
    ("blocked", 1),  # distance rule
)
EDGE_FIELDS = (
    ("road_seat", 4),
    ("port", 1),
)
GLOBAL_FIELDS = (
    ("own_hand", 5),  # count / 19
    ("own_devs", 5),
    ("own_new_devs", 5),  # bought this turn
    ("bank", 5),  # count / 19
    ("dev_deck_size", 1),  # / 25
    ("hand_size", 4),  # per seat, / 19
    ("dev_count", 4),
    ("knights", 4),
    ("road_length", 4),  # / 15
    ("public_vps", 4),  # / 10
    ("largest_army", 4),
    ("longest_road", 4),
    ("roads_left", 4),
    ("settlements_left", 4),
    ("cities_left", 4),
    ("phase", 13),  # order of `Phase` in state.rs
    ("turn", 1),  # / 100
    ("discard_owed", 1),
    ("dev_played", 1),
    ("rolled", 1),
)


def _slices(fields) -> tuple[dict[str, slice], int]:
    out, n = {}, 0
    for name, width in fields:
        out[name] = slice(n, n + width)
        n += width
    return out, n


HEX, F_HEX = _slices(HEX_FIELDS)
VERTEX, F_VERTEX = _slices(VERTEX_FIELDS)
EDGE, F_EDGE = _slices(EDGE_FIELDS)
GLOBAL, F_GLOBAL = _slices(GLOBAL_FIELDS)

MOCK_OBS = ObsSpec(schema=0, f_hex=F_HEX, f_vertex=F_VERTEX, f_edge=F_EDGE, f_global=F_GLOBAL)

OBS_KEYS = ("hex", "vertex", "edge", "global", "mask")


@dataclass
class Obs:
    """A batch of observations as numpy arrays, leading dimension ``B``."""

    hex: np.ndarray
    vertex: np.ndarray
    edge: np.ndarray
    global_: np.ndarray
    mask: np.ndarray

    schema: int

    @staticmethod
    def zeros(batch: int, spec: ObsSpec) -> "Obs":
        arrays = [
            np.zeros((batch, *shape), dtype=bool if key == "mask" else np.float32)
            for key, shape in spec.shapes().items()
        ]
        return Obs(*arrays, schema=spec.schema)

    def arrays(self) -> dict[str, np.ndarray]:
        return dict(zip(OBS_KEYS, (self.hex, self.vertex, self.edge, self.global_, self.mask)))

    def spec(self) -> ObsSpec:
        a = self.arrays()
        return ObsSpec(self.schema, *(a[k].shape[-1] for k in OBS_KEYS[:4]))

    @staticmethod
    def from_arrays(d, schema: int) -> "Obs":
        arrays = (np.asarray(d[k], dtype=bool if k == "mask" else np.float32) for k in OBS_KEYS)
        return Obs(*arrays, schema=schema)

    def __len__(self) -> int:
        return len(self.mask)

    def __getitem__(self, i) -> "Obs":
        if isinstance(i, (int, np.integer)):
            i = slice(int(i), int(i) + 1)
        return Obs(*(a[i].copy() for a in self.arrays().values()), schema=self.schema)

    @staticmethod
    def cat(items: list["Obs"]) -> "Obs":
        if len({o.schema for o in items}) > 1:
            raise ValueError("cannot mix observation schemas")
        dicts = [o.arrays() for o in items]
        arrays = (np.concatenate([d[k] for d in dicts]) for k in OBS_KEYS)
        return Obs(*arrays, schema=items[0].schema)

    def augment(self, k: np.ndarray) -> "Obs":
        """Apply D6 symmetry ``k[b]`` to row ``b``.

        Exact when every feature belongs to its node and none encodes an
        absolute position or direction.
        """
        k = np.asarray(k)
        rows = np.arange(len(self))[:, None]
        empty = (np.empty_like(a) for a in self.arrays().values())
        out = Obs(*empty, schema=self.schema)
        # perm maps old -> new, so scatter rather than gather.
        out.hex[rows, topo.HEX_PERM[k]] = self.hex
        out.vertex[rows, topo.VERTEX_PERM[k]] = self.vertex
        out.edge[rows, topo.EDGE_PERM[k]] = self.edge
        out.global_[:] = self.global_
        out.mask[rows, A.ACTION_PERM[k]] = self.mask
        return out
