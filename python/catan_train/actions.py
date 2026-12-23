"""The engine's flat action space (``crates/catan-core/src/action.rs``).

``flat = OFFSET[kind] + arg``. Seats are egocentric everywhere on the Python
side: ``steal`` arg 0 is the acting player, 1 the next seat in turn order, and
so on. An environment adapter translates to the engine's absolute seat.
"""

from __future__ import annotations

import numpy as np

from . import topology as topo

N_RESOURCES = 5
N_PLAYERS = 4

KINDS: tuple[tuple[str, int], ...] = (
    ("settlement", topo.N_VERTICES),
    ("city", topo.N_VERTICES),
    ("road", topo.N_EDGES),
    ("robber", topo.N_HEXES),
    ("trade", 75),
    ("roll", 1),
    ("end_turn", 1),
    ("buy_dev", 1),
    ("knight", 1),
    ("road_building", 1),
    ("year_of_plenty", 1),
    ("monopoly", 1),
    ("discard", N_RESOURCES),
    ("choose", N_RESOURCES),
    ("steal", N_PLAYERS),
    ("skip", 1),
)


def layout(fields) -> tuple[dict[str, slice], int]:
    """Consecutive slices for ``(name, width)`` pairs, and their total width."""
    out, n = {}, 0
    for name, width in fields:
        out[name] = slice(n, n + width)
        n += width
    return out, n


SLICE, ACTION_SPACE = layout(KINDS)
OFFSET = {name: s.start for name, s in SLICE.items()}
assert ACTION_SPACE == 296

# Everything after the four board-shaped kinds comes from the global stream.
N_BOARD_ACTIONS = OFFSET["trade"]
N_GLOBAL_ACTIONS = ACTION_SPACE - N_BOARD_ACTIONS


def index(kind: str, arg: int = 0) -> int:
    return OFFSET[kind] + arg


def _action_perms() -> np.ndarray:
    out = np.tile(np.arange(ACTION_SPACE, dtype=np.int64), (topo.N_SYMMETRIES, 1))
    for k in range(topo.N_SYMMETRIES):
        for name, perm in (
            ("settlement", topo.VERTEX_PERM[k]),
            ("city", topo.VERTEX_PERM[k]),
            ("road", topo.EDGE_PERM[k]),
            ("robber", topo.HEX_PERM[k]),
        ):
            out[k, SLICE[name]] = OFFSET[name] + perm
    return out


ACTION_PERM = _action_perms()
"""``[12, 296]``: ``ACTION_PERM[k][a]`` is the image of action ``a``."""
