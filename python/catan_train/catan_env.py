"""The real engine, through ``catan_py.VecEnv`` (#10, #11).

Needs the ``catan-py`` extension in the environment. There is no
``clone_game``: the hidden cards never reach Python, and Expert Iteration
searches inside the engine, through ``search``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import features as F
from .env import GameResult


class CatanEnv:
    """Implements ``EnvProtocol``, with all four seats driven from Python."""

    obs_spec = F.CATAN_OBS

    def __init__(self, num_envs: int = 1, seed: int = 0, ports: str = "classic"):
        import catan_py

        built = F.ObsSpec(
            catan_py.OBS_SCHEMA,
            catan_py.F_HEX,
            catan_py.F_VERTEX,
            catan_py.F_EDGE,
            catan_py.F_GLOBAL,
        )
        if built != self.obs_spec:
            raise RuntimeError(f"catan_py encodes {built}, this package expects {self.obs_spec}")
        self.num_envs = num_envs
        self._env = catan_py.VecEnv(
            num_envs,
            seed=seed,
            seats=["agent"] * 4,
            shuffle_seats=False,
            auto_reset=False,
            ports=ports,
        )
        self.reset([seed + i for i in range(num_envs)])

    def reset(self, seeds: Sequence[int]) -> None:
        self._obs, info = self._env.reset([int(s) for s in seeds])
        self._seat = np.array(info["seat"], np.int64)
        self._reported = np.zeros(self.num_envs, bool)

    def observe(self) -> tuple[F.Obs, np.ndarray]:
        # The extension overwrites its arrays on the next call.
        arrays = (
            np.array(self._obs[key]) for key in ("hex", "vertex", "edge", "global", "action_mask")
        )
        return F.Obs(*arrays, schema=self.obs_spec.schema), self._seat.copy()

    def search(self, rows: Sequence[int], **kwargs) -> np.ndarray:
        """``catan_py.VecEnv.search`` over the listed games."""
        return self._env.search([int(i) for i in rows], **kwargs)

    def step(self, actions: np.ndarray) -> list[GameResult | None]:
        self._obs, _, done, info = self._env.step(np.asarray(actions, np.int64))
        self._seat = np.array(info["seat"], np.int64)
        out: list[GameResult | None] = [None] * self.num_envs
        for i in np.flatnonzero(done & ~self._reported):
            out[i] = GameResult(int(info["winner"][i]), tuple(int(v) for v in info["vps"][i]))
            self._reported[i] = True
        return out
