"""Decision records: the on-disk format and self-play generation.

One record is one decision (a position with more than one legal action):

``hex`` [19, 18], ``vertex`` [54, 15], ``edge`` [72, 5], ``global`` [78],
``mask`` [296]      the observation, egocentric (see ``features.py``)
``action``          index of the action taken
``winner``          winner relative to the acting seat, -1 if truncated
``placement`` [4]   per relative seat, 0 = 1st
``vps`` [4]         per relative seat, final
``visits`` [296]    optional, search visit counts (Expert Iteration)
``obs_schema``      which encoder wrote the features (a scalar, see features.py)

Widths shown are ``MOCK_OBS``; ``catan-obs`` data has its own.

NPZ stores one array per field, stacked over records. JSONL stores one record
per line.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import actions as A
from . import features as F
from .budget import Budget
from .env import EnvProtocol, GameResult, play_round
from .policy import Policy

_TARGETS = ("action", "winner", "placement", "vps")


def outcome_targets(result: GameResult, seat: int) -> tuple[int, np.ndarray, np.ndarray]:
    """``(winner, placement, vps)`` as seen from ``seat``.

    Placement is the number of seats that did strictly better, so ties share the
    better place. The winner is first whatever the scores say.
    """
    order = [(seat + rel) % 4 for rel in range(4)]
    score = np.array([result.vps[s] + (100 if s == result.winner else 0) for s in order])
    placement = (score[None, :] > score[:, None]).sum(-1)
    winner = -1 if result.winner < 0 else (result.winner - seat) % 4
    return winner, placement.astype(np.int64), np.array([result.vps[s] for s in order], np.float32)


@dataclass
class Dataset:
    obs: F.Obs
    action: np.ndarray  # [N] int64
    winner: np.ndarray  # [N] int64
    placement: np.ndarray  # [N, 4] int64
    vps: np.ndarray  # [N, 4] float32
    visits: np.ndarray | None = None  # [N, 296] float32

    def __len__(self) -> int:
        return len(self.action)

    def __getitem__(self, i) -> Dataset:
        return Dataset(
            self.obs[i],
            *(getattr(self, k)[i] for k in _TARGETS),
            None if self.visits is None else self.visits[i],
        )

    @staticmethod
    def cat(items: list[Dataset]) -> Dataset:
        return Dataset(
            F.Obs.cat([d.obs for d in items]),
            *(np.concatenate([getattr(d, k) for d in items]) for k in _TARGETS),
            # Search targets survive only if every part has them.
            None
            if any(d.visits is None for d in items)
            else np.concatenate([d.visits for d in items]),
        )

    def augment(self, k: np.ndarray) -> Dataset:
        """Apply D6 symmetry ``k[i]`` to record ``i``."""
        k = np.asarray(k)
        rows = np.arange(len(self))
        visits = None
        if self.visits is not None:
            visits = np.empty_like(self.visits)
            visits[rows[:, None], A.ACTION_PERM[k]] = self.visits
        return Dataset(
            self.obs.augment(k),
            A.ACTION_PERM[k, self.action],
            self.winner,
            self.placement,
            self.vps,
            visits,
        )

    def validate(self) -> Dataset:
        rows = np.arange(len(self))
        for name, shape in self.obs.spec().shapes().items():
            got = self.obs.arrays()[name].shape
            if got != (len(self), *shape):
                raise ValueError(f"{name}: shape {got}, expected {(len(self), *shape)}")
        if not self.obs.mask[rows, self.action].all():
            raise ValueError("a recorded action is illegal under its own mask")
        if self.visits is not None and (self.visits * ~self.obs.mask).any():
            raise ValueError("visit counts on illegal actions")
        return self

    def save_npz(self, path: str | Path) -> None:
        arrays = self.obs.arrays() | {k: getattr(self, k) for k in _TARGETS}
        arrays["obs_schema"] = np.int64(self.obs.schema)
        if self.visits is not None:
            arrays["visits"] = self.visits
        np.savez_compressed(path, **arrays)


def _from_fields(d: dict) -> Dataset:
    schema = np.unique(d["obs_schema"])
    if len(schema) != 1:
        raise ValueError("one file, one observation schema")
    return Dataset(
        F.Obs.from_arrays(d, int(schema[0])),
        np.asarray(d["action"], np.int64),
        np.asarray(d["winner"], np.int64),
        np.asarray(d["placement"], np.int64),
        np.asarray(d["vps"], np.float32),
        np.asarray(d["visits"], np.float32) if "visits" in d else None,
    ).validate()


def load(path: str | Path) -> Dataset:
    """Read ``.npz`` or ``.jsonl``."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return _from_fields({k: z[k] for k in z.files})
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return _from_fields({k: [r[k] for r in rows] for k in rows[0]})


class Recorder:
    """Collects the decisions of each trajectory and labels them when its game ends."""

    def __init__(self):
        self._open: dict[Hashable, list[tuple]] = {}
        self._done: list[Dataset] = []

    def add(self, key: Hashable, obs: F.Obs, seat: int, action: int, visits=None) -> bool:
        """Keep one decision of a one-row ``obs``. A forced move is not one."""
        if obs.mask.sum() <= 1:
            return False
        self._open.setdefault(key, []).append((obs, seat, action, visits))
        return True

    def finish(self, key: Hashable, result: GameResult) -> None:
        steps = self._open.pop(key, None)
        if not steps:
            return
        labels = [outcome_targets(result, seat) for _, seat, _, _ in steps]
        visits = [v for *_, v in steps]
        self._done.append(
            Dataset(
                F.Obs.cat([s[0] for s in steps]),
                np.array([s[2] for s in steps], np.int64),
                np.array([w for w, _, _ in labels], np.int64),
                np.stack([p for _, p, _ in labels]),
                np.stack([v for _, _, v in labels]),
                None if visits[0] is None else np.stack(visits),
            )
        )

    def dataset(self) -> Dataset | None:
        """The finished games, or ``None`` if there are none."""
        return Dataset.cat(self._done) if self._done else None


def record_games(
    env: EnvProtocol,
    choose: Callable[[F.Obs, np.ndarray], tuple[np.ndarray, np.ndarray | None]],
    games: int,
    rng: np.random.Generator,
    budget: Budget | None = None,
) -> Dataset | None:
    """Play at least ``games`` games, whole rounds at a time, and record them.

    ``choose(obs, rows)`` returns an action for each listed game and, when a
    search picked them, its visit counts. Stops when the budget runs out,
    keeping the games that had finished; ``None`` if none had.
    """
    budget = budget or Budget()
    recorder = Recorder()

    def act(obs, seats, rows):
        actions, visits = choose(obs, rows)
        for j, i in enumerate(rows):
            searched = None if visits is None else visits[j]
            recorder.add(i, obs[i], int(seats[i]), int(actions[j]), searched)
        return actions

    for _ in range(0, games, env.num_envs):
        seeds = rng.integers(0, 2**31, env.num_envs)
        for i, result in enumerate(play_round(env, seeds, act, budget)):
            if result is not None:
                recorder.finish(i, result)
        if budget.expired():
            break
    return recorder.dataset()


def generate(
    env: EnvProtocol, teacher: Policy, games: int, seed: int, budget: Budget | None = None
) -> Dataset | None:
    """``record_games`` with ``teacher`` in every seat."""
    rng = np.random.default_rng(seed)

    def choose(obs, rows):
        return teacher.act(obs[rows], rng), None

    return record_games(env, choose, games, rng, budget)
