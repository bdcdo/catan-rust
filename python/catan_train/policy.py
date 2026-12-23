"""Things that pick actions from a batch of observations."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch

from . import actions as A
from . import features as F
from .model import BoardGNN


class Policy(Protocol):
    def act(self, obs: F.Obs, rng: np.random.Generator) -> np.ndarray: ...


class RandomPolicy:
    def act(self, obs: F.Obs, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.choice(np.flatnonzero(m)) for m in obs.mask])


def sample_rows(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row of a ``[B, N]`` matrix of non-negative weights."""
    cum = probs.cumsum(-1)
    u = rng.random((len(probs), 1)) * cum[:, -1:]
    # The first index whose cumulative weight passes u always has positive weight.
    return (cum <= u).sum(-1)


class NetworkPolicy:
    def __init__(self, model: BoardGNN, greedy: bool = False):
        self.model, self.greedy = model, greedy

    def act(self, obs: F.Obs, rng: np.random.Generator) -> np.ndarray:
        with torch.no_grad():
            logits = self.model.forward_obs(obs).logits
        if self.greedy:
            return logits.argmax(-1).cpu().numpy()
        return sample_rows(logits.double().softmax(-1).cpu().numpy(), rng)


class BuildFirstPolicy:
    """Upgrade if possible, else settle if possible, else uniform over legal.

    A cheap teacher that only reads the action space, so it gives imitation
    something to learn before there are trajectories from a real bot.
    """

    def act(self, obs: F.Obs, rng: np.random.Generator) -> np.ndarray:
        out = []
        for mask in obs.mask:
            for kind in ("city", "settlement"):
                legal = np.flatnonzero(mask[A.SLICE[kind]]) + A.SLICE[kind].start
                if len(legal):
                    break
            else:
                legal = np.flatnonzero(mask)
            out.append(rng.choice(legal))
        return np.array(out)
