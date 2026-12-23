"""Elo and a sequential test for one candidate seat against three baseline seats.

Under Plackett-Luce, a candidate of relative strength ``r = 10**(elo/400)``
wins with probability ``r / (r + 3)``; equal strength is 25%.

The observation is a *block*: one board seed with the candidate in each of the
four seats, scored as the fraction of the four games it won. Games inside a
block share a board, so they are not independent; blocks are. The test is the
normal-approximation GSPRT on block scores that Fishtest uses for game pairs.

A stopgap until ``catan-arena`` (issue #32).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def elo_to_winrate(elo: float) -> float:
    r = 10 ** (elo / 400)
    return r / (r + 3)


def winrate_to_elo(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return 400 * math.log10(3 * p / (1 - p))


@dataclass(frozen=True)
class SPRT:
    elo0: float = 0.0
    elo1: float = 20.0
    alpha: float = 0.05
    beta: float = 0.05
    min_blocks: int = 32  # the variance estimate is not usable before this

    @property
    def bounds(self) -> tuple[float, float]:
        return math.log(self.beta / (1 - self.alpha)), math.log((1 - self.beta) / self.alpha)

    def llr(self, blocks: list[float]) -> float:
        if len(blocks) < 2:
            return 0.0
        s0, s1 = elo_to_winrate(self.elo0), elo_to_winrate(self.elo1)
        var = max(float(np.var(blocks, ddof=1)), 1e-3)
        return len(blocks) * (s1 - s0) * (2 * float(np.mean(blocks)) - s0 - s1) / (2 * var)

    def verdict(self, blocks: list[float]) -> str:
        """``"H1"`` (at least elo1), ``"H0"`` (no better than elo0) or ``"continue"``."""
        if len(blocks) < self.min_blocks:
            return "continue"
        lower, upper = self.bounds
        llr = self.llr(blocks)
        return "H1" if llr >= upper else "H0" if llr <= lower else "continue"


def summarize(blocks: list[float]) -> dict[str, float | list[float]]:
    """Win rate, Elo and a 95% interval clustered by block."""
    mean = float(np.mean(blocks))
    half = 1.96 * float(np.std(blocks, ddof=1)) / math.sqrt(len(blocks)) if len(blocks) > 1 else 1.0
    return {
        "win_rate": mean,
        "elo": winrate_to_elo(mean),
        "elo_ci95": [winrate_to_elo(mean - half), winrate_to_elo(mean + half)],
    }
