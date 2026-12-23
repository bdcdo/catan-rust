"""Wall-clock budgets shared by the training loops."""

from __future__ import annotations

import time


class Budget:
    """``seconds=None`` never expires."""

    def __init__(self, seconds: float | None = None):
        self.seconds = seconds
        self.start = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        return float("inf") if self.seconds is None else max(self.seconds - self.elapsed(), 0.0)

    def expired(self) -> bool:
        return self.remaining() <= 0

    def slice(self, share: float) -> "Budget":
        """A sub-budget of ``share`` of what is left."""
        return Budget(None if self.seconds is None else self.remaining() * share)
