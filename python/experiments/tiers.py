"""The three training-budget tracks. The budget covers training, data generation
included; the final evaluation is measured separately."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Tier:
    name: str
    max_seconds: float | None  # None: open, but disclosed in the record
    gpus: tuple[str, ...]  # Modal GPU strings; empty: any
    title: str


TIERS = {
    t.name: t
    for t in (
        Tier("T1", 15 * 60, ("L4", "T4"), "Entry"),
        Tier("T2", 2 * 60 * 60, ("A100", "H100"), "Mid"),
        Tier("T3", None, (), "Flagship / Open"),
    )
}


def budget_seconds(tier: str, requested: float | None) -> float | None:
    """The budget a run gets: what it asks for, never above its tier's cap."""
    cap = TIERS[tier].max_seconds
    if requested is None:
        return cap
    if requested <= 0 or (cap is not None and requested > cap):
        raise ValueError(f"budget_seconds={requested} outside tier {tier} (cap {cap})")
    return requested


def gpu_in_tier(tier: str, device_name: str | None) -> bool:
    gpus = TIERS[tier].gpus
    # Whole words only: "L4" must not match an L40S.
    return not gpus or any(re.search(rf"\b{g}\b", device_name or "") for g in gpus)
