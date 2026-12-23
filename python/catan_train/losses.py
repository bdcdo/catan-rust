"""Outcome losses shared by the three training stages."""

from __future__ import annotations

import torch
import torch.nn.functional as tf

from .model import ModelOutput


def outcome_losses(
    out: ModelOutput, winner: torch.Tensor, placement: torch.Tensor, vps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(value, auxiliary)``.

    Value is the cross-entropy of the four-seat win distribution against who
    won. Truncated games (``winner == -1``) have no winner and no placement, so
    only their VP totals train.
    """
    decided = (winner >= 0).float()
    n = decided.sum().clamp(min=1)
    value = (
        tf.cross_entropy(out.value_logits, winner.clamp(min=0), reduction="none") * decided
    ).sum()
    place = tf.cross_entropy(
        out.placement_logits.transpose(1, 2), placement, reduction="none"
    ).mean(-1)
    aux = (place * decided).sum() / n + tf.mse_loss(out.vps, vps / 10)
    return value / n, aux
