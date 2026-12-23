"""Outcome losses shared by the three training stages."""

from __future__ import annotations

import torch
import torch.nn.functional as tf

from .data import Dataset
from .model import ModelOutput


def outcome_losses(out: ModelOutput, batch: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """``(value, auxiliary)``.

    Value is the cross-entropy of the four-seat win distribution against who
    won. Truncated games (``winner == -1``) have no winner and no placement, so
    only their VP totals train.
    """
    device = out.value_logits.device
    winner, placement, vps = (
        torch.from_numpy(x).to(device) for x in (batch.winner, batch.placement, batch.vps)
    )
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
