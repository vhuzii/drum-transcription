"""Loss helpers for imbalanced multi-label onset detection."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def build_bce_loss(pos_weight: Sequence[float] | None = None) -> nn.BCEWithLogitsLoss:
    """Create ``BCEWithLogitsLoss``, optionally with per-class ``pos_weight``."""
    weight = None
    if pos_weight is not None:
        weight = torch.tensor(list(pos_weight), dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=weight)


def estimate_pos_weight(targets: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Estimate pos_weight = neg/pos per class from a ``[N, T, C]`` target tensor."""
    # Flatten time
    flat = targets.reshape(-1, targets.shape[-1])
    pos = flat.sum(dim=0).clamp_min(eps)
    neg = flat.shape[0] - pos
    return (neg / pos).clamp(max=100.0)
