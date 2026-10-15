"""Lightweight training-time augmentations on waveforms."""

from __future__ import annotations

import numpy as np
import torch


def add_gaussian_noise(
    waveform: torch.Tensor,
    *,
    std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Add small Gaussian noise to a waveform tensor."""
    rng = rng or np.random.default_rng()
    noise = torch.as_tensor(
        rng.normal(0.0, std, size=tuple(waveform.shape)),
        dtype=waveform.dtype,
        device=waveform.device,
    )
    return waveform + noise


def random_gain(
    waveform: torch.Tensor,
    *,
    low: float = 0.7,
    high: float = 1.1,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply a random gain factor."""
    rng = rng or np.random.default_rng()
    gain = float(rng.uniform(low, high))
    return waveform * gain
