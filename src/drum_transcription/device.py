"""Device detection for CPU, CUDA and Apple Silicon MPS."""

from __future__ import annotations

import logging

LOGGER = logging.getLogger(__name__)


def get_device(preferred: str | None = None) -> str:
    """Return a torch device string.

    Order: explicit ``preferred`` (if available) → CUDA → MPS → CPU.
    """
    import torch

    if preferred:
        if preferred == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if preferred == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS requested but not available")
        return preferred

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible experiments."""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    LOGGER.info("Random seed set to %s", seed)
