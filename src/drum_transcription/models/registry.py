"""Model registry: build CNN / CRNN from config names."""

from __future__ import annotations

from torch import nn

from drum_transcription.models.cnn import CNNBaseline
from drum_transcription.models.crnn import CRNN

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "cnn": CNNBaseline,
    "crnn": CRNN,
}


def build_model(
    name: str,
    *,
    n_classes: int,
    n_mels: int = 128,
    **kwargs: object,
) -> nn.Module:
    """Instantiate a model by registry name."""
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[key]
    return cls(n_classes=n_classes, n_mels=n_mels, **kwargs)  # type: ignore[call-arg]
