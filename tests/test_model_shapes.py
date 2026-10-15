"""Shape tests for CNN and CRNN models."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drum_transcription.models.cnn import CNNBaseline
from drum_transcription.models.crnn import CRNN


@pytest.mark.parametrize(
    ("model_cls", "kwargs"),
    [
        (CNNBaseline, {"n_classes": 3, "n_mels": 128}),
        (CRNN, {"n_classes": 3, "n_mels": 128, "hidden_size": 32, "num_layers": 1}),
    ],
)
def test_model_output_shape(model_cls: type, kwargs: dict) -> None:
    model = model_cls(**kwargs)
    model.eval()
    batch, n_mels, time = 2, 128, 64
    x = torch.randn(batch, 1, n_mels, time)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (batch, time, kwargs["n_classes"])


def test_cnn_rejects_wrong_rank() -> None:
    model = CNNBaseline(n_classes=3)
    with pytest.raises(ValueError, match="Expected"):
        model(torch.randn(2, 128, 64))
