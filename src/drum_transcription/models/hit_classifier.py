"""CNN classifier for isolated single drum hits (softmax over classes)."""

from __future__ import annotations

import torch
from torch import nn

from drum_transcription.models.cnn import ConvBlock


class HitClassifierCNN(nn.Module):
    """Map a short log-mel clip to class logits.

    Input:  ``[batch, 1, n_mels, time]``
    Output: ``[batch, n_classes]`` (logits, no softmax)
    """

    def __init__(self, n_classes: int = 3, n_mels: int = 128, base_channels: int = 16) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.features = nn.Sequential(
            ConvBlock(1, base_channels, pool=(2, 2)),
            ConvBlock(base_channels, base_channels * 2, pool=(2, 2)),
            ConvBlock(base_channels * 2, base_channels * 4, pool=(2, 2)),
            ConvBlock(base_channels * 4, base_channels * 4, pool=(2, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(base_channels * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,1,M,T], got {tuple(x.shape)}")
        h = self.features(x)
        h = self.pool(h).flatten(1)
        return self.head(h)
