"""CRNN: convolutional front-end + bidirectional GRU for temporal context."""

from __future__ import annotations

import torch
from torch import nn

from drum_transcription.models.cnn import ConvBlock


class CRNN(nn.Module):
    """Convolutional Recurrent Neural Network for drum transcription.

    Input:  ``[batch, 1, n_mels, time]``
    Output: ``[batch, time, n_classes]`` logits
    """

    def __init__(
        self,
        n_classes: int = 3,
        n_mels: int = 128,
        base_channels: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.features = nn.Sequential(
            ConvBlock(1, base_channels, pool=(2, 1)),
            ConvBlock(base_channels, base_channels * 2, pool=(2, 1)),
            ConvBlock(base_channels * 2, base_channels * 4, pool=(2, 1)),
            ConvBlock(base_channels * 4, base_channels * 4, pool=(2, 1)),
        )
        freq_out = n_mels // 16
        self.input_size = base_channels * 4 * freq_out
        self.rnn = nn.GRU(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,1,M,T], got {tuple(x.shape)}")
        h = self.features(x)
        b, c, f, t = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, t, c * f)  # [B, T, C*F]
        h, _ = self.rnn(h)
        return self.head(h)  # [B, T, n_classes]
