"""CNN baseline for frame-wise multi-label drum onset detection."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU → optional pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        pool: tuple[int, int] | None = (2, 2),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool is not None:
            layers.append(nn.MaxPool2d(pool))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNBaseline(nn.Module):
    """Small CNN that maps log-mel spectrograms to per-frame class logits.

    Input:  ``[batch, 1, n_mels, time]``
    Output: ``[batch, time, n_classes]`` (logits, no sigmoid)
    """

    def __init__(self, n_classes: int = 3, n_mels: int = 128, base_channels: int = 16) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.features = nn.Sequential(
            ConvBlock(1, base_channels, pool=(2, 1)),
            ConvBlock(base_channels, base_channels * 2, pool=(2, 1)),
            ConvBlock(base_channels * 2, base_channels * 4, pool=(2, 1)),
            ConvBlock(base_channels * 4, base_channels * 4, pool=(2, 1)),
        )
        # Frequency axis is pooled by 2^4 = 16 → n_mels // 16
        freq_out = n_mels // 16
        self.head = nn.Sequential(
            nn.Conv1d(base_channels * 4 * freq_out, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, n_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,1,M,T], got {tuple(x.shape)}")
        h = self.features(x)
        # h: [B, C, F, T] → [B, C*F, T]
        b, c, f, t = h.shape
        h = h.permute(0, 1, 2, 3).reshape(b, c * f, t)
        logits = self.head(h)  # [B, n_classes, T]
        return logits.permute(0, 2, 1)  # [B, T, n_classes]
