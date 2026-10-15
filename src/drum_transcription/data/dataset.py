"""PyTorch dataset for drum phrase transcription."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from drum_transcription.audio.features import (
    compute_log_mel,
    events_to_frame_targets,
    n_frames_for_samples,
    segment_features,
)
from drum_transcription.audio.loading import load_audio
from drum_transcription.config import AudioConfig
from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.midi.exporter import load_midi_events

LOGGER = logging.getLogger(__name__)


class DrumPhraseDataset(Dataset):
    """Dataset of log-mel segments with multi-label frame targets."""

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        *,
        class_names: Sequence[str] = MVP_DRUM_CLASSES,
        audio_config: AudioConfig | None = None,
        segment_frames: int = 256,
        segment_hop: int | None = None,
        cache: bool = False,
    ) -> None:
        self.class_names = tuple(class_names)
        self.audio_config = audio_config or AudioConfig()
        self.segment_frames = segment_frames
        self.segment_hop = segment_hop or segment_frames
        self.cache = cache
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        if isinstance(manifest, pd.DataFrame):
            self.frame = manifest.reset_index(drop=True)
        else:
            self.frame = pd.read_csv(manifest)

        self.samples: list[tuple[int, int]] = []
        self._prepare_index()

    def _prepare_index(self) -> None:
        """Build an index of (row_idx, segment_idx) pairs."""
        self._segments: list[list[tuple[torch.Tensor, np.ndarray]]] = []
        for row_idx in range(len(self.frame)):
            mel, target = self._load_row(row_idx)
            segments = segment_features(
                mel,
                target,
                segment_frames=self.segment_frames,
                hop_frames=self.segment_hop,
            )
            self._segments.append(segments)
            for seg_idx in range(len(segments)):
                self.samples.append((row_idx, seg_idx))
        LOGGER.info(
            "Dataset indexed: %s segments from %s phrases",
            len(self.samples),
            len(self.frame),
        )

    def _load_row(self, row_idx: int) -> tuple[torch.Tensor, np.ndarray]:
        row = self.frame.iloc[row_idx]
        waveform, sr = load_audio(
            row["audio_path"],
            sample_rate=self.audio_config.sample_rate,
            normalize=self.audio_config.normalize,
        )
        mel = compute_log_mel(
            waveform,
            sample_rate=sr,
            n_fft=self.audio_config.n_fft,
            hop_length=self.audio_config.hop_length,
            n_mels=self.audio_config.n_mels,
            f_min=self.audio_config.f_min,
            f_max=self.audio_config.f_max,
        )
        events, bpm_from_midi = load_midi_events(row["midi_path"])
        bpm = float(row["bpm"]) if "bpm" in row and not pd.isna(row["bpm"]) else bpm_from_midi
        n_frames = mel.shape[-1]
        # Sanity: match sample-based frame count approximately.
        _ = n_frames_for_samples(waveform.shape[-1], self.audio_config.hop_length)
        target = events_to_frame_targets(
            events,
            n_frames=n_frames,
            bpm=bpm,
            class_names=self.class_names,
            hop_length=self.audio_config.hop_length,
            sample_rate=sr,
        )
        return mel, target

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.cache and index in self._cache:
            mel, target = self._cache[index]
            return {"mel": mel, "target": target}

        row_idx, seg_idx = self.samples[index]
        mel_np, target_np = self._segments[row_idx][seg_idx]
        mel = mel_np.float()
        target = torch.from_numpy(target_np).float()
        # Model expects [1, n_mels, time]
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        item = {"mel": mel, "target": target}
        if self.cache:
            self._cache[index] = (mel, target)
        return item
