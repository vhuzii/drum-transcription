"""PyTorch dataset for drum phrase transcription."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from drum_transcription.audio.augmentation import augment_waveform
from drum_transcription.audio.features import (
    compute_log_mel,
    events_to_frame_targets,
    n_frames_for_samples,
    segment_features,
)
from drum_transcription.audio.loading import load_audio
from drum_transcription.config import AudioConfig
from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.labels import snap_events_near_grid
from drum_transcription.inference.quantization import DEFAULT_LIVE_LABEL_SNAP_SECONDS
from drum_transcription.midi.exporter import load_midi_events

LOGGER = logging.getLogger(__name__)

# Sources rendered from patterns on the 1/16 grid starting at t=0; labels are
# fully quantized. Any other source (live recordings) keeps raw MIDI times,
# optionally snapped to 1/16 when within ``live_label_snap_ms``.
GRID_LABEL_SOURCES = frozenset({"synthetic", "kit_calibrated"})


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
        live_label_snap_ms: float = DEFAULT_LIVE_LABEL_SNAP_SECONDS * 1000.0,
        augment_prob: float = 0.0,
        augment_seed: int = 0,
    ) -> None:
        self.class_names = tuple(class_names)
        self.audio_config = audio_config or AudioConfig()
        self.segment_frames = segment_frames
        self.segment_hop = segment_hop or segment_frames
        self.cache = cache
        if live_label_snap_ms < 0:
            raise ValueError(f"live_label_snap_ms must be >= 0, got {live_label_snap_ms}")
        if not 0.0 <= augment_prob <= 1.0:
            raise ValueError(f"augment_prob must be in [0, 1], got {augment_prob}")
        self.live_label_snap_ms = float(live_label_snap_ms)
        self.augment_prob = float(augment_prob)
        self._augment_rng = np.random.default_rng(augment_seed)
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
        if self.augment_prob > 0:
            waveform = augment_waveform(
                waveform,
                sample_rate=sr,
                probability=self.augment_prob,
                rng=self._augment_rng,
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
        source = row["source"] if "source" in row and not pd.isna(row["source"]) else ""
        use_raw = source not in GRID_LABEL_SOURCES
        if use_raw and self.live_label_snap_ms > 0:
            grid_offset = 0.0
            if "grid_offset" in row and not pd.isna(row["grid_offset"]):
                grid_offset = float(row["grid_offset"])
            events = snap_events_near_grid(
                events,
                bpm,
                offset=grid_offset,
                max_snap_seconds=self.live_label_snap_ms / 1000.0,
            )
        target = events_to_frame_targets(
            events,
            n_frames=n_frames,
            bpm=bpm,
            class_names=self.class_names,
            hop_length=self.audio_config.hop_length,
            sample_rate=sr,
            use_raw_times=use_raw,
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
