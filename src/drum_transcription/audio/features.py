"""Log-mel spectrogram features and label-frame synchronisation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torchaudio

from drum_transcription.constants import (
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
)
from drum_transcription.data.labels import DrumEvent, events_to_multihot
from drum_transcription.inference.quantization import seconds_per_sixteenth


def compute_log_mel(
    waveform: torch.Tensor,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    f_min: float = DEFAULT_F_MIN,
    f_max: float = DEFAULT_F_MAX,
) -> torch.Tensor:
    """Compute log-mel spectrogram.

    Args:
        waveform: Tensor ``[channels, time]`` or ``[time]``.

    Returns:
        Tensor ``[n_mels, time_frames]`` (averaged over channels if stereo).
    """
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=2.0,
    )
    mel = mel_transform(waveform)
    log_mel = torch.log(mel.clamp_min(1e-6))
    return log_mel.squeeze(0)


def n_frames_for_samples(n_samples: int, hop_length: int = DEFAULT_HOP_LENGTH) -> int:
    """Number of STFT frames for a signal of ``n_samples`` (torchaudio default)."""
    return int(1 + (n_samples - 1) // hop_length) if n_samples > 0 else 0


def frame_times(
    n_frames: int,
    *,
    hop_length: int = DEFAULT_HOP_LENGTH,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Centre time (seconds) of each spectrogram frame."""
    return (np.arange(n_frames) * hop_length) / float(sample_rate)


def events_to_frame_targets(
    events: Sequence[DrumEvent],
    *,
    n_frames: int,
    bpm: float,
    class_names: Sequence[str],
    hop_length: int = DEFAULT_HOP_LENGTH,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    onset_frames: int = 1,
    use_raw_times: bool = False,
) -> np.ndarray:
    """Map onsets onto the spectrogram time axis.

    By default onsets are first quantized to the 1/16 grid (offset 0), which
    suits phrases rendered on that grid. With ``use_raw_times`` each onset is
    placed at its own timestamp, as needed for live recordings that do not start
    on a grid line. Each onset activates ``onset_frames`` consecutive frames
    starting at the nearest frame. Shape: ``[n_frames, n_classes]``.
    """
    target = np.zeros((n_frames, len(class_names)), dtype=np.float32)
    if use_raw_times:
        column = {name: i for i, name in enumerate(class_names)}
        for event in events:
            if event.instrument not in column:
                continue
            frame = round(event.timestamp * sample_rate / hop_length)
            for offset in range(onset_frames):
                if 0 <= frame + offset < n_frames:
                    target[frame + offset, column[event.instrument]] = 1.0
        return target
    grid = events_to_multihot(events, bpm, class_names=class_names)
    step = seconds_per_sixteenth(bpm)
    for grid_index in range(grid.shape[0]):
        if not grid[grid_index].any():
            continue
        time = grid_index * step
        frame = round(time * sample_rate / hop_length)
        for offset in range(onset_frames):
            idx = frame + offset
            if 0 <= idx < n_frames:
                target[idx] = np.maximum(target[idx], grid[grid_index])
    return target


def segment_features(
    log_mel: torch.Tensor,
    target: np.ndarray,
    *,
    segment_frames: int,
    hop_frames: int | None = None,
) -> list[tuple[torch.Tensor, np.ndarray]]:
    """Split long spectrograms into fixed-length training windows."""
    hop = hop_frames if hop_frames is not None else segment_frames
    n_frames = log_mel.shape[-1]
    if n_frames <= segment_frames:
        # Pad time axis.
        pad = segment_frames - n_frames
        mel_pad = torch.nn.functional.pad(log_mel, (0, pad))
        tgt_pad = np.pad(target, ((0, pad), (0, 0)))
        return [(mel_pad, tgt_pad)]

    segments: list[tuple[torch.Tensor, np.ndarray]] = []
    for start in range(0, n_frames - segment_frames + 1, hop):
        end = start + segment_frames
        segments.append((log_mel[:, start:end], target[start:end]))
    return segments
