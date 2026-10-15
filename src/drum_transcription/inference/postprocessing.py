"""Convert frame-wise probabilities into discrete drum onsets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from drum_transcription.constants import DEFAULT_THRESHOLD, DEFAULT_VELOCITY, MVP_DRUM_CLASSES
from drum_transcription.data.labels import DrumEvent


def probabilities_to_events(
    probs: np.ndarray,
    *,
    class_names: Sequence[str] = MVP_DRUM_CLASSES,
    thresholds: Mapping[str, float] | None = None,
    hop_length: int = 256,
    sample_rate: int = 22050,
    min_distance_seconds: float = 0.03,
    velocity: int = DEFAULT_VELOCITY,
) -> list[DrumEvent]:
    """Peak-pick per-class onsets from a ``[time, classes]`` probability matrix.

    Simultaneous hits of different instruments are all kept.
    """
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D [T, C], got {probs.shape}")
    if probs.shape[1] != len(class_names):
        raise ValueError("probs.shape[1] must equal len(class_names)")

    thr_map = {name: DEFAULT_THRESHOLD for name in class_names}
    if thresholds:
        thr_map.update(dict(thresholds))

    min_distance = max(1, round(min_distance_seconds * sample_rate / hop_length))
    events: list[DrumEvent] = []

    for class_index, name in enumerate(class_names):
        series = probs[:, class_index]
        thr = thr_map[name]
        peaks = _peak_pick(series, threshold=thr, min_distance=min_distance)
        for frame in peaks:
            timestamp = frame * hop_length / float(sample_rate)
            events.append(DrumEvent(name, float(timestamp), velocity))

    events.sort(key=lambda e: (e.timestamp, e.instrument))
    return events


def _peak_pick(series: np.ndarray, *, threshold: float, min_distance: int) -> list[int]:
    """Local maxima above threshold with a minimum frame distance."""
    if series.size == 0:
        return []
    # Pad ends so edge peaks are detectable.
    padded = np.pad(series, (1, 1), mode="constant", constant_values=0.0)
    candidates = []
    for i in range(1, len(padded) - 1):
        value = padded[i]
        if value < threshold:
            continue
        if value >= padded[i - 1] and value > padded[i + 1]:
            candidates.append(i - 1)  # un-pad index

    if not candidates:
        # Fallback: any frame above threshold (isolated activations).
        candidates = [int(i) for i, v in enumerate(series) if v >= threshold]

    selected: list[int] = []
    for idx in sorted(candidates, key=lambda i: series[i], reverse=True):
        if all(abs(idx - s) >= min_distance for s in selected):
            selected.append(idx)
    return sorted(selected)
