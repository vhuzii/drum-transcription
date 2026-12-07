"""Classify a single drum-hit WAV using the onset CNN as a confidence heuristic.

The transcription model outputs per-frame sigmoid scores. For a short one-shot
we take the maximum over time per class and treat that as a confidence in
``[0, 1]`` (printed as a percentage by the CLI). This is not a trained
single-label classifier; scores need not sum to 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drum_transcription.constants import MVP_DRUM_CLASSES


@dataclass(frozen=True)
class HitClassification:
    """Per-class confidences for one drum hit."""

    class_names: tuple[str, ...]
    scores: dict[str, float]
    percentages: dict[str, float]
    top_class: str
    predicted: tuple[str, ...]
    min_score: float


def scores_from_probabilities(
    probs: np.ndarray,
    class_names: tuple[str, ...] | list[str],
    *,
    min_score: float = 0.3,
) -> HitClassification:
    """Aggregate frame-wise sigmoid probs ``[T, C]`` into per-class max scores."""
    if probs.ndim != 2:
        raise ValueError(f"Expected probs shape [T, C], got {probs.shape}")
    names = tuple(class_names)
    if probs.shape[1] != len(names):
        raise ValueError(
            f"probs has {probs.shape[1]} classes, but class_names has {len(names)}"
        )
    if not 0.0 <= min_score <= 1.0:
        raise ValueError(f"min_score must be in [0, 1], got {min_score}")
    if probs.shape[0] == 0:
        scores = {name: 0.0 for name in names}
    else:
        peaks = probs.max(axis=0)
        scores = {name: float(peaks[i]) for i, name in enumerate(names)}
    percentages = {name: 100.0 * value for name, value in scores.items()}
    top_class = max(names, key=lambda name: scores[name])
    predicted = tuple(name for name in names if scores[name] >= min_score)
    return HitClassification(
        class_names=names,
        scores=scores,
        percentages=percentages,
        top_class=top_class,
        predicted=predicted,
        min_score=min_score,
    )


def classify_drum_hit(
    audio_path: str | Path,
    checkpoint: str | Path,
    *,
    device: str | None = None,
    min_score: float = 0.3,
) -> HitClassification:
    """Run the onset model on a one-shot WAV and return per-class confidences."""
    from drum_transcription.inference.predictor import DrumPredictor

    predictor = DrumPredictor(checkpoint, device=device)
    probs = predictor.predict_probabilities(audio_path)
    names = tuple(predictor.class_names) if predictor.class_names else MVP_DRUM_CLASSES
    return scores_from_probabilities(probs, names, min_score=min_score)
