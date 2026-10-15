"""Frame / onset metric tests."""

from __future__ import annotations

import numpy as np
import pytest

from drum_transcription.data.labels import DrumEvent
from drum_transcription.training.metrics import frame_metrics, onset_f1_score, tune_thresholds


def test_frame_metrics_perfect() -> None:
    y = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
    report = frame_metrics(y, y, class_names=("kick", "snare", "hihat_closed"))
    assert report.macro_f1 == 1.0
    assert report.micro_f1 == 1.0
    assert report.exact_match_accuracy == 1.0


def test_onset_f1_with_tolerance() -> None:
    true = [DrumEvent("kick", 1.0), DrumEvent("snare", 2.0)]
    pred = [DrumEvent("kick", 1.03), DrumEvent("snare", 2.2)]
    f1, mae = onset_f1_score(true, pred, tolerance_seconds=0.05, class_names=("kick", "snare"))
    assert f1 == 0.5
    assert mae == pytest.approx(0.03)


def test_tune_thresholds() -> None:
    probs = np.array([[0.1, 0.9], [0.8, 0.2], [0.7, 0.6]], dtype=np.float32)
    targets = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.float32)
    thr = tune_thresholds(probs, targets, class_names=("a", "b"))
    assert set(thr) == {"a", "b"}
    assert all(0 < v < 1 for v in thr.values())
