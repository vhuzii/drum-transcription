"""Postprocessing peak-picking tests."""

from __future__ import annotations

import numpy as np

from drum_transcription.inference.postprocessing import probabilities_to_events


def test_simultaneous_peaks_kept() -> None:
    probs = np.zeros((50, 3), dtype=np.float32)
    probs[5, 0] = 0.9  # kick
    probs[5, 2] = 0.95  # hihat
    probs[20, 1] = 0.9  # snare
    events = probabilities_to_events(
        probs,
        class_names=("kick", "snare", "hihat_closed"),
        hop_length=256,
        sample_rate=22050,
        min_distance_seconds=0.03,
    )
    instruments_at_first = {
        e.instrument for e in events if abs(e.timestamp - 5 * 256 / 22050) < 1e-6
    }
    assert instruments_at_first == {"kick", "hihat_closed"}
    assert any(e.instrument == "snare" for e in events)
