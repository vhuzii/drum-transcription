"""Per-class spectral descriptor tests."""

from __future__ import annotations

import numpy as np

from drum_transcription.analysis.class_spectra import (
    analyze_hit_waveform,
    summarize_by_class,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.inference.postprocessing import filter_hihat_without_attack


def _hat_click(sr: int = 22050) -> np.ndarray:
    """A short high-frequency burst (closed-hat-like attack)."""
    n = int(0.03 * sr)
    t = np.arange(n) / sr
    noise = np.random.default_rng(0).standard_normal(n)
    return (noise * np.exp(-t * 120.0)).astype(np.float32)


def test_filter_hihat_without_attack_drops_phantom_hits() -> None:
    sr = 22050
    # One real hat click at 0.5 s, silence elsewhere.
    audio = np.zeros(int(1.5 * sr), dtype=np.float32)
    click = _hat_click(sr)
    start = int(0.5 * sr)
    audio[start : start + click.size] = click
    events = [
        DrumEvent("hihat_closed", 0.5, 100),  # on the real attack → keep
        DrumEvent("hihat_closed", 1.0, 100),  # silence → phantom, drop
        DrumEvent("kick", 0.2, 100),  # other classes untouched
    ]
    kept = filter_hihat_without_attack(events, audio, sr)
    hats = [e for e in kept if e.instrument == "hihat_closed"]
    assert any(abs(e.timestamp - 0.5) < 1e-6 for e in hats)
    assert not any(abs(e.timestamp - 1.0) < 1e-6 for e in hats)
    assert any(e.instrument == "kick" for e in kept)


def _tone(freq: float, sr: int = 22050, seconds: float = 0.1) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    # Decaying tone so it looks like a hit.
    return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 30.0)).astype(np.float32)


def test_low_tone_has_lower_centroid_than_high_tone() -> None:
    kickish = analyze_hit_waveform(_tone(80.0), 22050, instrument="kick")
    hatish = analyze_hit_waveform(_tone(6000.0), 22050, instrument="hihat_closed")
    assert kickish is not None and hatish is not None
    assert kickish.centroid_hz < hatish.centroid_hz
    assert kickish.energy_low > hatish.energy_low
    assert hatish.energy_high > kickish.energy_high


def test_summarize_by_class_means() -> None:
    hits = []
    for _ in range(5):
        h = analyze_hit_waveform(_tone(100.0), 22050, instrument="kick")
        assert h is not None
        hits.append(h)
    summary = summarize_by_class(hits, classes=("kick",))
    assert len(summary) == 1
    assert summary[0].n_hits == 5
    assert summary[0].centroid_hz_mean > 0
    assert summary[0].centroid_hz_min <= summary[0].centroid_hz_mean <= summary[0].centroid_hz_max
