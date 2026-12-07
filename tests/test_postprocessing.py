"""Postprocessing peak-picking tests."""

from __future__ import annotations

import numpy as np

from drum_transcription.data.labels import DrumEvent
from drum_transcription.data.synthetic import synthesize_one_shot
from drum_transcription.inference.postprocessing import (
    filter_kick_on_snare,
    filter_kicks_without_low_end,
    merge_close_same_class,
    probabilities_to_events,
    refine_onsets_to_audio,
)

SR = 22050
HOP = 256


def _mix(hits: list[tuple[str, float]], duration: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    audio = np.zeros(int(duration * SR), dtype=np.float32)
    for instrument, time in hits:
        shot = synthesize_one_shot(instrument, sample_rate=SR, rng=rng)
        start = int(time * SR)
        end = min(audio.size, start + shot.size)
        audio[start:end] += shot[: end - start]
    return audio / (np.abs(audio).max() + 1e-8) * 0.9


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


def test_merge_close_same_class_keeps_earliest_and_other_instruments() -> None:
    events = [
        DrumEvent("snare", 0.50),
        DrumEvent("snare", 0.51),  # within 25 ms → dropped
        DrumEvent("kick", 0.50),  # different instrument → kept
        DrumEvent("snare", 0.60),  # far enough → kept
    ]
    kept = merge_close_same_class(events, min_gap_seconds=0.025)
    assert [(e.instrument, round(e.timestamp, 3)) for e in kept] == [
        ("kick", 0.5),
        ("snare", 0.5),
        ("snare", 0.6),
    ]


def test_refine_onsets_snaps_late_onsets_to_attacks() -> None:
    times = [0.5, 1.0, 1.5, 2.0]
    audio = _mix([("snare", t) for t in times], duration=3.0)
    late = [DrumEvent("snare", t + 0.02) for t in times]
    late.append(DrumEvent("hihat_closed", 2.7))  # no attack nearby
    refined = refine_onsets_to_audio(late, audio, SR, hop_length=HOP)

    snares = sorted(e.timestamp for e in refined if e.instrument == "snare")
    assert all(abs(got - want) <= 1.5 * HOP / SR for got, want in zip(snares, times, strict=True))
    lone = next(e for e in refined if e.instrument == "hihat_closed")
    assert abs(lone.timestamp - (2.7 - HOP / SR)) < 1e-9


def test_kick_on_snare_filter_drops_false_kicks_keeps_real_ones() -> None:
    kicks = [0.5, 1.5, 2.5, 3.5, 4.5]
    snares = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    both = 7.0
    hits = [("kick", t) for t in kicks] + [("snare", t) for t in snares]
    hits += [("kick", both), ("snare", both)]
    audio = _mix(hits, duration=8.0)

    events = [DrumEvent("kick", t) for t in kicks]
    events += [DrumEvent("snare", t) for t in [*snares, both]]
    # Model-style false kicks on every snare, plus the real simultaneous kick.
    events += [DrumEvent("kick", t + 0.01) for t in snares]
    events.append(DrumEvent("kick", both + 0.01))

    kept = filter_kick_on_snare(events, audio, SR, hop_length=HOP)
    kept_kicks = sorted(round(e.timestamp, 2) for e in kept if e.instrument == "kick")
    assert kept_kicks == [*kicks, round(both + 0.01, 2)]
    assert sum(e.instrument == "snare" for e in kept) == len(snares) + 1


def test_filter_kicks_without_low_end_drops_all_on_snare_only_take() -> None:
    snares = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    audio = _mix([("snare", t) for t in snares], duration=4.0)
    events = [DrumEvent("snare", t) for t in snares]
    events += [DrumEvent("kick", t + 0.01) for t in snares]  # hallucinations
    kept = filter_kicks_without_low_end(events, audio, SR, hop_length=HOP)
    assert all(e.instrument != "kick" for e in kept)
    assert sum(e.instrument == "snare" for e in kept) == len(snares)
