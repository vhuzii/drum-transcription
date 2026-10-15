"""Tests for multi-label drum events and MIDI → target conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.labels import (
    DrumEvent,
    events_to_multihot,
    multihot_to_events,
    quantize_events,
)
from drum_transcription.midi.exporter import export_midi, load_midi_events


def test_simultaneous_hits_are_multi_hot() -> None:
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("hihat_closed", 0.0),
        DrumEvent("kick", 0.5),
        DrumEvent("snare", 0.5),
        DrumEvent("hihat_closed", 0.5),
    ]
    target = events_to_multihot(events, 120.0, duration_seconds=2.0, class_names=MVP_DRUM_CLASSES)
    assert target.shape == (16, 3)
    np.testing.assert_array_equal(target[0], [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(target[4], [1.0, 1.0, 1.0])
    assert target.sum() == 5.0


def test_same_instrument_on_one_slot_collapses_to_one() -> None:
    events = [DrumEvent("snare", 0.49), DrumEvent("snare", 0.51)]
    target = events_to_multihot(events, 120.0, duration_seconds=2.0, class_names=("snare",))
    assert target[4, 0] == 1.0
    assert target.sum() == 1.0


def test_quantize_events_preserve_simultaneous_instruments() -> None:
    events = [
        DrumEvent("kick", 0.01),
        DrumEvent("hihat_closed", 0.02),
    ]
    quantized = quantize_events(events, 120.0)
    assert {item.instrument for item in quantized} == {"kick", "hihat_closed"}
    assert quantized[0].grid_index == quantized[1].grid_index == 0


def test_unknown_instrument_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown instrument"):
        DrumEvent("cowbell", 0.0)


def test_midi_to_target_matrix(tmp_path: Path) -> None:
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("hihat_closed", 0.0),
        DrumEvent("snare", 0.5),
        DrumEvent("hihat_closed", 0.25),
    ]
    midi_path = tmp_path / "phrase.mid"
    export_midi(events, midi_path, 120.0)
    loaded, bpm = load_midi_events(midi_path)
    assert bpm == pytest.approx(120.0)
    target = events_to_multihot(loaded, bpm, duration_seconds=2.0, class_names=MVP_DRUM_CLASSES)
    expected = events_to_multihot(events, 120.0, duration_seconds=2.0, class_names=MVP_DRUM_CLASSES)
    np.testing.assert_array_equal(target, expected)


def test_multihot_roundtrip_to_events() -> None:
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("snare", 0.5),
        DrumEvent("hihat_closed", 0.25),
        DrumEvent("hihat_closed", 0.5),
    ]
    target = events_to_multihot(events, 120.0, duration_seconds=2.0, class_names=MVP_DRUM_CLASSES)
    recovered = multihot_to_events(target, 120.0, class_names=MVP_DRUM_CLASSES)
    recovered_target = events_to_multihot(
        recovered, 120.0, duration_seconds=2.0, class_names=MVP_DRUM_CLASSES
    )
    np.testing.assert_array_equal(target, recovered_target)


def test_classes_outside_mvp_are_ignored() -> None:
    events = [DrumEvent("kick", 0.0), DrumEvent("crash", 0.0)]
    target = events_to_multihot(events, 120.0, duration_seconds=1.0, class_names=MVP_DRUM_CLASSES)
    assert target[0, 0] == 1.0
    assert target.sum() == 1.0
