"""Tests for multi-label drum events and MIDI → target conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.labels import (
    DrumEvent,
    collapse_slot_duplicates,
    events_to_multihot,
    multihot_to_events,
    quantize_events,
    snap_events_near_grid,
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


def test_snap_events_near_grid_snaps_close_keeps_far() -> None:
    # At 120 BPM a 1/16 is 0.125 s. 20 ms from a slot snaps; 60 ms does not.
    events = [
        DrumEvent("kick", 0.02),
        DrumEvent("snare", 0.5 + 0.06),
        DrumEvent("hihat_closed", 1.0 - 0.015),
    ]
    out = snap_events_near_grid(events, 120.0, max_snap_seconds=0.025)
    assert out[0].timestamp == pytest.approx(0.0)
    assert out[1].timestamp == pytest.approx(0.56)  # kept raw (far from 0.5)
    assert out[2].timestamp == pytest.approx(1.0)


def test_snap_events_near_grid_disabled_when_zero() -> None:
    events = [DrumEvent("kick", 0.02)]
    out = snap_events_near_grid(events, 120.0, max_snap_seconds=0.0)
    assert out[0].timestamp == pytest.approx(0.02)


def test_quantize_events_preserve_simultaneous_instruments() -> None:
    events = [
        DrumEvent("kick", 0.01),
        DrumEvent("hihat_closed", 0.02),
    ]
    quantized = quantize_events(events, 120.0)
    assert {item.instrument for item in quantized} == {"kick", "hihat_closed"}
    assert quantized[0].grid_index == quantized[1].grid_index == 0


def test_quantize_events_callable_offset_matches_constant_when_flat() -> None:
    events = [
        DrumEvent("kick", 0.03),
        DrumEvent("snare", 0.53),
        DrumEvent("hihat_closed", 1.02),
    ]
    constant = quantize_events(events, 120.0, 0.0)
    callable_off = quantize_events(events, 120.0, lambda _t: 0.0)
    assert [(e.instrument, e.grid_index, e.timestamp) for e in callable_off] == [
        (e.instrument, e.grid_index, e.timestamp) for e in constant
    ]


def test_quantize_events_callable_offset_follows_local_phase() -> None:
    # At 120 BPM, step=0.125. Early hits use offset 0.0, late hits use 0.04.
    def offset_at(t: float) -> float:
        return 0.0 if t < 1.0 else 0.04

    events = [
        DrumEvent("kick", 0.01),  # → index 0 at t≈0
        DrumEvent("snare", 2.04),  # near 2.04 with offset 0.04 → index 16
    ]
    quantized = quantize_events(events, 120.0, offset_at)
    assert quantized[0].grid_index == 0
    assert quantized[0].timestamp == pytest.approx(0.0)
    assert quantized[1].grid_index == 16
    assert quantized[1].timestamp == pytest.approx(0.04 + 16 * 0.125)


def test_collapse_slot_duplicates_keeps_earliest_same_instrument() -> None:
    # At 120 BPM, 1/16 = 0.125 s. Both snares quantize to slot 4 (0.5).
    quantized = quantize_events(
        [DrumEvent("snare", 0.48), DrumEvent("snare", 0.52)],
        120.0,
    )
    collapsed = collapse_slot_duplicates(quantized)
    assert len(collapsed) == 1
    assert collapsed[0].instrument == "snare"
    assert collapsed[0].grid_index == 4
    assert collapsed[0].raw_timestamp == pytest.approx(0.48)


def test_collapse_slot_duplicates_keeps_different_instruments_on_same_slot() -> None:
    quantized = quantize_events(
        [DrumEvent("kick", 0.01), DrumEvent("snare", 0.02), DrumEvent("hihat_closed", 0.0)],
        120.0,
    )
    collapsed = collapse_slot_duplicates(quantized)
    assert {item.instrument for item in collapsed} == {"kick", "snare", "hihat_closed"}
    assert {item.grid_index for item in collapsed} == {0}


def test_collapse_slot_duplicates_keeps_adjacent_slots() -> None:
    # Consecutive 1/16 hi-hats must not collapse into one note.
    quantized = quantize_events(
        [DrumEvent("hihat_closed", 0.0), DrumEvent("hihat_closed", 0.125)],
        120.0,
    )
    collapsed = collapse_slot_duplicates(quantized)
    assert len(collapsed) == 2
    assert [item.grid_index for item in collapsed] == [0, 1]


def test_soft_quantize_keeps_far_onset_raw_time() -> None:
    # At 120 BPM, 1/16 = 0.125 s. Soft radius = 0.35 * 0.125 ≈ 0.044.
    # 0.03 → nearest 0, distance 0.03 ≤ radius → snaps.
    # 0.05 → nearest 0, distance 0.05 > radius → keeps raw.
    # Default soft=False still hard-snaps.
    near = quantize_events([DrumEvent("kick", 0.03)], 120.0, soft=True)
    far = quantize_events([DrumEvent("kick", 0.05)], 120.0, soft=True)
    hard = quantize_events([DrumEvent("kick", 0.05)], 120.0)
    assert near[0].timestamp == pytest.approx(0.0)
    assert far[0].timestamp == pytest.approx(0.05)
    assert far[0].grid_index == 0
    assert hard[0].timestamp == pytest.approx(0.0)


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
