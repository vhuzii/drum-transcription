"""Tests for General MIDI drum export and prediction → MIDI conversion."""

from __future__ import annotations

import json
from pathlib import Path

import mido
import numpy as np
import pytest

from drum_transcription.constants import (
    DEFAULT_VELOCITY,
    DRUM_CLASSES,
    DRUM_MIDI_MAP,
    MIDI_DRUM_CHANNEL,
    MVP_DRUM_CLASSES,
)
from drum_transcription.data.labels import (
    DrumEvent,
    events_to_multihot,
    multihot_to_events,
)
from drum_transcription.midi.exporter import (
    export_midi,
    export_quantized_transcription,
    load_midi_events,
    midi_file_uses_drum_channel,
)
from drum_transcription.services.transcription_service import transcribe_events_to_midi


def _note_on_messages(path: Path) -> list[mido.Message]:
    midi = mido.MidiFile(str(path))
    return [
        message
        for track in midi.tracks
        for message in track
        if message.type == "note_on" and message.velocity > 0
    ]


def test_gm_note_mapping(tmp_path: Path) -> None:
    events = [DrumEvent(name, index * 0.125) for index, name in enumerate(DRUM_CLASSES)]
    midi_path = tmp_path / "mapping.mid"
    export_midi(events, midi_path, 120.0)
    notes = _note_on_messages(midi_path)
    pitches = sorted(message.note for message in notes)
    assert pitches == sorted(DRUM_MIDI_MAP.values())
    assert all(message.channel == MIDI_DRUM_CHANNEL for message in notes)
    assert all(message.velocity == DEFAULT_VELOCITY for message in notes)
    assert midi_file_uses_drum_channel(midi_path)


def test_prediction_matrix_to_midi(tmp_path: Path) -> None:
    """A thresholded prediction grid must become MIDI notes for every active class."""
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("hihat_closed", 0.0),
        DrumEvent("snare", 0.5),
        DrumEvent("kick", 0.5),
        DrumEvent("crash", 0.5),
    ]
    target = events_to_multihot(events, 120.0, duration_seconds=2.0)
    predicted_events = multihot_to_events(target, 120.0)
    midi_path = tmp_path / "from_predictions.mid"
    export_midi(predicted_events, midi_path, 120.0)

    loaded, bpm = load_midi_events(midi_path)
    assert bpm == pytest.approx(120.0)
    recovered = events_to_multihot(loaded, bpm, duration_seconds=2.0)
    np.testing.assert_array_equal(recovered, target)

    instruments_at_beat_two = {
        item.instrument for item in loaded if pytest.approx(item.timestamp, abs=1e-3) == 0.5
    }
    assert instruments_at_beat_two == {"kick", "snare", "crash"}


def test_simultaneous_hits_all_appear_in_midi(tmp_path: Path) -> None:
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("snare", 0.0),
        DrumEvent("hihat_closed", 0.0),
    ]
    midi_path = tmp_path / "stack.mid"
    export_midi(events, midi_path, 120.0)
    notes = _note_on_messages(midi_path)
    assert {message.note for message in notes} == {
        DRUM_MIDI_MAP["kick"],
        DRUM_MIDI_MAP["snare"],
        DRUM_MIDI_MAP["hihat_closed"],
    }


def test_quantized_json_sidecar_keeps_raw_timestamps(tmp_path: Path) -> None:
    events = [DrumEvent("kick", 0.03), DrumEvent("hihat_closed", 0.04)]
    midi_path = tmp_path / "q.mid"
    json_path = tmp_path / "q.json"
    quantized = export_quantized_transcription(events, 120.0, midi_path, json_path)
    assert all(item.grid_index == 0 for item in quantized)
    assert all(item.timestamp == 0.0 for item in quantized)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    by_instrument = {item["instrument"]: item for item in payload["events"]}
    assert by_instrument["kick"]["raw_timestamp"] == pytest.approx(0.03)
    assert by_instrument["hihat_closed"]["raw_timestamp"] == pytest.approx(0.04)
    assert by_instrument["kick"]["quantized_timestamp"] == 0.0
    assert payload["n_collapsed"] == 0


def test_export_collapses_same_instrument_slot_keeps_raw_events(tmp_path: Path) -> None:
    # Two snares near 0.5 → one MIDI note; kick+snare on slot 0 both kept.
    events = [
        DrumEvent("kick", 0.01),
        DrumEvent("snare", 0.02),
        DrumEvent("snare", 0.48),
        DrumEvent("snare", 0.52),
    ]
    midi_path = tmp_path / "collapse.mid"
    json_path = tmp_path / "collapse.json"
    quantized = export_quantized_transcription(events, 120.0, midi_path, json_path)
    assert len(quantized) == 3
    assert {(e.instrument, e.grid_index) for e in quantized} == {
        ("kick", 0),
        ("snare", 0),
        ("snare", 4),
    }
    notes = _note_on_messages(midi_path)
    assert len(notes) == 3
    pitch_counts: dict[int, int] = {}
    for message in notes:
        pitch_counts[message.note] = pitch_counts.get(message.note, 0) + 1
    assert pitch_counts[DRUM_MIDI_MAP["snare"]] == 2
    assert pitch_counts[DRUM_MIDI_MAP["kick"]] == 1

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_collapsed"] == 1
    assert len(payload["events"]) == 3
    assert len(payload["raw_events"]) == 4
    snare_slot4 = next(
        item for item in payload["events"] if item["instrument"] == "snare" and item["grid_index"] == 4
    )
    assert snare_slot4["raw_timestamp"] == pytest.approx(0.48)


def test_export_allow_slot_duplicates(tmp_path: Path) -> None:
    events = [DrumEvent("snare", 0.48), DrumEvent("snare", 0.52)]
    midi_path = tmp_path / "dups.mid"
    quantized = export_quantized_transcription(
        events, 120.0, midi_path, collapse_duplicates=False
    )
    assert len(quantized) == 2
    assert len(_note_on_messages(midi_path)) == 2


def test_transcription_service_writes_midi(tmp_path: Path) -> None:
    events = [DrumEvent("snare", 0.49, velocity=110)]
    result = transcribe_events_to_midi(
        events,
        bpm=120.0,
        midi_path=tmp_path / "out.mid",
        events_path=tmp_path / "out.json",
        velocity=100,
    )
    assert result.midi_path.is_file()
    loaded, _bpm = load_midi_events(result.midi_path)
    assert loaded[0].instrument == "snare"
    assert loaded[0].timestamp == pytest.approx(0.5, abs=1e-3)
    assert loaded[0].velocity == 100


def test_mvp_prediction_does_not_drop_stacked_hats(tmp_path: Path) -> None:
    target = np.zeros((8, len(MVP_DRUM_CLASSES)), dtype=np.float32)
    target[0, 0] = 1.0  # kick
    target[0, 2] = 1.0  # hihat_closed
    midi_path = tmp_path / "mvp.mid"
    export_midi(multihot_to_events(target, 140.0, class_names=MVP_DRUM_CLASSES), midi_path, 140.0)
    loaded, _bpm = load_midi_events(midi_path)
    assert {item.instrument for item in loaded} == {"kick", "hihat_closed"}
