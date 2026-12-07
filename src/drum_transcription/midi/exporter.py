"""MIDI import/export for drum onsets.

Writes a standard Type-1 MIDI file that DAWs (REAPER, Ableton, FL Studio) can
open. Notes use the General MIDI percussion map, channel 10 (0-based channel 9),
and a fixed velocity of 100 unless an event overrides it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mido
import pretty_midi

from drum_transcription.constants import (
    DEFAULT_BPM,
    DEFAULT_NOTE_DURATION_SECONDS,
    DEFAULT_VELOCITY,
    DRUM_MIDI_MAP,
    MIDI_DRUM_CHANNEL,
    MIDI_PITCH_TO_DRUM,
)
from drum_transcription.data.labels import (
    DrumEvent,
    QuantizedDrumEvent,
    collapse_slot_duplicates,
    quantize_events,
)
from drum_transcription.inference.quantization import GridOffset, resolve_grid_offset

LOGGER = logging.getLogger(__name__)


def export_midi(
    events: Sequence[DrumEvent | QuantizedDrumEvent],
    path: str | Path,
    bpm: float,
    *,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    default_velocity: int = DEFAULT_VELOCITY,
    use_quantized_time: bool = True,
) -> Path:
    """Write drum onsets to a MIDI file.

    Args:
        events: Raw or quantized onsets. Quantized events use ``timestamp``
            (grid time) when ``use_quantized_time`` is true.
        path: Output ``.mid`` path. Parent directories are created.
        bpm: Tempo written into the MIDI file.
        note_duration_seconds: Fixed note length. Drum hits are treated as
            onsets; duration is only for DAW display.
        default_velocity: Used only if an event somehow has no velocity.
        use_quantized_time: If true, quantized events are written on the 1/16 grid.

    Returns:
        The path that was written.

    Raises:
        ValueError: If ``bpm`` or ``note_duration_seconds`` is not positive.
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    if note_duration_seconds <= 0:
        raise ValueError(f"note_duration_seconds must be positive, got {note_duration_seconds}")

    midi_path = Path(path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    pretty = events_to_pretty_midi(
        events,
        bpm,
        note_duration_seconds=note_duration_seconds,
        default_velocity=default_velocity,
        use_quantized_time=use_quantized_time,
    )
    pretty.write(str(midi_path))
    LOGGER.info("Wrote MIDI with %s notes to %s", _note_count(pretty), midi_path)
    return midi_path


def events_to_pretty_midi(
    events: Sequence[DrumEvent | QuantizedDrumEvent],
    bpm: float,
    *,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    default_velocity: int = DEFAULT_VELOCITY,
    use_quantized_time: bool = True,
) -> pretty_midi.PrettyMIDI:
    """Build an in-memory PrettyMIDI object from drum onsets."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for event in events:
        start = _event_start(event, use_quantized_time=use_quantized_time)
        pitch = DRUM_MIDI_MAP[event.instrument]
        velocity = event.velocity if event.velocity else default_velocity
        drums.notes.append(
            pretty_midi.Note(
                velocity=int(velocity),
                pitch=pitch,
                start=float(start),
                end=float(start + note_duration_seconds),
            )
        )
    midi.instruments.append(drums)
    return midi


def load_midi_events(
    path: str | Path,
    *,
    default_bpm: float = DEFAULT_BPM,
) -> tuple[list[DrumEvent], float]:
    """Load drum onsets from a MIDI file.

    Only General MIDI pitches present in ``DRUM_MIDI_MAP`` are kept. Unknown
    pitches are skipped. Tempo is taken from the first tempo change; if the file
    has none, ``default_bpm`` is used.

    Returns:
        ``(events, bpm)`` sorted by timestamp then instrument name.
    """
    midi_path = Path(path)
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    bpm = _first_tempo(midi, default_bpm=default_bpm)
    events: list[DrumEvent] = []
    for instrument in midi.instruments:
        for note in instrument.notes:
            name = MIDI_PITCH_TO_DRUM.get(note.pitch)
            if name is None:
                LOGGER.debug("Skipping unmapped MIDI pitch %s in %s", note.pitch, midi_path)
                continue
            events.append(
                DrumEvent(
                    instrument=name,
                    timestamp=float(note.start),
                    velocity=int(note.velocity) if note.velocity else DEFAULT_VELOCITY,
                )
            )
    events.sort(key=lambda item: (item.timestamp, item.instrument))
    return events, bpm


def midi_file_uses_drum_channel(path: str | Path) -> bool:
    """Return True if every note-on message uses the GM percussion channel."""
    midi = mido.MidiFile(str(path))
    note_ons = [
        message
        for track in midi.tracks
        for message in track
        if message.type == "note_on" and message.velocity > 0
    ]
    if not note_ons:
        return True
    return all(message.channel == MIDI_DRUM_CHANNEL for message in note_ons)


def export_events_json(
    raw_events: Sequence[DrumEvent],
    quantized_events: Sequence[QuantizedDrumEvent],
    path: str | Path,
    bpm: float,
    *,
    grid_offset: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write raw and quantized timestamps for analysis (JSON sidecar)."""
    json_path = Path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "bpm": bpm,
        "grid_offset": grid_offset,
        "n_events": len(quantized_events),
        "events": [
            {
                "instrument": item.instrument,
                "raw_timestamp": item.raw_timestamp,
                "quantized_timestamp": item.timestamp,
                "grid_index": item.grid_index,
                "velocity": item.velocity,
            }
            for item in quantized_events
        ],
        "raw_events": [
            {
                "instrument": item.instrument,
                "timestamp": item.timestamp,
                "velocity": item.velocity,
            }
            for item in raw_events
        ],
    }
    if extra:
        payload.update(extra)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s events to %s", len(quantized_events), json_path)
    return json_path


def export_quantized_transcription(
    events: Sequence[DrumEvent],
    bpm: float,
    midi_path: str | Path,
    events_path: str | Path | None = None,
    *,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    velocity: int = DEFAULT_VELOCITY,
    grid_offset: GridOffset = 0.0,
    extra: dict[str, Any] | None = None,
    raw_events: Sequence[DrumEvent] | None = None,
    soft_quantize: bool = False,
    max_snap_fraction: float = 0.35,
    collapse_duplicates: bool = True,
) -> list[QuantizedDrumEvent]:
    """Quantize onsets to 1/16, write MIDI, and optionally write a JSON sidecar.

    ``raw_events`` are the onsets written as ``raw_events`` in the sidecar when
    they differ from ``events`` (e.g. before pulse regularization). Sidecar
    ``events`` are the quantized (and optionally collapsed) notes written to MIDI.

    This is the Phase 2 application entry point: it does not require a neural
    network. Later phases feed model-decoded onsets into the same function.

    ``grid_offset`` is the time (seconds) of grid line 0, or a callable
    ``offset(t)`` for a drifting live grid. The MIDI notes stay on the audio
    timeline, so the file lines up with the source recording in a DAW.

    ``soft_quantize`` keeps off-grid raw times when an onset is farther than
    ``max_snap_fraction`` of a 1/16 from the nearest slot (see ``quantize_events``).

    ``collapse_duplicates`` (default True) keeps at most one note per
    ``(instrument, grid_index)`` so double-triggers do not stack on one slot.
    """
    normalized = [DrumEvent(item.instrument, item.timestamp, velocity) for item in events]
    quantized = quantize_events(
        normalized,
        bpm,
        grid_offset,
        soft=soft_quantize,
        max_snap_fraction=max_snap_fraction,
    )
    n_before = len(quantized)
    if collapse_duplicates:
        quantized = collapse_slot_duplicates(quantized)
    n_collapsed = n_before - len(quantized)
    # Mutate caller's extra when provided so services can read n_collapsed back.
    payload = extra if extra is not None else {}
    payload["n_collapsed"] = n_collapsed
    export_midi(
        quantized,
        midi_path,
        bpm,
        note_duration_seconds=note_duration_seconds,
        default_velocity=velocity,
        use_quantized_time=True,
    )
    if events_path is not None:
        # Sidecar stores a scalar phase (t=0); series samples live in ``extra``.
        scalar_offset = resolve_grid_offset(grid_offset, 0.0)
        export_events_json(
            normalized if raw_events is None else raw_events,
            quantized,
            events_path,
            bpm,
            grid_offset=scalar_offset,
            extra=payload,
        )
    return quantized


def _event_start(
    event: DrumEvent | QuantizedDrumEvent,
    *,
    use_quantized_time: bool,
) -> float:
    if isinstance(event, QuantizedDrumEvent):
        return event.timestamp if use_quantized_time else event.raw_timestamp
    return event.timestamp


def _first_tempo(midi: pretty_midi.PrettyMIDI, *, default_bpm: float) -> float:
    _times, tempi = midi.get_tempo_changes()
    if len(tempi) == 0:
        return default_bpm
    return float(tempi[0])


def _note_count(midi: pretty_midi.PrettyMIDI) -> int:
    return sum(len(instrument.notes) for instrument in midi.instruments)
