"""Application services. The UI and CLI call this layer, not the models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from drum_transcription.constants import DEFAULT_NOTE_DURATION_SECONDS, DEFAULT_VELOCITY
from drum_transcription.data.labels import DrumEvent, QuantizedDrumEvent, events_to_multihot
from drum_transcription.midi.exporter import export_quantized_transcription


@dataclass(frozen=True)
class QuantizedTranscription:
    """Result of snapping onsets to a 1/16 grid and writing MIDI."""

    bpm: float
    events: tuple[QuantizedDrumEvent, ...]
    midi_path: Path
    events_path: Path | None


@dataclass(frozen=True)
class AudioTranscriptionResult:
    """Full audio → MIDI transcription result."""

    bpm: float
    raw_events: tuple[DrumEvent, ...]
    quantized_events: tuple[QuantizedDrumEvent, ...]
    midi_path: Path
    events_path: Path | None
    grid: object | None = None


def transcribe_events_to_midi(
    events: Sequence[DrumEvent],
    bpm: float,
    midi_path: str | Path,
    events_path: str | Path | None = None,
    *,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    velocity: int = DEFAULT_VELOCITY,
) -> QuantizedTranscription:
    """Quantize a list of drum onsets and export MIDI plus an optional JSON sidecar."""
    midi = Path(midi_path)
    sidecar = Path(events_path) if events_path is not None else None
    quantized = export_quantized_transcription(
        events,
        bpm,
        midi,
        sidecar,
        note_duration_seconds=note_duration_seconds,
        velocity=velocity,
    )
    return QuantizedTranscription(
        bpm=bpm,
        events=tuple(quantized),
        midi_path=midi,
        events_path=sidecar,
    )


def transcribe_audio_to_midi(
    audio_path: str | Path,
    checkpoint: str | Path,
    bpm: float,
    midi_path: str | Path,
    events_path: str | Path | None = None,
    *,
    device: str | None = None,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    velocity: int = DEFAULT_VELOCITY,
    class_names: Sequence[str] | None = None,
) -> AudioTranscriptionResult:
    """Run model inference on a WAV and write quantized MIDI + JSON events.

    The Streamlit UI and CLI ``transcribe`` command both call this function.
    """
    from drum_transcription.inference.predictor import DrumPredictor

    predictor = DrumPredictor(checkpoint, device=device)
    raw_events = predictor.predict_events(audio_path, velocity=velocity)
    names = tuple(class_names) if class_names is not None else tuple(predictor.class_names)
    result = transcribe_events_to_midi(
        raw_events,
        bpm=bpm,
        midi_path=midi_path,
        events_path=events_path,
        note_duration_seconds=note_duration_seconds,
        velocity=velocity,
    )
    duration = 0.0
    if result.events:
        duration = max(e.timestamp for e in result.events) + (60.0 / bpm / 4.0)
    grid = events_to_multihot(
        raw_events,
        bpm,
        duration_seconds=max(duration, 60.0 / bpm),
        class_names=names,
    )
    return AudioTranscriptionResult(
        bpm=bpm,
        raw_events=tuple(raw_events),
        quantized_events=result.events,
        midi_path=result.midi_path,
        events_path=result.events_path,
        grid=grid,
    )
