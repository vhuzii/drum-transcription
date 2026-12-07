"""Application services. The UI and CLI call this layer, not the models."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drum_transcription.constants import DEFAULT_NOTE_DURATION_SECONDS, DEFAULT_VELOCITY
from drum_transcription.data.labels import DrumEvent, QuantizedDrumEvent, events_to_multihot
from drum_transcription.inference.pulse_regularize import DEFAULT_FILL_MAX_GAPS
from drum_transcription.inference.quantization import GridOffset
from drum_transcription.inference.tempo import TempoEstimate
from drum_transcription.midi.exporter import export_quantized_transcription

LOGGER = logging.getLogger(__name__)
AUTO = "auto"


@dataclass(frozen=True)
class QuantizedTranscription:
    """Result of snapping onsets to a 1/16 grid and writing MIDI."""

    bpm: float
    events: tuple[QuantizedDrumEvent, ...]
    midi_path: Path
    events_path: Path | None
    grid_offset: float = 0.0
    n_collapsed: int = 0


@dataclass(frozen=True)
class AudioTranscriptionResult:
    """Full audio → MIDI transcription result.

    ``bpm`` and ``grid_offset`` are the values actually used for quantization,
    whether they were given by the user or estimated (see ``tempo``).
    """

    bpm: float
    raw_events: tuple[DrumEvent, ...]
    quantized_events: tuple[QuantizedDrumEvent, ...]
    midi_path: Path
    events_path: Path | None
    grid: object | None = None
    grid_offset: float = 0.0
    tempo: TempoEstimate | None = None
    n_collapsed: int = 0
    # Max sigmoid over time per class (file-level "classification %" heuristic).
    class_peak_scores: Mapping[str, float] | None = None


def transcribe_events_to_midi(
    events: Sequence[DrumEvent],
    bpm: float,
    midi_path: str | Path,
    events_path: str | Path | None = None,
    *,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    velocity: int = DEFAULT_VELOCITY,
    grid_offset: GridOffset = 0.0,
    extra: dict[str, Any] | None = None,
    regularize_pulse: bool = True,
    pulse_instruments: Sequence[str] = ("hihat_closed",),
    pulse_fill_max_gaps: int = DEFAULT_FILL_MAX_GAPS,
    pulse_period_sixteenths: int | None = None,
    collapse_duplicates: bool = True,
) -> QuantizedTranscription:
    """Quantize a list of drum onsets and export MIDI plus an optional JSON sidecar.

    When ``regularize_pulse`` is true (default), selected instruments (hi-hat by
    default) near a steady pulse are snapped onto it. The JSON sidecar keeps the
    input onsets as ``raw_events`` and the pulse-adjusted ones as
    ``regularized_events``.

    ``grid_offset`` may be a constant phase or a callable ``offset(t)`` for a
    drifting live grid. Pulse regularization always uses the phase at ``t=0``
    (constant approximation); quantization uses the full callable.

    ``collapse_duplicates`` keeps at most one note per ``(instrument, grid_index)``.
    """
    from drum_transcription.inference.pulse_regularize import regularize_drum_pulses
    from drum_transcription.inference.quantization import resolve_grid_offset

    prepared: Sequence[DrumEvent] = events
    payload = dict(extra or {})
    scalar_offset = resolve_grid_offset(grid_offset, 0.0)
    if regularize_pulse and pulse_instruments:
        prepared = regularize_drum_pulses(
            events,
            bpm,
            offset=scalar_offset,
            instruments=pulse_instruments,
            fill_max_gaps=pulse_fill_max_gaps,
            period_sixteenths=pulse_period_sixteenths,
        )
        payload["regularized_events"] = [
            {"instrument": e.instrument, "timestamp": e.timestamp, "velocity": e.velocity}
            for e in prepared
        ]
    midi = Path(midi_path)
    sidecar = Path(events_path) if events_path is not None else None
    quantized = export_quantized_transcription(
        prepared,
        bpm,
        midi,
        sidecar,
        note_duration_seconds=note_duration_seconds,
        velocity=velocity,
        grid_offset=grid_offset,
        extra=payload,
        raw_events=events,
        collapse_duplicates=collapse_duplicates,
    )
    return QuantizedTranscription(
        bpm=bpm,
        events=tuple(quantized),
        midi_path=midi,
        events_path=sidecar,
        grid_offset=scalar_offset,
        n_collapsed=int(payload.get("n_collapsed", 0)),
    )


def resolve_tempo(
    audio_path: str | Path,
    bpm: float | None,
    grid_offset: float | str | None,
) -> tuple[float, float, TempoEstimate | None]:
    """Decide BPM and grid offset, estimating whichever is not given.

    Args:
        audio_path: Recording to analyse when something has to be estimated.
        bpm: Tempo in BPM, or ``None`` to estimate it from the audio.
        grid_offset: Grid phase in seconds, ``"auto"`` to estimate it, or ``None``
            for the default ``"auto"``. A recording made against a metronome rarely
            starts exactly on a grid line, so the phase is estimated even when
            ``bpm`` is given; pass ``0.0`` to anchor the grid at the file start.

    Returns:
        ``(bpm, grid_offset, estimate)``; ``estimate`` is ``None`` if nothing had to
        be estimated.
    """
    from drum_transcription.inference.tempo import estimate_tempo_from_file

    if bpm is not None and bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    if grid_offset is None:
        grid_offset = AUTO
    auto_offset = isinstance(grid_offset, str)
    if auto_offset and grid_offset != AUTO:
        raise ValueError(f"grid_offset must be a number of seconds or 'auto', got {grid_offset!r}")
    if not auto_offset and float(grid_offset) < 0:
        raise ValueError(f"grid_offset must be non-negative, got {grid_offset}")

    if bpm is not None and not auto_offset:
        # Explicit phase: keep the user's BPM exactly (no refine / no series).
        return float(bpm), float(grid_offset), None

    estimate = estimate_tempo_from_file(audio_path, bpm=bpm)
    # Prefer the (possibly refined) BPM from the estimator over the raw integer.
    final_bpm = estimate.bpm
    final_offset = estimate.offset if auto_offset else float(grid_offset)
    return final_bpm, final_offset, estimate


def transcribe_audio_to_midi(
    audio_path: str | Path,
    checkpoint: str | Path,
    bpm: float | None,
    midi_path: str | Path,
    events_path: str | Path | None = None,
    *,
    device: str | None = None,
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS,
    velocity: int = DEFAULT_VELOCITY,
    class_names: Sequence[str] | None = None,
    grid_offset: float | str | None = None,
    thresholds: Mapping[str, float] | None = None,
    regularize_pulse: bool = True,
    pulse_instruments: Sequence[str] = ("hihat_closed",),
    pulse_fill_max_gaps: int = DEFAULT_FILL_MAX_GAPS,
    pulse_period_sixteenths: int | None = None,
    refine_onsets: bool = True,
    kick_snare_filter: bool = True,
    hihat_attack_filter: bool = True,
    collapse_duplicates: bool = True,
) -> AudioTranscriptionResult:
    """Run model inference on a WAV and write quantized MIDI + JSON events.

    The Streamlit UI and CLI ``transcribe`` command both call this function.

    Args:
        bpm: Tempo in BPM. Pass ``None`` to estimate BPM (and the grid offset)
            automatically from the audio.
        grid_offset: Time of 1/16 grid line 0 in seconds, ``"auto"`` or ``None``
            (see ``resolve_tempo``).
        thresholds: Optional per-class onset thresholds. Values override those
            stored in the checkpoint for the listed classes only.
        regularize_pulse: Snap hi-hat (by default) to a steady pulse so rhythmic
            ostinatos look even in MIDI. At most ``pulse_fill_max_gaps`` missing
            hits per hole are inserted, and only for quarter-note or slower pulses.
        refine_onsets: Snap model onsets to the nearest attack in the audio.
        kick_snare_filter: Drop kicks reported on snare hits that lack low end.
        hihat_attack_filter: Drop hi-hat onsets without a high-band attack (no
            spectral jump ⇒ not a new hit; removes repeated/phantom hi-hats).
        collapse_duplicates: Keep at most one MIDI note per ``(instrument, 1/16)``.
    """
    from drum_transcription.audio.loading import waveform_to_numpy
    from drum_transcription.inference.postprocessing import (
        filter_hihat_without_attack,
        filter_kick_on_snare,
        filter_kicks_without_low_end,
        merge_close_same_class,
        refine_onsets_to_audio,
    )
    from drum_transcription.inference.predictor import DrumPredictor
    from drum_transcription.inference.tempo import refine_grid_offset_from_events

    auto_offset = grid_offset is None or (
        isinstance(grid_offset, str) and grid_offset == AUTO
    )
    final_bpm, final_offset, tempo = resolve_tempo(audio_path, bpm, grid_offset)
    predictor = DrumPredictor(checkpoint, device=device)
    merged_thresholds = dict(predictor.class_thresholds)
    if thresholds:
        merged_thresholds.update({name: float(value) for name, value in thresholds.items()})
    waveform = predictor.load_waveform(audio_path)
    probs = predictor.probabilities_from_waveform(waveform)
    raw_events = predictor.events_from_probabilities(
        probs,
        velocity=velocity,
        thresholds=merged_thresholds,
    )
    class_peak_scores = {
        name: float(probs[:, i].max()) if probs.size else 0.0
        for i, name in enumerate(predictor.class_names)
    }
    mono = waveform_to_numpy(waveform)
    sample_rate = predictor.config.audio.sample_rate
    hop_length = predictor.config.audio.hop_length
    if refine_onsets:
        raw_events = refine_onsets_to_audio(raw_events, mono, sample_rate, hop_length=hop_length)
        raw_events = merge_close_same_class(raw_events)
    if kick_snare_filter:
        raw_events = filter_kick_on_snare(raw_events, mono, sample_rate, hop_length=hop_length)
        raw_events = filter_kicks_without_low_end(
            raw_events, mono, sample_rate, hop_length=hop_length
        )
    if hihat_attack_filter:
        raw_events = filter_hihat_without_attack(
            raw_events, mono, sample_rate, hop_length=hop_length
        )
    # Model-based phase refine only when the audio-flux offset is weak and we are
    # not already tracking a time-varying series: fitting the offset to model
    # onsets otherwise overfits sparse/biased detections and can shift a good
    # grid by ~1/16 (hurts already-correct takes).
    has_series = bool(tempo is not None and tempo.offset_times)
    weak_tempo = tempo is None or not tempo.reliable or tempo.confidence < 0.75
    if auto_offset and raw_events and weak_tempo and not has_series:
        refined_offset = refine_grid_offset_from_events(
            raw_events, final_bpm, current_offset=final_offset
        )
        if abs(refined_offset - final_offset) > 1e-4:
            LOGGER.info(
                "Refined grid offset from model onsets: %.0f → %.0f ms",
                final_offset * 1000.0,
                refined_offset * 1000.0,
            )
        final_offset = refined_offset
    # Prefer the drifting phase when the estimator produced a series.
    quantize_offset: GridOffset = (
        tempo.offset_at if (auto_offset and has_series and tempo is not None) else final_offset
    )
    names = tuple(class_names) if class_names is not None else tuple(predictor.class_names)
    extra: dict[str, Any] = {"bpm_source": "auto" if bpm is None else "manual"}
    if tempo is not None:
        extra["tempo_confidence"] = round(tempo.confidence, 4)
        extra["tempo_reliable"] = tempo.reliable
        if tempo.bpm_nominal is not None:
            extra["bpm_nominal"] = round(tempo.bpm_nominal, 4)
            extra["bpm_refined"] = round(tempo.bpm, 4)
        if tempo.offset_times:
            extra["offset_series"] = [
                {"t": round(t, 3), "offset_ms": round(o * 1000.0, 1)}
                for t, o in zip(tempo.offset_times, tempo.offset_values, strict=True)
            ]
    if regularize_pulse:
        extra["pulse_regularize"] = {
            "instruments": list(pulse_instruments),
            "fill_max_gaps": pulse_fill_max_gaps,
            "period_sixteenths": pulse_period_sixteenths,
        }
    result = transcribe_events_to_midi(
        raw_events,
        bpm=final_bpm,
        midi_path=midi_path,
        events_path=events_path,
        note_duration_seconds=note_duration_seconds,
        velocity=velocity,
        grid_offset=quantize_offset,
        extra=extra,
        regularize_pulse=regularize_pulse,
        pulse_instruments=pulse_instruments,
        pulse_fill_max_gaps=pulse_fill_max_gaps,
        pulse_period_sixteenths=pulse_period_sixteenths,
        collapse_duplicates=collapse_duplicates,
    )
    step = 60.0 / final_bpm / 4.0
    duration = 0.0
    if result.events:
        duration = max(e.timestamp for e in result.events) + step
    grid = events_to_multihot(
        raw_events,
        final_bpm,
        duration_seconds=max(duration, 60.0 / final_bpm),
        class_names=names,
        offset=quantize_offset,
    )
    return AudioTranscriptionResult(
        bpm=final_bpm,
        raw_events=tuple(raw_events),
        quantized_events=result.events,
        midi_path=result.midi_path,
        events_path=result.events_path,
        grid=grid,
        grid_offset=final_offset,
        tempo=tempo,
        n_collapsed=result.n_collapsed,
        class_peak_scores=class_peak_scores,
    )
