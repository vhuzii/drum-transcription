"""Automatic tempo / grid-offset estimation and its integration with the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from drum_transcription.constants import DEFAULT_BPM, MVP_DRUM_CLASSES
from drum_transcription.data.labels import DrumEvent, events_to_multihot
from drum_transcription.data.synthetic import render_pattern, synthesize_one_shot, write_wav
from drum_transcription.inference.tempo import (
    TempoEstimate,
    confidence_threshold,
    estimate_bpm_from_onsets,
    estimate_grid_offset,
    estimate_grid_offset_series,
    estimate_tempo,
    grid_coherence,
    refine_bpm_near,
    refine_grid_offset_from_events,
)
from drum_transcription.midi.exporter import load_midi_events
from drum_transcription.models.cnn import CNNBaseline
from drum_transcription.services.transcription_service import (
    resolve_tempo,
    transcribe_audio_to_midi,
)
from drum_transcription.training.checkpointing import save_checkpoint

SAMPLE_RATE = 22050


def _drum_track(
    bpm: float,
    seconds: float,
    *,
    offset: float = 0.0,
    jitter: float = 0.0,
    pattern: str = "backbeat",
    seed: int = 0,
) -> tuple[np.ndarray, list[DrumEvent]]:
    """Render a kick/snare/hi-hat groove with known tempo and grid phase."""
    rng = np.random.default_rng(seed)
    bank = {name: [synthesize_one_shot(name, rng=rng)] for name in MVP_DRUM_CLASSES}
    step = 60.0 / bpm / 4.0
    events: list[DrumEvent] = []
    for index in range(int((seconds - offset) / step)):
        position = index % 16
        hits: list[str] = []
        if pattern == "quarter":
            if position % 4 == 0:
                hits.append("kick" if position % 8 == 0 else "snare")
        else:
            if position in (0, 8):
                hits.append("kick")
            if position in (4, 12):
                hits.append("snare")
            if pattern == "sixteenth" or (pattern == "backbeat" and position % 2 == 0):
                hits.append("hihat_closed")
        time = max(0.0, offset + index * step + float(rng.normal(0.0, jitter)))
        events.extend(DrumEvent(name, time) for name in hits)
    audio = render_pattern(
        events, bank, bpm=bpm, duration_seconds=seconds, noise_std=0.0005, rng=rng
    )
    return audio, events


def _phase_error(offset: float, true_offset: float, bpm: float) -> float:
    """Circular distance between two grid phases, in seconds."""
    step = 60.0 / bpm / 4.0
    diff = (offset - true_offset) % step
    return min(diff, step - diff)


@pytest.mark.parametrize(
    ("bpm", "pattern", "offset"),
    [
        (100.0, "quarter", 0.2),
        (128.0, "backbeat", 0.0),
        (90.0, "sixteenth", 0.07),
        (143.0, "backbeat", 0.11),
    ],
)
def test_estimates_known_tempo_and_offset(bpm: float, pattern: str, offset: float) -> None:
    audio, _ = _drum_track(bpm, 30.0, offset=offset, jitter=0.008, pattern=pattern)
    estimate = estimate_tempo(audio, sample_rate=SAMPLE_RATE)
    assert estimate.reliable
    assert estimate.source == "auto"
    assert estimate.bpm == pytest.approx(bpm, rel=0.01)
    assert _phase_error(estimate.offset, offset, estimate.bpm) < 0.025


def test_estimates_slow_tempo_of_long_recording() -> None:
    """Long files have a comb of near-equal coherence peaks; windowed refinement copes."""
    audio, _ = _drum_track(97.3, 100.0, jitter=0.012, pattern="quarter", seed=3)
    estimate = estimate_tempo(audio, sample_rate=SAMPLE_RATE)
    assert estimate.reliable
    assert estimate.bpm == pytest.approx(97.3, abs=0.15)


def test_manual_bpm_only_estimates_the_offset() -> None:
    audio, _ = _drum_track(110.0, 20.0, offset=0.05)
    estimate = estimate_tempo(audio, sample_rate=SAMPLE_RATE, bpm=110.0)
    assert estimate.source == "manual"
    assert estimate.bpm == 110.0
    assert estimate.bpm_nominal == 110.0
    assert estimate.offset_times == ()
    assert _phase_error(estimate.offset, 0.05, 110.0) < 0.02


def test_refine_bpm_near_recovers_slight_off_nominal() -> None:
    # Onsets at 90.06 BPM; a user-supplied 90.0 should refine toward 90.06.
    true_bpm = 90.06
    step = 60.0 / true_bpm / 4.0
    times = np.array([i * step for i in range(0, 400, 2)], dtype=np.float64)
    weights = np.ones(len(times))
    refined = refine_bpm_near(times, weights, 90.0, band=0.75, step=0.01)
    assert refined == pytest.approx(true_bpm, abs=0.02)
    # Exact grid at 90.0 scores worse than the refined tempo.
    _off90, score90 = estimate_grid_offset(times, weights, 90.0)
    _off_r, score_r = estimate_grid_offset(times, weights, refined)
    assert score_r >= score90


def test_estimate_grid_offset_series_tracks_linear_drift() -> None:
    bpm = 90.0
    step = 60.0 / bpm / 4.0
    # Onsets sit on a 1/16 grid whose phase drifts from 0.10 s → 0.02 s.
    times_list: list[float] = []
    for index in range(0, 720, 2):  # ~120 s of eighth-note hits
        t_nominal = index * step
        frac = t_nominal / (720 * step)
        local_off = 0.10 - 0.08 * frac
        times_list.append(local_off + index * step)
    times = np.asarray(times_list, dtype=np.float64)
    weights = np.ones(len(times))
    global_off, off_times, off_values = estimate_grid_offset_series(
        times, weights, bpm, window_seconds=15.0, hop_seconds=5.0
    )
    assert off_times, "expected a non-empty series for drifting phase"
    assert len(off_times) == len(off_values)
    est = TempoEstimate(
        bpm,
        global_off,
        1.0,
        len(times),
        True,
        offset_times=off_times,
        offset_values=off_values,
    )
    early = est.offset_at(10.0)
    late = est.offset_at(110.0)
    assert early > late
    assert _phase_error(early, 0.10, bpm) < 0.04
    assert _phase_error(late, 0.02, bpm) < 0.04


def test_estimate_grid_offset_series_gates_stable_phase() -> None:
    bpm = 120.0
    step = 60.0 / bpm / 4.0
    true_offset = 0.03
    times = np.array([true_offset + i * step for i in range(0, 200, 2)], dtype=np.float64)
    weights = np.ones(len(times))
    global_off, off_times, off_values = estimate_grid_offset_series(times, weights, bpm)
    assert off_times == ()
    assert off_values == ()
    assert _phase_error(global_off, true_offset, bpm) < 0.01


def test_estimate_grid_offset_recovers_known_phase() -> None:
    bpm = 95.0
    step = 60.0 / bpm / 4.0
    true_offset = 0.04
    times = np.array([true_offset + i * step for i in range(0, 64, 2)], dtype=np.float64)
    # Add a few distractors half a step off with low weight.
    distractors = times[:5] + 0.5 * step
    all_times = np.concatenate([times, distractors])
    weights = np.concatenate([np.ones(len(times)), np.full(len(distractors), 0.1)])
    offset, score = estimate_grid_offset(all_times, weights, bpm)
    assert score > 0.7
    assert _phase_error(offset, true_offset, bpm) < 0.01


def test_refine_grid_offset_weights_kick_snare() -> None:
    bpm = 120.0
    events = [
        DrumEvent("kick", 0.05),
        DrumEvent("snare", 0.55),
        DrumEvent("kick", 1.05),
        DrumEvent("snare", 1.55),
        DrumEvent("kick", 2.05),
        DrumEvent("snare", 2.55),
        # Sparse hi-hat on a conflicting phase should not dominate.
        DrumEvent("hihat_closed", 0.0),
        DrumEvent("hihat_closed", 0.5),
        DrumEvent("hihat_closed", 1.0),
    ]
    offset = refine_grid_offset_from_events(events, bpm)
    assert _phase_error(offset, 0.05, bpm) < 0.03


def test_refine_grid_offset_keeps_better_current() -> None:
    bpm = 120.0
    # Onsets already agree with offset 0.05; a worse current is replaced, a
    # better/equal current is kept.
    events = [
        DrumEvent("kick", 0.05 + 0.5 * i) for i in range(8)
    ] + [DrumEvent("snare", 0.30 + 0.5 * i) for i in range(8)]
    improved = refine_grid_offset_from_events(events, bpm, current_offset=0.0)
    assert _phase_error(improved, 0.05, bpm) < 0.03
    kept = refine_grid_offset_from_events(events, bpm, current_offset=0.05)
    assert _phase_error(kept, 0.05, bpm) < 1e-6


def test_silence_and_short_audio_are_unreliable() -> None:
    silent = estimate_tempo(np.zeros(SAMPLE_RATE * 10, dtype=np.float32), sample_rate=SAMPLE_RATE)
    assert silent.reliable is False
    assert silent.bpm == DEFAULT_BPM
    assert silent.offset == 0.0

    short, _ = _drum_track(120.0, 2.0)
    estimate = estimate_tempo(short, sample_rate=SAMPLE_RATE)
    assert estimate.reliable is False
    assert estimate.bpm == DEFAULT_BPM


def test_arrhythmic_onsets_fall_back_to_default() -> None:
    rng = np.random.default_rng(5)
    bank = {name: [synthesize_one_shot(name, rng=rng)] for name in MVP_DRUM_CLASSES}
    times = np.sort(rng.uniform(0.0, 20.0, 40))
    events = [DrumEvent("snare", float(t)) for t in times]
    audio = render_pattern(events, bank, bpm=120.0, duration_seconds=20.0, rng=rng)
    estimate = estimate_tempo(audio, sample_rate=SAMPLE_RATE)
    assert estimate.reliable is False
    assert estimate.bpm == DEFAULT_BPM


def test_grid_coherence_is_one_for_perfect_grid() -> None:
    bpm = 120.0
    times = 0.04 + np.arange(64) * 0.125
    coherence, offset = grid_coherence(times, np.ones(64), bpm)
    assert coherence == pytest.approx(1.0)
    assert offset == pytest.approx(0.04, abs=1e-6)


def test_estimate_bpm_from_onsets_resolves_octave_with_prior() -> None:
    # Quarter notes at 100 BPM fit 100 and 200 BPM equally well; the prior picks 100.
    times = np.arange(60) * 0.6
    assert estimate_bpm_from_onsets(times, np.ones(times.size)) == pytest.approx(100.0, abs=0.05)


def test_estimate_bpm_from_onsets_is_precise_on_long_files() -> None:
    times = np.arange(300) * (60.0 / 112.4)
    assert estimate_bpm_from_onsets(times, np.ones(times.size)) == pytest.approx(112.4, abs=0.02)


def test_confidence_threshold_shrinks_with_more_onsets() -> None:
    assert confidence_threshold(10) > confidence_threshold(100) > confidence_threshold(1000)
    assert confidence_threshold(1) <= 0.8


def test_resolve_tempo_defaults(tmp_path: Path) -> None:
    # Fully manual: nothing is estimated, the audio file is not even opened.
    assert resolve_tempo(tmp_path / "missing.wav", 120.0, 0.0) == (120.0, 0.0, None)
    assert resolve_tempo(tmp_path / "missing.wav", 100.0, 0.03) == (100.0, 0.03, None)
    # Manual BPM without an offset estimates the phase, so the audio is read.
    with pytest.raises(FileNotFoundError):
        resolve_tempo(tmp_path / "missing.wav", 120.0, None)
    with pytest.raises(ValueError, match="positive"):
        resolve_tempo(tmp_path / "missing.wav", -5.0, None)
    with pytest.raises(ValueError, match="non-negative"):
        resolve_tempo(tmp_path / "missing.wav", 120.0, -0.1)
    with pytest.raises(ValueError, match="auto"):
        resolve_tempo(tmp_path / "missing.wav", 120.0, "later")


def test_service_auto_bpm_end_to_end(tmp_path: Path) -> None:
    bpm, offset = 104.0, 0.09
    audio, _ = _drum_track(bpm, 24.0, offset=offset, jitter=0.006)
    wav_path = tmp_path / "groove.wav"
    write_wav(wav_path, audio, SAMPLE_RATE)

    model = CNNBaseline(n_classes=len(MVP_DRUM_CLASSES), n_mels=128)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=None,
        epoch=0,
        metrics={},
        config={"model": {"name": "cnn", "classes": list(MVP_DRUM_CLASSES)}},
        class_thresholds={name: 0.0 for name in MVP_DRUM_CLASSES},
        class_names=list(MVP_DRUM_CLASSES),
    )

    midi_path = tmp_path / "out.mid"
    json_path = tmp_path / "out.json"
    result = transcribe_audio_to_midi(
        wav_path, ckpt, bpm=None, midi_path=midi_path, events_path=json_path
    )

    assert isinstance(result.tempo, TempoEstimate)
    assert result.bpm == pytest.approx(bpm, rel=0.01)
    assert _phase_error(result.grid_offset, offset, result.bpm) < 0.025
    _events, midi_bpm = load_midi_events(midi_path)
    assert midi_bpm == pytest.approx(result.bpm, rel=1e-3)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["bpm"] == pytest.approx(result.bpm)
    assert payload["grid_offset"] == pytest.approx(result.grid_offset)
    assert payload["bpm_source"] == "auto"

    # Hard quantize (default): notes lie on the shifted grid.
    step = 60.0 / result.bpm / 4.0
    for event in result.quantized_events:
        k = (event.timestamp - result.grid_offset) / step
        assert k == pytest.approx(round(k), abs=1e-6)

    # Manual/metronome BPM is kept exact; only the grid phase is estimated.
    manual = transcribe_audio_to_midi(
        wav_path, ckpt, bpm=bpm, midi_path=tmp_path / "m.mid", events_path=None
    )
    assert isinstance(manual.tempo, TempoEstimate)
    assert manual.bpm == bpm
    assert manual.tempo.offset_times == ()
    assert _phase_error(manual.grid_offset, offset, bpm) < 0.025

    # An explicit offset of 0 anchors the grid at t = 0 without estimation.
    anchored = transcribe_audio_to_midi(
        wav_path,
        ckpt,
        bpm=120.0,
        midi_path=tmp_path / "a.mid",
        events_path=None,
        grid_offset=0.0,
    )
    assert anchored.grid_offset == 0.0
    assert anchored.tempo is None


def test_events_to_multihot_respects_grid_offset() -> None:
    bpm = 120.0  # step = 0.125 s
    events = [DrumEvent("kick", 0.30), DrumEvent("snare", 0.43)]
    plain = events_to_multihot(events, bpm, class_names=MVP_DRUM_CLASSES)
    shifted = events_to_multihot(events, bpm, class_names=MVP_DRUM_CLASSES, offset=0.05)
    # 0.30 / 0.125 = 2.4 -> 2 ; (0.30 - 0.05) / 0.125 = 2.0 -> 2
    # 0.43 / 0.125 = 3.44 -> 3 ; (0.43 - 0.05) / 0.125 = 3.04 -> 3
    assert plain[2, 0] == 1.0 and plain[3, 1] == 1.0
    assert shifted[2, 0] == 1.0 and shifted[3, 1] == 1.0
    # Events near a cell boundary move cell only with the offset.
    boundary = [DrumEvent("kick", 0.19)]
    assert events_to_multihot(boundary, bpm, class_names=MVP_DRUM_CLASSES)[2, 0] == 1.0
    assert events_to_multihot(boundary, bpm, class_names=MVP_DRUM_CLASSES, offset=0.05)[1, 0] == 1.0
