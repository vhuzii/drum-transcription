"""Automatic tempo (BPM) and beat-grid phase estimation from drum audio.

The estimator is independent of the neural network, so it keeps working when the
model is poorly calibrated. It runs in four steps:

1. **Onsets** - peaks of the half-wave-rectified spectral flux of the log-mel
   spectrogram (``onset_strength_envelope`` + ``pick_onsets``).
2. **Global tempo** - on the first seconds of the recording, every tempo in
   ``[min_bpm, max_bpm]`` is scored by how *coherent* the onset times are with the
   beat, 1/8 and 1/16 grids it implies (mean Rayleigh resultant length of the onset
   phases). A soft log-normal prior around ``prior_bpm`` resolves ties between a
   tempo and its multiples (100 vs 200 BPM for quarter notes).
3. **Refinement** - the search is repeated on windows that double in length (up to
   the whole file), each time only around the previous answer. A long recording
   makes the coherence peak very narrow, so a single global scan of the whole file
   would need an extremely fine step; the doubling schedule keeps it cheap and
   unambiguous.
4. **Grid phase** - the circular mean of the onset phases on the 1/16 grid at the
   final BPM gives the grid ``offset`` (time of grid line 0, in ``[0, step)``).

Limitations: one constant tempo per file, 1/16 phase only (the downbeat / bar line
is not detected), and the inherent tempo/subdivision ambiguity of very sparse
patterns. Pass ``--bpm`` to override.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from drum_transcription.constants import (
    DEFAULT_BPM,
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
)

LOGGER = logging.getLogger(__name__)

MIN_BPM = 60.0
MAX_BPM = 200.0
# Soft prior on tempo (log-normal). Chosen on simulated grooves from 65 to 170 BPM: it
# favours the common 80-140 BPM range when a tempo and its double fit equally well.
PRIOR_BPM = 100.0
PRIOR_SIGMA_OCTAVES = 0.7
BEAT = 1
EIGHTH = 2
SIXTEENTH = 4
SUBDIVISIONS = (BEAT, EIGHTH, SIXTEENTH)
SUBDIVISION_WEIGHTS = (1.0, 1.0, 1.0)
FIRST_WINDOW_SECONDS = 10.0
MIN_WINDOW_ONSETS = 8
MIN_ONSETS = 12
MIN_DURATION_SECONDS = 3.0
# Width of the coherence peak is about SIXTEENTH-grid drift of one cycle:
# 15 / window BPM. The scan step is a sixth of that.
_LOBE_BPM_SECONDS = 15.0
_SCAN_STEPS_PER_LOBE = 6
CONFIDENCE_NULL_FACTOR = 3.2  # about the 99th percentile of random onsets: 3 / sqrt(n)
MAX_CONFIDENCE_THRESHOLD = 0.8
_TOP_DB_NATS = 8.0 * math.log(10.0)  # 80 dB dynamic range, natural-log units
_MIN_ONSET_DISTANCE_SECONDS = 0.045
# Manual BPM is refined within this band (avoids jumping to a wrong tempo).
REFINE_BPM_BAND = 0.75
REFINE_BPM_STEP = 0.01
# Sliding-window phase tracking for live tempo drift.
OFFSET_SERIES_WINDOW_SECONDS = 15.0
OFFSET_SERIES_HOP_SECONDS = 5.0
OFFSET_SERIES_MIN_ONSETS = 10
# Need enough windows so a short/sparse take cannot invent a noisy series.
OFFSET_SERIES_MIN_WINDOWS = 8
# If local offsets span less than this fraction of a 1/16, keep a constant phase.
OFFSET_SERIES_DRIFT_GATE = 0.15
# Reject series whose consecutive unwrapped jumps exceed this fraction of a step
# (noise from sparse windows, not real tempo drift).
OFFSET_SERIES_MAX_JUMP = 0.25


@dataclass(frozen=True)
class TempoEstimate:
    """Tempo and beat-grid phase estimated from an audio signal.

    Attributes:
        bpm: Tempo in beats per minute (quarter notes). May be a fine refinement
            of a user-supplied nominal BPM (see ``bpm_nominal``).
        offset: Time of 1/16 grid line 0 in seconds, in ``[0, 60 / bpm / 4)``.
            When a time-varying series is present this is the global (mean) phase.
        confidence: Best coherence of the onsets with a beat / 1/8 / 1/16 grid in
            ``[0, 1]`` (1 = every onset exactly on the grid; about ``1/sqrt(n)`` for
            random onsets).
        n_onsets: Number of onsets used.
        reliable: False if the estimate is too weak to trust. The result is then a
            fallback (``DEFAULT_BPM``, offset ``0``) unless ``bpm`` was given.
        source: ``"auto"`` if BPM was estimated, ``"manual"`` if it was given.
        bpm_nominal: User-supplied BPM before ``refine_bpm_near``, or ``None``.
        offset_times: Window centres (seconds) for a drift-tracking phase series.
        offset_values: Local 1/16 offsets (seconds) at ``offset_times``, unwrapped
            then wrapped into ``[0, step)`` after interpolation.
    """

    bpm: float
    offset: float
    confidence: float
    n_onsets: int
    reliable: bool
    source: str = "auto"
    bpm_nominal: float | None = None
    offset_times: tuple[float, ...] = field(default_factory=tuple)
    offset_values: tuple[float, ...] = field(default_factory=tuple)

    def offset_at(self, timestamp: float) -> float:
        """Return the 1/16 grid phase at ``timestamp`` (seconds).

        With no series this is the constant ``offset``. With a series the phase is
        linearly interpolated between window centres and wrapped into ``[0, step)``.
        """
        if not self.offset_times:
            return self.offset
        step = 60.0 / self.bpm / SIXTEENTH
        times = np.asarray(self.offset_times, dtype=np.float64)
        values = np.asarray(self.offset_values, dtype=np.float64)
        # Unwrap for interpolation so a jump near 0/step is continuous.
        unwrapped = np.unwrap(values / step * 2.0 * np.pi) / (2.0 * np.pi) * step
        if timestamp <= times[0]:
            raw = float(unwrapped[0])
        elif timestamp >= times[-1]:
            raw = float(unwrapped[-1])
        else:
            raw = float(np.interp(timestamp, times, unwrapped))
        return float(raw % step)


def onset_strength_envelope(
    waveform: torch.Tensor | np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    f_min: float = DEFAULT_F_MIN,
    f_max: float = DEFAULT_F_MAX,
) -> np.ndarray:
    """Return the spectral-flux onset-strength curve, one value per STFT frame."""
    from drum_transcription.audio.features import compute_log_mel

    tensor = waveform if isinstance(waveform, torch.Tensor) else torch.from_numpy(waveform)
    log_mel = compute_log_mel(
        tensor.float(),
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
    ).numpy()
    log_mel = np.maximum(log_mel, log_mel.max() - _TOP_DB_NATS)
    flux = np.maximum(np.diff(log_mel, axis=1, prepend=log_mel[:, :1]), 0.0)
    return flux.mean(axis=0).astype(np.float64)


def pick_onsets(
    envelope: np.ndarray,
    *,
    frames_per_second: float,
    min_distance_seconds: float = _MIN_ONSET_DISTANCE_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick onset peaks from an onset-strength curve.

    Returns:
        ``(times_seconds, strengths)`` sorted by time.
    """
    if envelope.size < 3:
        return np.zeros(0), np.zeros(0)
    floor = float(np.median(envelope))
    threshold = floor + 0.25 * (float(envelope.max()) - floor)
    inner = envelope[1:-1]
    is_peak = (inner > envelope[:-2]) & (inner >= envelope[2:]) & (inner >= threshold)
    candidates = np.flatnonzero(is_peak) + 1
    min_distance = max(1, round(min_distance_seconds * frames_per_second))
    selected: list[int] = []
    for index in candidates[np.argsort(-envelope[candidates])]:
        if all(abs(int(index) - other) >= min_distance for other in selected):
            selected.append(int(index))
    selected.sort()
    frames = np.asarray(selected, dtype=np.int64)
    return frames / frames_per_second, envelope[frames]


def grid_coherence(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    subdivision: int = SIXTEENTH,
) -> tuple[float, float]:
    """Return ``(coherence, offset_seconds)`` of onsets on a grid at ``bpm``.

    The grid period is ``60 / bpm / subdivision`` seconds: ``subdivision=1`` is the
    beat (1/4 note), ``2`` is 1/8 and ``4`` is 1/16. Coherence is the weighted
    Rayleigh resultant length of the onset phases in ``[0, 1]``; the offset is the
    circular-mean phase converted to seconds.
    """
    step = 60.0 / bpm / subdivision
    total = float(weights.sum())
    if total <= 0:
        return 0.0, 0.0
    resultant = (weights * np.exp(2j * np.pi * onset_times / step)).sum() / total
    phase = (np.angle(resultant) / (2.0 * np.pi)) % 1.0
    return float(abs(resultant)), float(phase * step)


def _score_candidates(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpms: np.ndarray,
) -> np.ndarray:
    """Mean beat / 1/8 / 1/16 coherence of the onsets for each candidate BPM."""
    total = float(weights.sum())
    if total <= 0:
        return np.zeros(bpms.size)
    scores = np.zeros(bpms.size)
    for subdivision, level_weight in zip(SUBDIVISIONS, SUBDIVISION_WEIGHTS, strict=True):
        cycles_per_second = bpms * subdivision / 60.0
        phasors = np.exp(2j * np.pi * np.outer(cycles_per_second, onset_times))
        scores += level_weight * np.abs(phasors @ weights) / total
    return scores / sum(SUBDIVISION_WEIGHTS)


def _scan_step(window_seconds: float) -> float:
    return _LOBE_BPM_SECONDS / window_seconds / _SCAN_STEPS_PER_LOBE


def estimate_bpm_from_onsets(
    onset_times: np.ndarray,
    weights: np.ndarray,
    *,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    prior_bpm: float = PRIOR_BPM,
    first_window_seconds: float = FIRST_WINDOW_SECONDS,
) -> float:
    """Estimate the tempo that best explains the onset times (steps 2 and 3).

    Args:
        onset_times: Onset times in seconds (any order).
        weights: Onset strengths, same length.
        min_bpm, max_bpm: Allowed tempo range.
        prior_bpm: Centre of the log-normal prior used to break ties between a tempo
            and its multiples.
        first_window_seconds: Length of the first (global) search window.
    """
    order = np.argsort(onset_times)
    times = onset_times[order] - onset_times[order][0]
    strengths = weights[order]
    total = float(times[-1])

    window = min(first_window_seconds, total)
    while int((times <= window).sum()) < MIN_WINDOW_ONSETS and window < total:
        window = min(window * 2.0, total)
    window = max(window, 1e-3)

    sel = times <= window
    step = _scan_step(window)
    candidates = np.arange(min_bpm, max_bpm + step, step)
    prior = np.exp(-0.5 * (np.log2(candidates / prior_bpm) / PRIOR_SIGMA_OCTAVES) ** 2)
    scores = _score_candidates(times[sel], strengths[sel], candidates) * prior
    estimate = float(candidates[int(np.argmax(scores))])

    while window < total:
        window = min(window * 2.0, total)
        sel = times <= window
        half_width = 2.0 * _LOBE_BPM_SECONDS / window
        step = _scan_step(window)
        candidates = np.arange(estimate - half_width, estimate + half_width + step, step)
        candidates = candidates[candidates > 0]
        scores = _score_candidates(times[sel], strengths[sel], candidates)
        estimate = float(candidates[int(np.argmax(scores))])
    return estimate


def estimate_grid_offset(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    *,
    n_candidates: int = 64,
) -> tuple[float, float]:
    """Pick the 1/16 grid phase that maximises near-grid onset mass.

    Scans ``n_candidates`` phases in ``[0, step)`` and scores each by a triangular
    kernel that rewards onsets within half a 1/16 of a grid line (weighted by
    ``weights``). This is more robust than a single circular mean when onsets are
    sparse or mixed across instruments: a wrong half-step phase cannot win.

    Returns:
        ``(offset_seconds, normalised_score)`` with score in roughly ``[0, 1]``.
    """
    if onset_times.size == 0 or float(weights.sum()) <= 0:
        return 0.0, 0.0
    step = 60.0 / bpm / SIXTEENTH
    half = 0.5 * step
    total = float(weights.sum())
    best_offset = 0.0
    best_score = -1.0
    for index in range(max(1, n_candidates)):
        offset = (index / n_candidates) * step
        phase = np.mod(onset_times - offset, step)
        dist = np.minimum(phase, step - phase)
        proximity = np.clip(1.0 - dist / half, 0.0, 1.0)
        score = float((weights * proximity).sum())
        if score > best_score:
            best_score = score
            best_offset = offset
    return best_offset, best_score / total


def refine_bpm_near(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    *,
    band: float = REFINE_BPM_BAND,
    step: float = REFINE_BPM_STEP,
    min_improvement: float = 0.02,
    prior_sigma: float = 0.35,
) -> float:
    """Fine-tune a nominal BPM by maximising near-grid onset mass.

    Scans ``[bpm - band, bpm + band]`` in ``step`` increments. Each candidate is
    scored by ``estimate_grid_offset`` times a soft Gaussian prior centred on the
    nominal BPM, so sparse/noisy onsets do not yank the tempo to the band edge.
    The refined value is kept only when it beats the nominal score by
    ``min_improvement``; otherwise the caller's BPM is returned unchanged.
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    if band < 0:
        raise ValueError(f"band must be >= 0, got {band}")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    if onset_times.size == 0 or float(weights.sum()) <= 0:
        return float(bpm)
    # Sparse takes: shrink the search band so a few onsets cannot wander far.
    n = int(onset_times.size)
    effective_band = band if n >= 80 else band * min(1.0, n / 80.0)
    if effective_band < step:
        return float(bpm)

    def scored(candidate: float) -> float:
        _offset, near = estimate_grid_offset(onset_times, weights, candidate)
        prior = math.exp(-0.5 * ((candidate - bpm) / max(prior_sigma, 1e-6)) ** 2)
        return near * prior

    nominal_score = scored(float(bpm))
    best_bpm = float(bpm)
    best_score = nominal_score
    lo = max(1e-3, bpm - effective_band)
    hi = bpm + effective_band
    for candidate in np.arange(lo, hi + step * 0.5, step):
        score = scored(float(candidate))
        if score > best_score:
            best_score = score
            best_bpm = float(candidate)
    if best_score < nominal_score + min_improvement:
        return float(bpm)
    return best_bpm


def estimate_grid_offset_series(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    *,
    window_seconds: float = OFFSET_SERIES_WINDOW_SECONDS,
    hop_seconds: float = OFFSET_SERIES_HOP_SECONDS,
    min_onsets: int = OFFSET_SERIES_MIN_ONSETS,
    min_windows: int = OFFSET_SERIES_MIN_WINDOWS,
    drift_gate: float = OFFSET_SERIES_DRIFT_GATE,
    max_jump: float = OFFSET_SERIES_MAX_JUMP,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """Track 1/16 grid phase over time to absorb live tempo drift.

    Sliding windows yield local offsets. The series is kept only when there are
    enough well-populated windows, the circular span exceeds ``drift_gate``, and
    consecutive unwrapped jumps stay below ``max_jump`` (so sparse/noisy short
    takes fall back to a constant global offset).

    Returns:
        ``(global_offset, offset_times, offset_values)``. Times/values are empty
        when the gate keeps a constant phase.
    """
    global_offset, _score = estimate_grid_offset(onset_times, weights, bpm)
    if onset_times.size == 0 or float(weights.sum()) <= 0:
        return global_offset, (), ()
    step = 60.0 / bpm / SIXTEENTH
    order = np.argsort(onset_times)
    times = onset_times[order]
    strengths = weights[order]
    t0 = float(times[0])
    t1 = float(times[-1])
    if t1 - t0 < window_seconds * 0.5:
        return global_offset, (), ()

    centres: list[float] = []
    local_offsets: list[float] = []
    centre = t0 + window_seconds * 0.5
    while centre <= t1 + 1e-9:
        half = window_seconds * 0.5
        mask = (times >= centre - half) & (times < centre + half)
        if int(mask.sum()) >= min_onsets:
            off, _sc = estimate_grid_offset(times[mask], strengths[mask], bpm)
            centres.append(centre)
            local_offsets.append(off)
        centre += hop_seconds

    if len(local_offsets) < min_windows:
        return global_offset, (), ()

    # Circular span of local phases.
    phases = np.asarray(local_offsets, dtype=np.float64)
    unwrapped = np.unwrap(phases / step * 2.0 * np.pi) / (2.0 * np.pi) * step
    span = float(unwrapped.max() - unwrapped.min())
    if span < drift_gate * step:
        return global_offset, (), ()
    jumps = np.abs(np.diff(unwrapped))
    if jumps.size and float(jumps.max()) > max_jump * step:
        return global_offset, (), ()

    # Light 3-point moving average on the unwrapped series, then wrap.
    if len(unwrapped) >= 3:
        smoothed = np.convolve(unwrapped, np.ones(3) / 3.0, mode="same")
        smoothed[0] = unwrapped[0]
        smoothed[-1] = unwrapped[-1]
    else:
        smoothed = unwrapped
    wrapped = np.mod(smoothed, step)
    return (
        global_offset,
        tuple(float(c) for c in centres),
        tuple(float(v) for v in wrapped),
    )


def tempo_confidence(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
) -> tuple[float, float]:
    """Return ``(confidence, offset_seconds)`` for ``bpm``.

    ``confidence`` is the best coherence over beat, 1/8 and 1/16 grids, so that
    both quarter-note and subdivision-heavy patterns count as rhythmic. The offset
    is chosen by scanning the 1/16 phase (see ``estimate_grid_offset``).
    """
    confidence = max(grid_coherence(onset_times, weights, bpm, m)[0] for m in SUBDIVISIONS)
    offset, _score = estimate_grid_offset(onset_times, weights, bpm)
    return confidence, offset


def score_grid_offset(
    onset_times: np.ndarray,
    weights: np.ndarray,
    bpm: float,
    offset: float,
) -> float:
    """Weighted near-grid mass of onsets for a fixed 1/16 ``offset``."""
    if onset_times.size == 0 or float(weights.sum()) <= 0:
        return 0.0
    step = 60.0 / bpm / SIXTEENTH
    half = 0.5 * step
    phase = np.mod(onset_times - offset, step)
    dist = np.minimum(phase, step - phase)
    proximity = np.clip(1.0 - dist / half, 0.0, 1.0)
    return float((weights * proximity).sum()) / float(weights.sum())


def refine_grid_offset_from_events(
    events: Sequence[object],
    bpm: float,
    *,
    current_offset: float | None = None,
    kick_snare_weight: float = 2.5,
) -> float:
    """Re-estimate 1/16 phase from multi-instrument model onsets.

    Kick and snare get ``kick_snare_weight`` so the phase is not dominated by a
    dense hi-hat stream. When ``current_offset`` is given, the scanned candidate
    is kept only if it scores at least as well — so a good audio-flux phase is
    not replaced by a worse model-based one.
    """
    if not events:
        return 0.0 if current_offset is None else float(current_offset)
    times = np.asarray([float(getattr(e, "timestamp")) for e in events], dtype=np.float64)
    weights = np.ones(len(times), dtype=np.float64)
    for index, event in enumerate(events):
        name = str(getattr(event, "instrument", ""))
        if name in ("kick", "snare"):
            weights[index] = kick_snare_weight
    candidate, _score = estimate_grid_offset(times, weights, bpm)
    if current_offset is None:
        return candidate
    current = float(current_offset)
    if score_grid_offset(times, weights, bpm, candidate) + 1e-9 >= score_grid_offset(
        times, weights, bpm, current
    ):
        return candidate
    return current


def confidence_threshold(n_onsets: int) -> float:
    """Minimum confidence for a trustworthy estimate with ``n_onsets`` onsets.

    Random onsets give a coherence of about ``1 / sqrt(n)`` (and more when the
    best of many candidate tempi is taken), so the threshold shrinks with ``n``.
    """
    return min(MAX_CONFIDENCE_THRESHOLD, CONFIDENCE_NULL_FACTOR / math.sqrt(max(n_onsets, 1)))


def estimate_tempo(
    waveform: torch.Tensor | np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    bpm: float | None = None,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_fft: int = DEFAULT_N_FFT,
    n_mels: int = DEFAULT_N_MELS,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
    prior_bpm: float = PRIOR_BPM,
) -> TempoEstimate:
    """Estimate BPM and 1/16 grid offset of a mono drum recording.

    Args:
        waveform: Mono audio ``[time]`` or ``[1, time]`` at ``sample_rate``.
        bpm: If given, tempo is not estimated: only the grid offset for this
            tempo is computed.
        min_bpm, max_bpm: Allowed tempo range.
        prior_bpm: Centre of the soft prior that resolves octave ambiguity.

    Returns:
        A ``TempoEstimate``. When the audio is too short or has too few onsets and
        ``bpm`` is not given, ``reliable`` is False and the result is the fallback
        ``DEFAULT_BPM`` with offset ``0``.
    """
    tensor = waveform if isinstance(waveform, torch.Tensor) else torch.from_numpy(waveform)
    if tensor.ndim == 2:
        tensor = tensor.mean(dim=0)
    duration = tensor.numel() / float(sample_rate)
    manual = bpm is not None
    fallback_bpm = float(bpm) if bpm is not None else float(DEFAULT_BPM)
    source = "manual" if manual else "auto"

    if duration < MIN_DURATION_SECONDS and not manual:
        LOGGER.warning("Audio is too short (%.1f s) to estimate tempo.", duration)
        return TempoEstimate(fallback_bpm, 0.0, 0.0, 0, False, source)

    envelope = onset_strength_envelope(
        tensor,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    times, strengths = pick_onsets(envelope, frames_per_second=sample_rate / float(hop_length))
    n_onsets = int(times.size)
    if n_onsets < (3 if manual else MIN_ONSETS):
        LOGGER.warning("Only %s onsets found; cannot estimate tempo reliably.", n_onsets)
        return TempoEstimate(fallback_bpm, 0.0, 0.0, n_onsets, False, source)

    # Manual / metronome BPM: trust the given tempo exactly and use one global
    # 1/16 phase. Refining BPM or tracking a drift series on click-locked takes
    # overfits onset noise and can move notes off the DAW grid.
    if bpm is not None:
        tempo = float(bpm)
        confidence, offset = tempo_confidence(times, strengths, tempo)
        LOGGER.info(
            "Grid offset for %.2f BPM (manual/metronome): %.0f ms (confidence %.2f)",
            tempo,
            offset * 1000.0,
            confidence,
        )
        return TempoEstimate(
            tempo,
            offset,
            confidence,
            n_onsets,
            True,
            source,
            bpm_nominal=tempo,
        )

    tempo = estimate_bpm_from_onsets(
        times,
        strengths,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        prior_bpm=prior_bpm,
    )
    confidence, _global = tempo_confidence(times, strengths, tempo)
    # Auto tempo may still track slow drift; the series gate drops noisy cases.
    offset, off_times, off_values = estimate_grid_offset_series(times, strengths, tempo)
    threshold = confidence_threshold(n_onsets)
    reliable = confidence >= threshold
    LOGGER.info(
        "Tempo estimate: %.2f BPM  offset=%.0f ms  confidence=%.2f (min %.2f)  "
        "onsets=%s  reliable=%s  offset_series=%s",
        tempo,
        offset * 1000.0,
        confidence,
        threshold,
        n_onsets,
        reliable,
        len(off_times),
    )
    if not reliable:
        LOGGER.warning(
            "Tempo estimate is weak (confidence %.2f < %.2f); falling back to %.0f BPM. "
            "Pass --bpm to set it manually.",
            confidence,
            threshold,
            DEFAULT_BPM,
        )
        return TempoEstimate(
            float(DEFAULT_BPM),
            0.0,
            confidence,
            n_onsets,
            False,
            source,
        )
    return TempoEstimate(
        tempo,
        offset,
        confidence,
        n_onsets,
        True,
        source,
        offset_times=off_times,
        offset_values=off_values,
    )


def estimate_tempo_from_file(
    path: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    bpm: float | None = None,
    **kwargs: float,
) -> TempoEstimate:
    """Load an audio file (any supported format) and run ``estimate_tempo``."""
    from drum_transcription.audio.loading import load_audio

    waveform, sr = load_audio(path, sample_rate=sample_rate)
    return estimate_tempo(waveform[0], sample_rate=sr, bpm=bpm, **kwargs)  # type: ignore[arg-type]
