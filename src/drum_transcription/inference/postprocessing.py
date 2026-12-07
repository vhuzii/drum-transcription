"""Convert frame-wise probabilities into discrete drum onsets."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np

from drum_transcription.constants import DEFAULT_THRESHOLD, DEFAULT_VELOCITY, MVP_DRUM_CLASSES
from drum_transcription.data.labels import DrumEvent

LOGGER = logging.getLogger(__name__)

REFINE_WINDOW_SECONDS = 0.03
KICK_SNARE_COINCIDENCE_SECONDS = 0.04
# A kick is "isolated" when no snare is within this distance; such kicks give
# the per-recording reference level of a real kick.
KICK_ISOLATION_SECONDS = 0.1
KICK_LOW_BAND_HZ = (30.0, 120.0)
KICK_LOW_N_FFT = 2048
# A struck closed hi-hat is a sharp transient in the high band. Onsets that do
# not raise this band are not new hits (sustained ring, bleed, repeated slot).
HIHAT_HIGH_BAND_HZ = (5000.0, 11025.0)
HIHAT_HIGH_N_FFT = 2048
HIHAT_MIN_RISE_DB = 6.0
# Used when a recording has too few isolated kicks / snares to calibrate:
# minimum rise of low-band energy (dB) for a coincident kick to be kept.
KICK_FALLBACK_RISE_DB = 15.0
_MIN_REFERENCE_HITS = 4


def probabilities_to_events(
    probs: np.ndarray,
    *,
    class_names: Sequence[str] = MVP_DRUM_CLASSES,
    thresholds: Mapping[str, float] | None = None,
    hop_length: int = 256,
    sample_rate: int = 22050,
    min_distance_seconds: float = 0.03,
    velocity: int = DEFAULT_VELOCITY,
) -> list[DrumEvent]:
    """Peak-pick per-class onsets from a ``[time, classes]`` probability matrix.

    Simultaneous hits of different instruments are all kept.
    """
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D [T, C], got {probs.shape}")
    if probs.shape[1] != len(class_names):
        raise ValueError("probs.shape[1] must equal len(class_names)")

    thr_map = {name: DEFAULT_THRESHOLD for name in class_names}
    if thresholds:
        thr_map.update(dict(thresholds))

    min_distance = max(1, round(min_distance_seconds * sample_rate / hop_length))
    events: list[DrumEvent] = []

    for class_index, name in enumerate(class_names):
        series = probs[:, class_index]
        thr = thr_map[name]
        peaks = _peak_pick(series, threshold=thr, min_distance=min_distance)
        for frame in peaks:
            timestamp = frame * hop_length / float(sample_rate)
            score = float(series[frame])
            events.append(
                DrumEvent(name, float(timestamp), velocity, confidence=score)
            )

    events.sort(key=lambda e: (e.timestamp, e.instrument))
    return events


def _peak_pick(series: np.ndarray, *, threshold: float, min_distance: int) -> list[int]:
    """Local maxima above threshold with a minimum frame distance."""
    if series.size == 0:
        return []
    # Pad ends so edge peaks are detectable.
    padded = np.pad(series, (1, 1), mode="constant", constant_values=0.0)
    candidates = []
    for i in range(1, len(padded) - 1):
        value = padded[i]
        if value < threshold:
            continue
        if value >= padded[i - 1] and value > padded[i + 1]:
            candidates.append(i - 1)  # un-pad index

    if not candidates:
        # Fallback: any frame above threshold (isolated activations).
        candidates = [int(i) for i, v in enumerate(series) if v >= threshold]

    selected: list[int] = []
    for idx in sorted(candidates, key=lambda i: series[i], reverse=True):
        if all(abs(idx - s) >= min_distance for s in selected):
            selected.append(idx)
    return sorted(selected)


def refine_onsets_to_audio(
    events: Sequence[DrumEvent],
    waveform: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    window_seconds: float = REFINE_WINDOW_SECONDS,
    fallback_shift_seconds: float | None = None,
) -> list[DrumEvent]:
    """Move each onset to the strongest spectral-flux peak of the audio near it.

    Model onsets are frame-quantized and lag the attack by about one hop. Each
    onset is first shifted earlier by ``fallback_shift_seconds`` (default: one
    hop), then snaps to the largest local maximum of the onset-strength curve
    within ``±window_seconds`` of that position, if there is one.
    """
    from drum_transcription.inference.tempo import onset_strength_envelope

    if not events:
        return []
    fallback = (
        hop_length / float(sample_rate)
        if fallback_shift_seconds is None
        else fallback_shift_seconds
    )
    envelope = onset_strength_envelope(
        np.ascontiguousarray(waveform, dtype=np.float32),
        sample_rate=sample_rate,
        hop_length=hop_length,
    )
    peak_times, peak_values = _flux_peaks(envelope, sample_rate / float(hop_length))
    refined: list[DrumEvent] = []
    n_snapped = 0
    for event in events:
        timestamp = event.timestamp - fallback
        in_window = np.flatnonzero(np.abs(peak_times - timestamp) <= window_seconds)
        if in_window.size:
            timestamp = float(peak_times[in_window[np.argmax(peak_values[in_window])]])
            n_snapped += 1
        refined.append(
            DrumEvent(
                event.instrument,
                max(0.0, timestamp),
                event.velocity,
                confidence=event.confidence,
            )
        )
    LOGGER.info("Onset refine: %s/%s onsets snapped to audio attacks", n_snapped, len(events))
    refined.sort(key=lambda e: (e.timestamp, e.instrument))
    return refined


def merge_close_same_class(
    events: Sequence[DrumEvent],
    *,
    min_gap_seconds: float = 0.025,
) -> list[DrumEvent]:
    """Drop same-instrument onsets closer than ``min_gap_seconds``.

    After ``refine_onsets_to_audio``, two peak-picked detections of one hit can
    snap onto the same flux peak (identical or near-identical times). Keep the
    earliest of each run so kick filters and quantization see one attack.
    Different instruments at the same time are left alone.
    """
    if min_gap_seconds < 0:
        raise ValueError(f"min_gap_seconds must be >= 0, got {min_gap_seconds}")
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (e.timestamp, e.instrument))
    if min_gap_seconds == 0:
        return ordered
    kept: list[DrumEvent] = []
    last_time: dict[str, float] = {}
    for event in ordered:
        previous = last_time.get(event.instrument)
        if previous is not None and event.timestamp - previous < min_gap_seconds:
            continue
        kept.append(event)
        last_time[event.instrument] = event.timestamp
    if len(kept) < len(ordered):
        LOGGER.info(
            "Merged close same-class onsets: %s → %s (gap %.0f ms)",
            len(ordered),
            len(kept),
            min_gap_seconds * 1000.0,
        )
    return kept


def filter_kick_on_snare(
    events: Sequence[DrumEvent],
    waveform: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    coincidence_seconds: float = KICK_SNARE_COINCIDENCE_SECONDS,
) -> list[DrumEvent]:
    """Drop kicks that coincide with a snare but have no kick-like low end.

    A snare hit carries some low-frequency energy, so a model trained on mixes
    where snares always came with kicks reports a kick on most snares. Real kicks
    are recognised by the level of the 30-120 Hz band at the onset: the threshold
    is the midpoint (log domain) between the median level of kicks with no snare
    nearby and the median level at snare hits of the same recording. Without
    enough reference hits, a fixed rise of ``KICK_FALLBACK_RISE_DB`` is required.
    """
    kicks = [e for e in events if e.instrument == "kick"]
    snares = np.array(sorted(e.timestamp for e in events if e.instrument == "snare"))
    if not kicks or snares.size == 0:
        return list(events)

    low = _band_log_energy(waveform, sample_rate, hop_length, KICK_LOW_BAND_HZ)
    fps = sample_rate / float(hop_length)

    def nearest_snare(t: float) -> float:
        return float(np.min(np.abs(snares - t)))

    isolated = [e for e in kicks if nearest_snare(e.timestamp) > KICK_ISOLATION_SECONDS]
    kick_levels = [_level_at(low, e.timestamp, fps) for e in isolated]
    snare_levels = [_level_at(low, t, fps) for t in snares]
    use_levels = (
        len(kick_levels) >= _MIN_REFERENCE_HITS and len(snare_levels) >= _MIN_REFERENCE_HITS
    )
    threshold = 0.0
    if use_levels:
        kick_ref = float(np.median(kick_levels))
        snare_ref = float(np.median(snare_levels))
        use_levels = kick_ref > snare_ref
        threshold = 0.5 * (kick_ref + snare_ref)

    kept: list[DrumEvent] = []
    dropped = 0
    for event in events:
        if event.instrument == "kick" and nearest_snare(event.timestamp) <= coincidence_seconds:
            if use_levels:
                is_kick = _level_at(low, event.timestamp, fps) >= threshold
            else:
                is_kick = _rise_db_at(low, event.timestamp, fps) >= KICK_FALLBACK_RISE_DB
            if not is_kick:
                dropped += 1
                continue
        kept.append(event)
    LOGGER.info(
        "Kick-on-snare filter: dropped %s of %s kicks (%s)",
        dropped,
        len(kicks),
        "calibrated on this recording" if use_levels else "fixed low-band rise",
    )
    return kept


# If predicted kicks are not clearly stronger in 30-120 Hz than snares / ambient,
# the recording likely has no real kick and the kicks are hallucinations.
_KICK_SNARE_LEVEL_MARGIN_DB = 3.0
_KICK_AMBIENT_MARGIN_DB = 6.0
_KICK_GLOBAL_MIN_RISE_DB = 12.0


def filter_kicks_without_low_end(
    events: Sequence[DrumEvent],
    waveform: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    ambient_margin_db: float = _KICK_AMBIENT_MARGIN_DB,
    snare_margin_db: float = _KICK_SNARE_LEVEL_MARGIN_DB,
    min_rise_db: float = _KICK_GLOBAL_MIN_RISE_DB,
) -> list[DrumEvent]:
    """Drop kick onsets when the recording has no kick-like low-band energy.

    Used after ``filter_kick_on_snare``. All kicks are removed when:

    * the loudest kick is within ``ambient_margin_db`` of the median 30-120 Hz
      floor, or
    * snares exist and the median kick level is not at least ``snare_margin_db``
      above the median snare level (snare/hh-only takes with ghost kicks).

    Otherwise individual kicks with a weak low-band rise (``< min_rise_db``)
    are dropped.
    """
    kicks = [e for e in events if e.instrument == "kick"]
    if not kicks:
        return list(events)

    low = _band_log_energy(waveform, sample_rate, hop_length, KICK_LOW_BAND_HZ)
    fps = sample_rate / float(hop_length)
    ambient = float(np.median(low))
    kick_levels = [_level_at(low, e.timestamp, fps) for e in kicks]
    peak = max(kick_levels)
    peak_above_db = (peak - ambient) * 10.0 / np.log(10.0)
    # Use the upper quartile of predicted kicks: a flood of false kicks must not
    # pull the median below snares and trigger a total drop when real low-end
    # clearly exists in the take.
    kick_ref = float(np.percentile(kick_levels, 75))
    snares = [e.timestamp for e in events if e.instrument == "snare"]
    snare_gap_db = None
    if snares:
        snare_levels = [_level_at(low, t, fps) for t in snares]
        snare_gap_db = (kick_ref - float(np.median(snare_levels))) * (10.0 / np.log(10.0))

    # Drop everything when the take has no kick-like low end, or when even the
    # stronger predicted kicks are no louder in 30-120 Hz than snares (typical
    # of snare/hh-only recordings with ghost kicks).
    drop_all = peak_above_db < ambient_margin_db or (
        snare_gap_db is not None and snare_gap_db < snare_margin_db
    )
    if drop_all:
        LOGGER.info(
            "No kick-like low end in recording "
            "(peak %.1f dB above ambient, kick−snare %.1f dB); dropping all %s kicks",
            peak_above_db,
            -1.0 if snare_gap_db is None else snare_gap_db,
            len(kicks),
        )
        return [e for e in events if e.instrument != "kick"]

    kept: list[DrumEvent] = []
    dropped = 0
    for event in events:
        if event.instrument == "kick":
            if _rise_db_at(low, event.timestamp, fps) < min_rise_db:
                dropped += 1
                continue
        kept.append(event)
    if dropped:
        LOGGER.info(
            "Weak-kick filter: dropped %s of %s kicks (rise < %.0f dB)",
            dropped,
            len(kicks),
            min_rise_db,
        )
    return kept


def filter_hihat_without_attack(
    events: Sequence[DrumEvent],
    waveform: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    instrument: str = "hihat_closed",
    band_hz: tuple[float, float] = HIHAT_HIGH_BAND_HZ,
    n_fft: int = HIHAT_HIGH_N_FFT,
    min_rise_db: float = HIHAT_MIN_RISE_DB,
) -> list[DrumEvent]:
    """Drop hi-hat onsets that have no high-frequency attack.

    A struck closed hi-hat produces a sharp transient in the 5-11 kHz band. When
    the model fires on frames where that band does not rise (sustained ring,
    bleed from another drum, or a repeated 1/16 slot), the detection is not a new
    hit and is removed. This mirrors the kick low-band gate on the high band, and
    encodes the rule "no spectral jump ⇒ not a new note".

    A safety guard keeps the strongest-rise hit when every hi-hat would be
    dropped, so a genuinely soft take never loses the instrument entirely.
    """
    hats = [e for e in events if e.instrument == instrument]
    if not hats:
        return list(events)

    band = _band_log_energy(waveform, sample_rate, hop_length, band_hz, n_fft=n_fft)
    fps = sample_rate / float(hop_length)
    rises = {id(e): _rise_db_at(band, e.timestamp, fps) for e in hats}
    keep_anyway = None
    if all(rises[id(e)] < min_rise_db for e in hats):
        keep_anyway = max(hats, key=lambda e: rises[id(e)])

    kept: list[DrumEvent] = []
    dropped = 0
    for event in events:
        if event.instrument == instrument and event is not keep_anyway:
            if rises[id(event)] < min_rise_db:
                dropped += 1
                continue
        kept.append(event)
    if dropped:
        LOGGER.info(
            "Hi-hat attack filter: dropped %s of %s %s onsets (high-band rise < %.0f dB)",
            dropped,
            len(hats),
            instrument,
            min_rise_db,
        )
    return kept


def _flux_peaks(envelope: np.ndarray, frames_per_second: float) -> tuple[np.ndarray, np.ndarray]:
    """Times and heights of local maxima of the onset-strength curve above its median."""
    if envelope.size < 3:
        return np.zeros(0), np.zeros(0)
    floor = float(np.median(envelope))
    inner = envelope[1:-1]
    is_peak = (inner > envelope[:-2]) & (inner >= envelope[2:]) & (inner > floor)
    indices = np.flatnonzero(is_peak) + 1
    return indices / frames_per_second, envelope[indices]


def _band_log_energy(
    waveform: np.ndarray,
    sample_rate: int,
    hop_length: int,
    band_hz: tuple[float, float],
    *,
    n_fft: int = KICK_LOW_N_FFT,
) -> np.ndarray:
    """Natural-log energy of a frequency band per STFT frame (frames on ``hop_length``)."""
    import torch

    signal = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    window = torch.hann_window(n_fft)
    spectrum = torch.stft(
        signal,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    power = spectrum.abs().pow(2).numpy()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    mask = (freqs >= band_hz[0]) & (freqs < band_hz[1])
    return np.log(power[mask].sum(axis=0) + 1e-10)


def _level_at(band: np.ndarray, timestamp: float, fps: float) -> float:
    """Peak band level just around an onset (from one frame before to 4 after)."""
    index = round(timestamp * fps)
    start = min(max(0, index - 1), band.size - 1)
    return float(band[start : max(start + 1, index + 4)].max())


def _rise_db_at(band: np.ndarray, timestamp: float, fps: float) -> float:
    """Rise in dB of the band level at an onset relative to the 60 ms before it."""
    index = round(timestamp * fps)
    before = band[max(0, index - 6) : max(1, index - 1)]
    return (_level_at(band, timestamp, fps) - float(before.mean())) * 10.0 / np.log(10.0)
