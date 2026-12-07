"""Per-class spectral statistics for thesis tables (kick / snare / hi-hat).

These are *data* descriptors averaged over one-shots or onset windows — not
learned CNN weights. STFT settings match the log-mel pipeline so numbers stay
comparable to the feature section of the paper.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from drum_transcription.constants import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_SAMPLE_RATE,
    MVP_DRUM_CLASSES,
)

LOGGER = logging.getLogger(__name__)

# Energy bands (Hz) used in the thesis write-up.
BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("low_30_120", 30.0, 120.0),
    ("mid_200_2000", 200.0, 2000.0),
    ("high_5000_11025", 5000.0, 11025.0),
)


@dataclass(frozen=True, slots=True)
class HitSpectrum:
    """Spectral descriptors for one drum hit (or one onset window)."""

    instrument: str
    path: str
    centroid_hz: float
    bandwidth_hz: float
    peak_hz: float
    energy_low: float
    energy_mid: float
    energy_high: float
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class ClassSpectrumSummary:
    """Mean ± std and min/max of hit descriptors for one instrument class."""

    instrument: str
    n_hits: int
    centroid_hz_mean: float
    centroid_hz_std: float
    centroid_hz_min: float
    centroid_hz_max: float
    bandwidth_hz_mean: float
    bandwidth_hz_std: float
    bandwidth_hz_min: float
    bandwidth_hz_max: float
    peak_hz_mean: float
    peak_hz_std: float
    peak_hz_min: float
    peak_hz_max: float
    energy_low_mean: float
    energy_low_min: float
    energy_low_max: float
    energy_mid_mean: float
    energy_mid_min: float
    energy_mid_max: float
    energy_high_mean: float
    energy_high_min: float
    energy_high_max: float


def analyze_hit_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    instrument: str,
    path: str = "",
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> HitSpectrum | None:
    """Compute spectral descriptors for a mono hit waveform."""
    audio = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if audio.size < n_fft // 4:
        return None
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return None
    audio = audio / peak

    window = np.hanning(n_fft)
    # Focus on the attack: from first sample above 10% peak, take ~80 ms.
    mag = np.abs(audio)
    attack = int(np.argmax(mag >= 0.1 * mag.max()))
    start = max(0, attack - int(0.005 * sample_rate))
    end = min(audio.size, start + max(n_fft, int(0.08 * sample_rate)))
    segment = audio[start:end]
    if segment.size < n_fft:
        segment = np.pad(segment, (0, n_fft - segment.size))

    # Mean power spectrum over short frames covering the attack.
    hop = max(1, hop_length)
    spectra: list[np.ndarray] = []
    for i in range(0, max(1, segment.size - n_fft + 1), hop):
        frame = segment[i : i + n_fft] * window
        spec = np.abs(np.fft.rfft(frame)) ** 2
        spectra.append(spec)
        if len(spectra) >= 4:
            break
    if not spectra:
        frame = segment[:n_fft] * window
        spectra = [np.abs(np.fft.rfft(frame)) ** 2]

    power = np.mean(np.stack(spectra, axis=0), axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    total = float(power.sum())
    if total <= 0.0:
        return None

    centroid = float((freqs * power).sum() / total)
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * power).sum() / total))
    peak_hz = float(freqs[int(np.argmax(power))])

    def band_frac(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(power[mask].sum() / total) if mask.any() else 0.0

    return HitSpectrum(
        instrument=instrument,
        path=path,
        centroid_hz=centroid,
        bandwidth_hz=bandwidth,
        peak_hz=peak_hz,
        energy_low=band_frac(30.0, 120.0),
        energy_mid=band_frac(200.0, 2000.0),
        energy_high=band_frac(5000.0, 11025.0),
        duration_seconds=audio.size / float(sample_rate),
    )


def analyze_hit_file(
    path: str | Path,
    instrument: str,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> HitSpectrum | None:
    """Load a one-shot WAV and return its spectral descriptors."""
    from drum_transcription.audio.loading import load_audio

    waveform, sr = load_audio(path, sample_rate=sample_rate)
    mono = waveform[0].numpy() if hasattr(waveform, "numpy") else np.asarray(waveform[0])
    return analyze_hit_waveform(
        mono,
        sr,
        instrument=instrument,
        path=str(path),
        n_fft=n_fft,
        hop_length=hop_length,
    )


def collect_hits_from_kit_dir(
    kit_root: str | Path,
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[HitSpectrum]:
    """Scan ``kit_root/<class>/*.wav`` and analyse each file as one hit."""
    root = Path(kit_root)
    hits: list[HitSpectrum] = []
    for name in classes:
        class_dir = root / name
        if not class_dir.is_dir():
            LOGGER.warning("Missing class directory: %s", class_dir)
            continue
        paths = sorted(class_dir.glob("*.wav")) + sorted(class_dir.glob("*.WAV"))
        for path in paths:
            hit = analyze_hit_file(path, name, sample_rate=sample_rate)
            if hit is not None:
                hits.append(hit)
        LOGGER.info("Class %s: analysed %s one-shots from %s", name, len(paths), class_dir)
    return hits


def collect_hits_from_class_map(
    path_to_class: Mapping[str | Path, str],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[HitSpectrum]:
    """Analyse an explicit mapping of WAV path → instrument name."""
    hits: list[HitSpectrum] = []
    for path, instrument in path_to_class.items():
        hit = analyze_hit_file(path, instrument, sample_rate=sample_rate)
        if hit is not None:
            hits.append(hit)
    return hits


def summarize_by_class(
    hits: Sequence[HitSpectrum],
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
) -> list[ClassSpectrumSummary]:
    """Aggregate mean/std descriptors per instrument."""
    summaries: list[ClassSpectrumSummary] = []
    for name in classes:
        group = [h for h in hits if h.instrument == name]
        if not group:
            continue

        def _stats(values: list[float]) -> tuple[float, float, float, float]:
            arr = np.asarray(values, dtype=np.float64)
            return (
                float(arr.mean()),
                float(arr.std(ddof=0)),
                float(arr.min()),
                float(arr.max()),
            )

        c_m, c_s, c_lo, c_hi = _stats([h.centroid_hz for h in group])
        b_m, b_s, b_lo, b_hi = _stats([h.bandwidth_hz for h in group])
        p_m, p_s, p_lo, p_hi = _stats([h.peak_hz for h in group])
        el_m, _, el_lo, el_hi = _stats([h.energy_low for h in group])
        em_m, _, em_lo, em_hi = _stats([h.energy_mid for h in group])
        eh_m, _, eh_lo, eh_hi = _stats([h.energy_high for h in group])
        summaries.append(
            ClassSpectrumSummary(
                instrument=name,
                n_hits=len(group),
                centroid_hz_mean=c_m,
                centroid_hz_std=c_s,
                centroid_hz_min=c_lo,
                centroid_hz_max=c_hi,
                bandwidth_hz_mean=b_m,
                bandwidth_hz_std=b_s,
                bandwidth_hz_min=b_lo,
                bandwidth_hz_max=b_hi,
                peak_hz_mean=p_m,
                peak_hz_std=p_s,
                peak_hz_min=p_lo,
                peak_hz_max=p_hi,
                energy_low_mean=el_m,
                energy_low_min=el_lo,
                energy_low_max=el_hi,
                energy_mid_mean=em_m,
                energy_mid_min=em_lo,
                energy_mid_max=em_hi,
                energy_high_mean=eh_m,
                energy_high_min=eh_lo,
                energy_high_max=eh_hi,
            )
        )
    return summaries


def report_to_dict(
    summaries: Sequence[ClassSpectrumSummary],
    hits: Sequence[HitSpectrum],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serialisable report for the thesis."""
    payload: dict[str, Any] = {
        "stft": {
            "sample_rate": sample_rate,
            "n_fft": n_fft,
            "hop_length": hop_length,
            "nyquist_hz": sample_rate / 2.0,
            "bands_hz": {name: [lo, hi] for name, lo, hi in BANDS_HZ},
        },
        "per_class": [asdict(s) for s in summaries],
        "n_hits_total": len(hits),
    }
    if extra:
        payload.update(extra)
    return payload


def report_to_markdown(summaries: Sequence[ClassSpectrumSummary]) -> str:
    """Compact markdown table for pasting into the coursework."""
    lines = [
        "| Class | N | Centroid mean [min–max] (Hz) | Bandwidth (Hz) | Peak (Hz) | "
        "Energy low % mean [min–max] | Mid % | High % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.instrument} | {s.n_hits} | "
            f"{s.centroid_hz_mean:.0f} [{s.centroid_hz_min:.0f}–{s.centroid_hz_max:.0f}] | "
            f"{s.bandwidth_hz_mean:.0f} [{s.bandwidth_hz_min:.0f}–{s.bandwidth_hz_max:.0f}] | "
            f"{s.peak_hz_mean:.0f} [{s.peak_hz_min:.0f}–{s.peak_hz_max:.0f}] | "
            f"{100 * s.energy_low_mean:.1f} "
            f"[{100 * s.energy_low_min:.1f}–{100 * s.energy_low_max:.1f}] | "
            f"{100 * s.energy_mid_mean:.1f} "
            f"[{100 * s.energy_mid_min:.1f}–{100 * s.energy_mid_max:.1f}] | "
            f"{100 * s.energy_high_mean:.1f} "
            f"[{100 * s.energy_high_min:.1f}–{100 * s.energy_high_max:.1f}] |"
        )
    lines.append("")
    lines.append(
        "Low = 30–120 Hz, mid = 200–2000 Hz, high = 5–11.025 kHz. "
        "Values are mean [min–max] over one-shot attacks (same STFT as the mel pipeline)."
    )
    return "\n".join(lines)


def write_report(
    summaries: Sequence[ClassSpectrumSummary],
    hits: Sequence[HitSpectrum],
    output_json: str | Path,
    output_md: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Write JSON (and optional markdown) report to disk."""
    payload = report_to_dict(summaries, hits, **kwargs)
    json_path = Path(output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Wrote class spectra JSON to %s", json_path)
    if output_md is not None:
        md_path = Path(output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(report_to_markdown(summaries) + "\n", encoding="utf-8")
        LOGGER.info("Wrote class spectra markdown to %s", md_path)
    return payload
