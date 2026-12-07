"""Lightweight training-time augmentations on waveforms.

Used to shrink the domain gap between clean kit/synthetic takes and live mics
(EQ tilt, mild noise, gain, simple early-reflection smear).
"""

from __future__ import annotations

import numpy as np
import torch


def add_gaussian_noise(
    waveform: torch.Tensor,
    *,
    std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Add small Gaussian noise to a waveform tensor."""
    rng = rng or np.random.default_rng()
    noise = torch.as_tensor(
        rng.normal(0.0, std, size=tuple(waveform.shape)),
        dtype=waveform.dtype,
        device=waveform.device,
    )
    return waveform + noise


def random_gain(
    waveform: torch.Tensor,
    *,
    low: float = 0.7,
    high: float = 1.1,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply a random gain factor."""
    rng = rng or np.random.default_rng()
    gain = float(rng.uniform(low, high))
    return waveform * gain


def random_eq_tilt(
    waveform: torch.Tensor,
    *,
    max_db: float = 4.0,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply a gentle linear spectral tilt in the FFT domain (±``max_db`` at Nyquist)."""
    rng = rng or np.random.default_rng()
    tilt_db = float(rng.uniform(-max_db, max_db))
    if abs(tilt_db) < 1e-3:
        return waveform
    flat = waveform.reshape(-1)
    spectrum = torch.fft.rfft(flat)
    n = spectrum.shape[-1]
    # Gain goes from 1 at DC to 10^(tilt_db/20) at Nyquist.
    ramp = torch.linspace(0.0, 1.0, n, device=waveform.device, dtype=waveform.dtype)
    gain = torch.pow(
        torch.tensor(10.0, device=waveform.device, dtype=waveform.dtype),
        (tilt_db / 20.0) * ramp,
    )
    filtered = torch.fft.irfft(spectrum * gain, n=flat.numel())
    return filtered.reshape(waveform.shape)


def random_room_smear(
    waveform: torch.Tensor,
    *,
    max_delay_ms: float = 25.0,
    sample_rate: int = 22050,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Mix in 1–2 attenuated delayed copies (cheap early-reflection stand-in)."""
    rng = rng or np.random.default_rng()
    n_echoes = int(rng.integers(1, 3))
    out = waveform.clone()
    flat = waveform.reshape(-1)
    for _ in range(n_echoes):
        delay = int(rng.uniform(0.003, max_delay_ms / 1000.0) * sample_rate)
        if delay <= 0 or delay >= flat.numel():
            continue
        gain = float(rng.uniform(0.08, 0.28))
        echo = torch.zeros_like(flat)
        echo[delay:] = flat[:-delay] * gain
        out = out + echo.reshape(waveform.shape)
    peak = out.abs().max().clamp_min(1e-6)
    return out / peak * waveform.abs().max().clamp_min(1e-6)


def augment_waveform(
    waveform: torch.Tensor,
    *,
    sample_rate: int = 22050,
    probability: float = 0.8,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply a random subset of domain-gap augmentations.

    Each transform is applied independently with probability ``probability``
    (except the whole call is a no-op when ``probability <= 0``).
    """
    if probability <= 0:
        return waveform
    rng = rng or np.random.default_rng()
    out = waveform
    if rng.random() < probability:
        out = random_gain(out, rng=rng)
    if rng.random() < probability:
        out = add_gaussian_noise(out, std=float(rng.uniform(0.001, 0.01)), rng=rng)
    if rng.random() < probability:
        out = random_eq_tilt(out, rng=rng)
    if rng.random() < probability * 0.5:
        out = random_room_smear(out, sample_rate=sample_rate, rng=rng)
    return out
