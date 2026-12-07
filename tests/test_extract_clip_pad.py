"""Padding short clips with quiet noise instead of digital zeros."""

from __future__ import annotations

import numpy as np

from drum_transcription.training.single_hit import (
    CLIP_SECONDS,
    PAD_NOISE_DB,
    extract_clip,
    pad_audio,
)


def test_pad_audio_noise_has_no_long_zero_run() -> None:
    audio = np.ones(100, dtype=np.float32)
    rng = np.random.default_rng(0)
    out = pad_audio(audio, right=200, mode="noise", noise_db=PAD_NOISE_DB, rng=rng)
    assert out.shape == (300,)
    tail = out[100:]
    assert float(np.mean(tail == 0)) < 0.01
    # Amplitude near 10^(db/20).
    assert 1e-4 < float(np.std(tail)) < 1e-2


def test_pad_audio_zeros_ablation() -> None:
    audio = np.ones(10, dtype=np.float32)
    out = pad_audio(audio, left=5, right=5, mode="zeros")
    assert out.shape == (20,)
    assert np.all(out[:5] == 0)
    assert np.all(out[-5:] == 0)


def test_extract_clip_short_file_noise_pad_length() -> None:
    sr = 22_050
    # ~0.10 s of signal — shorter than CLIP_SECONDS.
    mono = np.random.default_rng(1).normal(0, 0.2, size=int(0.10 * sr)).astype(np.float32)
    onset = 0.02
    clip = extract_clip(mono, sr, onset, pad_mode="noise", rng=np.random.default_rng(2))
    expected = int(round(CLIP_SECONDS * sr))
    assert clip.shape == (expected,)
    # Trailing region should not be pure digital silence.
    assert float(np.mean(np.abs(clip[-1000:]) < 1e-8)) < 0.5


def test_extract_clip_zeros_pad_has_trailing_silence() -> None:
    sr = 22_050
    mono = np.random.default_rng(1).normal(0, 0.2, size=int(0.10 * sr)).astype(np.float32)
    onset = 0.02
    clip = extract_clip(mono, sr, onset, pad_mode="zeros")
    expected = int(round(CLIP_SECONDS * sr))
    assert clip.shape == (expected,)
    assert float(np.mean(clip[-500:] == 0)) > 0.9
