"""Audio loading tests (mono / stereo)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from drum_transcription.audio.features import compute_log_mel, events_to_frame_targets
from drum_transcription.audio.loading import load_audio, trim_trailing_silence_waveform
from drum_transcription.data.labels import DrumEvent
from drum_transcription.data.synthetic import synthesize_one_shot, write_wav


def test_load_mono_wav(tmp_path: Path) -> None:
    audio = synthesize_one_shot("kick", sample_rate=22050)
    path = tmp_path / "mono.wav"
    write_wav(path, audio, 22050)
    waveform, sr = load_audio(path, sample_rate=22050)
    assert sr == 22050
    assert waveform.shape[0] == 1
    assert waveform.shape[1] > 0


def test_trim_trailing_silence_removes_tail_keeps_start() -> None:
    sr = 22050
    hit = synthesize_one_shot("snare", sample_rate=sr)
    silence = np.zeros(sr * 2, dtype=np.float32)  # 2 s of silence
    padded = np.concatenate([np.zeros(int(0.2 * sr), dtype=np.float32), hit, silence])
    waveform = torch.from_numpy(padded).unsqueeze(0)
    trimmed, removed = trim_trailing_silence_waveform(waveform, sr)
    assert removed > 1.5
    # Leading silence must stay (timestamps / grid stay aligned).
    assert trimmed.shape[-1] > hit.shape[0]
    assert float(trimmed[0, : int(0.05 * sr)].abs().max()) < 0.01
    # Tail should no longer be mostly empty for 2 seconds.
    assert trimmed.shape[-1] < padded.shape[0] - sr


def test_load_audio_trims_trailing_by_default(tmp_path: Path) -> None:
    sr = 22050
    hit = synthesize_one_shot("kick", sample_rate=sr)
    audio = np.concatenate([hit, np.zeros(sr, dtype=np.float32)])
    path = tmp_path / "with_tail.wav"
    write_wav(path, audio, sr)
    trimmed, _ = load_audio(path, sample_rate=sr)
    raw, _ = load_audio(path, sample_rate=sr, trim_trailing_silence=False)
    assert trimmed.shape[-1] < raw.shape[-1]
    assert raw.shape[-1] == pytest.approx(audio.shape[0], abs=2)


def test_load_stereo_wav_converts_to_mono(tmp_path: Path) -> None:
    import wave

    n = 2205
    left = (np.sin(np.linspace(0, 20, n)) * 16000).astype(np.int16)
    right = (np.sin(np.linspace(0, 30, n)) * 8000).astype(np.int16)
    interleaved = np.empty(n * 2, dtype=np.int16)
    interleaved[0::2] = left
    interleaved[1::2] = right
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(interleaved.tobytes())

    waveform, sr = load_audio(path, sample_rate=22050, mono=True)
    assert waveform.shape == (1, n) or waveform.shape[0] == 1
    mel = compute_log_mel(waveform, sample_rate=sr)
    assert mel.ndim == 2
    assert mel.shape[0] == 128


def test_load_mislabeled_m4a(tmp_path: Path) -> None:
    """Accept Apple M4A even when the extension is wrongly ``.wav`` (needs afconvert)."""
    import shutil

    if shutil.which("afconvert") is None:
        pytest.skip("afconvert not available")

    src = Path("Барабани.wav")
    if not src.is_file():
        pytest.skip("sample M4A file Барабани.wav not in workspace")
    # Copy under a .wav name to match the user's case.
    fake = tmp_path / "drums.wav"
    fake.write_bytes(src.read_bytes())
    waveform, sr = load_audio(fake, sample_rate=22050)
    assert sr == 22050
    assert waveform.shape[0] == 1
    assert waveform.shape[1] > 1000


def test_events_to_frame_targets_shape() -> None:
    events = [DrumEvent("kick", 0.0), DrumEvent("hihat_closed", 0.0), DrumEvent("snare", 0.5)]
    target = events_to_frame_targets(
        events,
        n_frames=100,
        bpm=120.0,
        class_names=("kick", "snare", "hihat_closed"),
    )
    assert target.shape == (100, 3)
    assert target[0, 0] == 1.0
    assert target[0, 2] == 1.0


def test_events_to_frame_targets_raw_times_keep_off_grid_onsets() -> None:
    sr, hop = 22050, 256
    onset = 0.043  # off the 1/16 grid at 120 BPM
    events = [DrumEvent("hihat_closed", onset)]
    kwargs = dict(n_frames=50, bpm=120.0, class_names=("kick", "snare", "hihat_closed"))
    grid = events_to_frame_targets(events, **kwargs)
    raw = events_to_frame_targets(events, use_raw_times=True, **kwargs)
    assert np.flatnonzero(grid[:, 2]).tolist() == [0]
    assert np.flatnonzero(raw[:, 2]).tolist() == [round(onset * sr / hop)]
