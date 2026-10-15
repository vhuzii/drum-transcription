"""Audio loading: mono conversion, resampling and amplitude normalisation."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio

from drum_transcription.constants import DEFAULT_SAMPLE_RATE

LOGGER = logging.getLogger(__name__)


def load_audio(
    path: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mono: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, int]:
    """Load an audio file, optionally convert to mono and resample.

    PCM WAV is decoded with the stdlib ``wave`` module. Other containers
    (M4A/AAC/MP3/…, including mislabelled ``.wav``) are decoded via
    ``afconvert`` (macOS) or ``ffmpeg`` when available.

    Returns:
        ``(waveform, sample_rate)`` where waveform has shape ``[1, n_samples]``
        when ``mono=True``.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    array, orig_sr = _read_audio_array(audio_path)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    elif mono and array.shape[0] > 1:
        array = array.mean(axis=0, keepdims=True)
    elif mono:
        array = array[:1]

    waveform = torch.from_numpy(np.ascontiguousarray(array))
    if orig_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_sr, sample_rate)
    if normalize:
        waveform = normalize_peak(waveform)
    LOGGER.debug("Loaded %s → shape=%s sr=%s", audio_path, tuple(waveform.shape), sample_rate)
    return waveform, sample_rate


def normalize_peak(waveform: torch.Tensor, peak: float = 0.95) -> torch.Tensor:
    """Peak-normalise without clipping (scale so max abs equals ``peak``)."""
    max_abs = waveform.abs().max().clamp_min(1e-8)
    return waveform / max_abs * peak


def waveform_to_numpy(waveform: torch.Tensor) -> np.ndarray:
    """Return mono float32 numpy array shaped ``[n_samples]``."""
    if waveform.ndim == 2:
        mono = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
    else:
        mono = waveform
    return mono.detach().cpu().numpy().astype(np.float32)


def _read_audio_array(path: Path) -> tuple[np.ndarray, int]:
    """Return float32 ``[channels, samples]`` and sample rate for any supported file."""
    if _looks_like_riff_wav(path):
        try:
            return _read_wav(path)
        except wave.Error as exc:
            LOGGER.warning(
                "RIFF header looked like WAV but decode failed (%s); trying converter",
                exc,
            )
    else:
        LOGGER.info(
            "%s is not a PCM WAV container — decoding via system converter (afconvert/ffmpeg)",
            path.name,
        )
    return _read_via_external_converter(path)


def _looks_like_riff_wav(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(12)
    return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM WAV as float32 array ``[channels, samples]`` and sample rate."""
    with wave.open(str(path), "rb") as handle:
        n_channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        n_frames = handle.getnframes()
        width = handle.getsampwidth()
        raw = handle.readframes(n_frames)

    if width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {width} in {path}")

    data = data.reshape(-1, n_channels).T if n_channels > 1 else data.reshape(1, -1)
    return data, sample_rate


def _read_via_external_converter(path: Path) -> tuple[np.ndarray, int]:
    """Decode non-WAV audio by converting to a temporary PCM WAV."""
    afconvert = shutil.which("afconvert")
    ffmpeg = shutil.which("ffmpeg")
    if afconvert is None and ffmpeg is None:
        raise ValueError(
            f"Cannot decode '{path.name}': not a PCM WAV, and neither afconvert "
            "(macOS) nor ffmpeg is installed. Export the file as WAV (PCM) or install ffmpeg."
        )

    # afconvert detects format from the extension; mislabelled .wav (actually M4A)
    # needs a temporary name with the right suffix.
    suffix = _guess_container_suffix(path)
    with tempfile.TemporaryDirectory(prefix="drum_audio_") as tmp:
        tmp_dir = Path(tmp)
        source = path
        if suffix and path.suffix.lower() != suffix:
            source = tmp_dir / f"source{suffix}"
            source.write_bytes(path.read_bytes())
        pcm_path = tmp_dir / "decoded.wav"
        if afconvert is not None:
            _run_afconvert(afconvert, source, pcm_path)
        else:
            _run_ffmpeg(ffmpeg, source, pcm_path)
        return _read_wav(pcm_path)


def _guess_container_suffix(path: Path) -> str | None:
    with path.open("rb") as handle:
        header = handle.read(16)
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return ".m4a"
    if header[:3] == b"ID3" or (len(header) >= 2 and header[:2] == b"\xff\xfb"):
        return ".mp3"
    if header[:4] == b"OggS":
        return ".ogg"
    if header[:4] == b"fLaC":
        return ".flac"
    # Keep original extension if we cannot sniff (converter may still work).
    return path.suffix.lower() or None


def _run_afconvert(binary: str, source: Path, dest: Path) -> None:
    cmd = [binary, "-f", "WAVE", "-d", "LEI16", str(source), str(dest)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dest.is_file():
        raise ValueError(
            f"afconvert failed for '{source.name}': "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def _run_ffmpeg(binary: str, source: Path, dest: Path) -> None:
    cmd = [
        binary,
        "-y",
        "-i",
        str(source),
        "-acodec",
        "pcm_s16le",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dest.is_file():
        raise ValueError(
            f"ffmpeg failed for '{source.name}': {result.stderr.strip() or result.stdout.strip()}"
        )
