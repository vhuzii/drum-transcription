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

# Trailing silence: last activity is the last frame above this fraction of the
# file peak (≈ -34 dB). A small pad keeps the final hit's decay.
TRAILING_PEAK_FRACTION = 0.02
TRAILING_FRAME_SECONDS = 0.02
TRAILING_PAD_SECONDS = 0.15
TRAILING_MIN_DURATION_SECONDS = 0.25


def load_audio(
    path: str | Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mono: bool = True,
    normalize: bool = True,
    trim_trailing_silence: bool = True,
) -> tuple[torch.Tensor, int]:
    """Load an audio file, optionally convert to mono and resample.

    PCM WAV is decoded with the stdlib ``wave`` module. Other containers
    (M4A/AAC/MP3/…, including mislabelled ``.wav``) are decoded via
    ``afconvert`` (macOS) or ``ffmpeg`` when available.

    By default the near-silent **tail** is removed (see
    ``trim_trailing_silence_waveform``). Leading silence is kept so absolute
    timestamps / grid offsets stay aligned with MIDI labels.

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
    if trim_trailing_silence:
        waveform, removed = trim_trailing_silence_waveform(waveform, sample_rate)
        if removed > 0.05:
            LOGGER.info(
                "Trimmed %.2f s of trailing silence from %s",
                removed,
                audio_path.name,
            )
    if normalize:
        waveform = normalize_peak(waveform)
    LOGGER.debug("Loaded %s → shape=%s sr=%s", audio_path, tuple(waveform.shape), sample_rate)
    return waveform, sample_rate


def normalize_peak(waveform: torch.Tensor, peak: float = 0.95) -> torch.Tensor:
    """Peak-normalise without clipping (scale so max abs equals ``peak``)."""
    max_abs = waveform.abs().max().clamp_min(1e-8)
    return waveform / max_abs * peak


def trim_trailing_silence_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    peak_fraction: float = TRAILING_PEAK_FRACTION,
    frame_seconds: float = TRAILING_FRAME_SECONDS,
    pad_seconds: float = TRAILING_PAD_SECONDS,
    min_duration_seconds: float = TRAILING_MIN_DURATION_SECONDS,
) -> tuple[torch.Tensor, float]:
    """Cut near-silent audio after the last audible activity.

    Uses a short max-abs envelope. A frame is "active" if its peak is at least
    ``peak_fraction`` of the file peak *and* above a noise floor estimated as
    the 10th percentile of the envelope (so quiet room hiss is ignored). Only
    the **tail** is trimmed — the start of the file is unchanged.

    Returns:
        ``(trimmed_waveform, removed_seconds)``.
    """
    if waveform.numel() == 0 or sample_rate <= 0:
        return waveform, 0.0

    if waveform.ndim == 1:
        mono = waveform
        channels_first = False
    else:
        mono = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
        channels_first = True

    n_samples = int(mono.shape[-1])
    frame = max(1, round(frame_seconds * sample_rate))
    n_frames = n_samples // frame
    if n_frames < 2:
        return waveform, 0.0

    samples = mono[: n_frames * frame].abs().reshape(n_frames, frame)
    envelope = samples.max(dim=1).values
    peak = float(envelope.max().item())
    if peak <= 1e-8:
        return waveform, 0.0

    noise = float(torch.quantile(envelope, 0.1).item())
    threshold = max(peak * peak_fraction, noise * 3.0, 1e-5)
    active = envelope >= threshold
    if not bool(active.any()):
        return waveform, 0.0

    last_active = int(torch.nonzero(active, as_tuple=False)[-1].item())
    end = min(n_samples, (last_active + 1) * frame + round(pad_seconds * sample_rate))
    min_end = min(n_samples, round(min_duration_seconds * sample_rate))
    end = max(end, min_end)
    if end >= n_samples:
        return waveform, 0.0

    removed = (n_samples - end) / float(sample_rate)
    trimmed = waveform[:, :end] if channels_first else waveform[:end]
    return trimmed.contiguous(), removed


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
        except (wave.Error, ValueError) as exc:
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
    elif width == 3:
        # Packed 24-bit little-endian PCM → sign-extended int32 → float32.
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        data = ints.astype(np.float32) / 8388608.0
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
