"""Synthetic drum one-shots and multi-label phrase generation."""

from __future__ import annotations

import logging
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drum_transcription.constants import (
    DEFAULT_BPM,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_VELOCITY,
    DRUM_CLASSES,
    MVP_DRUM_CLASSES,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.data.manifests import build_phrase_manifest, save_manifest
from drum_transcription.data.splitting import split_by_recording_id, write_split_csvs
from drum_transcription.inference.quantization import seconds_per_sixteenth
from drum_transcription.midi.exporter import export_midi

LOGGER = logging.getLogger(__name__)

GROOVE_PROB = 0.6
JITTER_SECONDS = 0.01


def synthesize_one_shot(
    instrument: str,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    duration: float = 0.35,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a short procedural drum hit (no external samples required)."""
    if instrument not in DRUM_CLASSES:
        raise ValueError(f"Unknown instrument '{instrument}'")
    rng = rng or np.random.default_rng(0)
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    env = np.exp(-t * _decay_rate(instrument))

    if instrument == "kick":
        freq = 55.0 + float(rng.uniform(-3, 3))
        tone = np.sin(2 * np.pi * freq * t * np.exp(-t * 8))
        click = rng.normal(0, 0.15, size=n) * np.exp(-t * 80)
        audio = 0.9 * tone * env + 0.25 * click
    elif instrument == "snare":
        tone = np.sin(2 * np.pi * 180 * t) * np.exp(-t * 25)
        noise = rng.normal(0, 1.0, size=n) * np.exp(-t * 18)
        audio = (0.35 * tone + 0.65 * noise) * env
    elif instrument.startswith("hihat"):
        noise = rng.normal(0, 1.0, size=n)
        # Crude high-pass: difference of samples.
        bright = np.diff(noise, prepend=noise[0])
        rate = 40.0 if instrument == "hihat_closed" else 12.0
        audio = bright * np.exp(-t * rate) * 0.35
    elif instrument == "tom":
        freq = 120.0 + float(rng.uniform(-10, 10))
        audio = np.sin(2 * np.pi * freq * t) * env * 0.8
    elif instrument == "crash":
        noise = rng.normal(0, 1.0, size=n)
        audio = noise * np.exp(-t * 4) * 0.25
    else:  # ride
        tone = np.sin(2 * np.pi * 500 * t)
        noise = rng.normal(0, 0.4, size=n)
        audio = (0.4 * tone + 0.6 * noise) * np.exp(-t * 6) * 0.3

    peak = np.max(np.abs(audio)) + 1e-8
    return (audio / peak * 0.9).astype(np.float32)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write mono float audio as 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return out


def ensure_procedural_one_shots(
    root: str | Path,
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    n_per_class: int = 4,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 42,
) -> Path:
    """Create procedural one-shots under ``data/raw/one_shots`` if missing."""
    base = Path(root)
    rng = np.random.default_rng(seed)
    for class_name in classes:
        class_dir = base / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        existing = list(class_dir.glob("*.wav"))
        need = max(0, n_per_class - len(existing))
        for index in range(need):
            audio = synthesize_one_shot(class_name, sample_rate=sample_rate, rng=rng)
            write_wav(class_dir / f"{class_name}_proc_{index:02d}.wav", audio, sample_rate)
    LOGGER.info("Ensured procedural one-shots under %s", base)
    return base


def load_one_shot_bank(
    root: str | Path,
    *,
    classes: Sequence[str],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, list[np.ndarray]]:
    """Load WAV one-shots grouped by class (via stdlib wave)."""
    bank: dict[str, list[np.ndarray]] = {name: [] for name in classes}
    base = Path(root)
    for class_name in classes:
        class_dir = base / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.glob("*.wav")):
            audio, sr = read_wav_mono(path)
            if sr != sample_rate:
                audio = _resample_linear(audio, sr, sample_rate)
            bank[class_name].append(audio.astype(np.float32))
    return bank


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 in [-1, 1]."""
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
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate


def generate_random_pattern(
    *,
    n_steps: int = 16,
    bpm: float = DEFAULT_BPM,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    density: float = 0.35,
    multi_label_prob: float = 0.4,
    groove_prob: float = GROOVE_PROB,
    jitter_seconds: float = JITTER_SECONDS,
    rng: np.random.Generator | None = None,
) -> list[DrumEvent]:
    """Sample a 1/16 drum pattern and return onset events.

    With probability ``groove_prob`` the phrase follows a groove template: kick
    on beats 1 and 3, snare on 2 and 4, hi-hat in quarters or eighths, with
    dropouts and occasional extra hits. Otherwise each step is active with
    probability ``density`` and holds one random class, plus every other class
    with probability ``multi_label_prob``. No class is forced onto another, so
    snare-only and hi-hat-only steps are common. Every onset gets its own
    timing jitter of up to ``±jitter_seconds``.
    """
    rng = rng or np.random.default_rng()
    step = seconds_per_sixteenth(bpm)
    if rng.random() < groove_prob:
        steps = _groove_steps(n_steps, classes, rng)
    else:
        steps = _random_steps(n_steps, classes, density, multi_label_prob, rng)
    events: list[DrumEvent] = []
    for grid_index in sorted(steps):
        for name in classes:
            if name not in steps[grid_index]:
                continue
            jitter = float(rng.uniform(-jitter_seconds, jitter_seconds))
            timestamp = max(0.0, grid_index * step + jitter)
            events.append(DrumEvent(name, timestamp, DEFAULT_VELOCITY))
    events.sort(key=lambda e: (e.timestamp, e.instrument))
    return events


def _groove_steps(
    n_steps: int,
    classes: Sequence[str],
    rng: np.random.Generator,
) -> dict[int, set[str]]:
    """Active classes per 1/16 step for a backbeat groove (positions within a bar)."""
    hihat_period = int(rng.choice([2, 4]))
    play_hihat = rng.random() < 0.9
    steps: dict[int, set[str]] = {}
    for grid_index in range(n_steps):
        position = grid_index % 16
        for name in classes:
            if name == "kick":
                prob = 0.9 if position in (0, 8) else 0.15 if position in (6, 10, 14) else 0.03
            elif name == "snare":
                prob = 0.9 if position in (4, 12) else 0.04
            elif name == "hihat_closed":
                on_pulse = grid_index % hihat_period == 0
                prob = (0.92 if on_pulse else 0.03) if play_hihat else 0.0
            else:
                prob = 0.03
            if rng.random() < prob:
                steps.setdefault(grid_index, set()).add(name)
    return steps


def _random_steps(
    n_steps: int,
    classes: Sequence[str],
    density: float,
    multi_label_prob: float,
    rng: np.random.Generator,
) -> dict[int, set[str]]:
    """Active classes per 1/16 step, each class independent of the others."""
    steps: dict[int, set[str]] = {}
    for grid_index in range(n_steps):
        if rng.random() > density:
            continue
        primary = classes[int(rng.integers(0, len(classes)))]
        active = {primary}
        for name in classes:
            if name != primary and rng.random() < multi_label_prob:
                active.add(name)
        steps[grid_index] = active
    return steps


def render_pattern(
    events: Sequence[DrumEvent],
    bank: dict[str, list[np.ndarray]],
    *,
    bpm: float,
    duration_seconds: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    noise_std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix one-shots at event times into a mono buffer."""
    rng = rng or np.random.default_rng()
    n = round(duration_seconds * sample_rate)
    mix = np.zeros(n, dtype=np.float32)
    for event in events:
        samples = bank.get(event.instrument) or []
        if not samples:
            hit = synthesize_one_shot(event.instrument, sample_rate=sample_rate, rng=rng)
        else:
            hit = samples[int(rng.integers(0, len(samples)))].copy()
        gain = float(rng.uniform(0.6, 1.0))
        hit = hit * gain
        start = round(event.timestamp * sample_rate)
        if start >= n:
            continue
        end = min(n, start + len(hit))
        mix[start:end] += hit[: end - start]
    if noise_std > 0:
        mix += rng.normal(0, noise_std, size=n).astype(np.float32)
    peak = np.max(np.abs(mix)) + 1e-8
    return (mix / peak * 0.95).astype(np.float32)


def generate_synthetic_dataset(
    output_dir: str | Path,
    *,
    n_phrases: int = 60,
    bars: int = 2,
    bpm: float = DEFAULT_BPM,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    one_shots_root: str | Path = "data/raw/one_shots",
    seed: int = 42,
    write_splits: bool = True,
    manifest_path: str | Path | None = None,
    splits_dir: str | Path = "data/splits",
    ensure_procedural: bool = True,
    bank: dict[str, list[np.ndarray]] | None = None,
    source_label: str = "synthetic",
    recording_prefix: str = "synth",
) -> pd.DataFrame:
    """Generate synthetic phrases with audio, MIDI, manifest and optional splits.

    ``bank`` may contain one-shots of **different lengths** per hit; mixing uses
    each sample's native duration. If ``bank`` is omitted, samples are loaded from
    ``one_shots_root`` (optionally filled with procedural WAVs when missing).
    """
    out = Path(output_dir)
    audio_dir = out / "audio"
    midi_dir = out / "midi"
    audio_dir.mkdir(parents=True, exist_ok=True)
    midi_dir.mkdir(parents=True, exist_ok=True)

    if bank is None:
        if ensure_procedural:
            ensure_procedural_one_shots(one_shots_root, classes=classes, seed=seed)
        bank = load_one_shot_bank(one_shots_root, classes=classes, sample_rate=sample_rate)

    rng = np.random.default_rng(seed)
    n_steps = bars * 16
    duration = n_steps * seconds_per_sixteenth(bpm)
    rows: list[dict[str, object]] = []

    for index in range(n_phrases):
        recording_id = f"{recording_prefix}_{index:04d}"
        events = generate_random_pattern(
            n_steps=n_steps,
            bpm=bpm,
            classes=classes,
            rng=rng,
        )
        audio = render_pattern(
            events,
            bank,
            bpm=bpm,
            duration_seconds=duration,
            sample_rate=sample_rate,
            rng=rng,
        )
        audio_path = audio_dir / f"{recording_id}.wav"
        midi_path = midi_dir / f"{recording_id}.mid"
        write_wav(audio_path, audio, sample_rate)
        export_midi(events, midi_path, bpm)
        rows.append(
            {
                "audio_path": str(audio_path.as_posix()),
                "midi_path": str(midi_path.as_posix()),
                "bpm": bpm,
                "duration": duration,
                "source": source_label,
                "recording_id": recording_id,
                "split": "",
            }
        )

    frame = build_phrase_manifest(rows)
    frame = split_by_recording_id(frame, seed=seed)
    if manifest_path:
        out_manifest = Path(manifest_path)
    else:
        out_manifest = Path("data/manifests") / "synthetic_phrases.csv"
    save_manifest(frame, out_manifest)
    if write_splits:
        write_split_csvs(frame, splits_dir)
    LOGGER.info("Generated %s synthetic phrases under %s", n_phrases, out)
    return frame


def _decay_rate(instrument: str) -> float:
    rates = {
        "kick": 12.0,
        "snare": 16.0,
        "hihat_closed": 35.0,
        "hihat_open": 10.0,
        "tom": 10.0,
        "crash": 3.0,
        "ride": 5.0,
    }
    return rates.get(instrument, 15.0)


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    duration = len(audio) / orig_sr
    n_target = round(duration * target_sr)
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_target, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)
