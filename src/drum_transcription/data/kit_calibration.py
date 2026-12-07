"""Personal drum-kit calibration via one-shots → auto-mixed phrases → fine-tune.

Users drop variable-length WAVs into ``data/raw/my_kit/<class>/``. Missing classes
(or an empty kit) are filled with in-memory procedural hits so training always
works without requiring personal recordings.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drum_transcription.constants import DEFAULT_SAMPLE_RATE, MVP_DRUM_CLASSES
from drum_transcription.data.synthetic import (
    generate_synthetic_dataset,
    load_one_shot_bank,
    synthesize_one_shot,
)
from drum_transcription.training.checkpointing import save_json

LOGGER = logging.getLogger(__name__)

DEFAULT_KIT_ROOT = Path("data/raw/my_kit")
DEFAULT_CALIBRATION_OUTPUT = Path("data/processed/kit_calibrated")
DEFAULT_CALIBRATION_SPLITS = Path("data/splits/kit_calibrated")
DEFAULT_CALIBRATION_MANIFEST = Path("data/manifests/kit_calibrated_phrases.csv")

# The attack is the first sample above this fraction of the file's peak.
ATTACK_PEAK_FRACTION = 0.1
# Keep a little audio before the attack so the transient is not clipped.
ATTACK_PRE_ROLL_SECONDS = 0.005
# The tail ends at the last sample above this fraction of the peak (-40 dB).
TAIL_PEAK_FRACTION = 0.01
TAIL_FADE_SECONDS = 0.005


def trim_one_shot(
    audio: np.ndarray,
    sample_rate: int,
    *,
    attack_fraction: float = ATTACK_PEAK_FRACTION,
    pre_roll_seconds: float = ATTACK_PRE_ROLL_SECONDS,
    tail_fraction: float = TAIL_PEAK_FRACTION,
) -> tuple[np.ndarray, float]:
    """Cut leading silence and the near-silent tail from a one-shot.

    Phrase labels sit at the moment a one-shot is *placed*, so any silence before
    the attack shifts the audio against its label (here: 0.2-0.35 s for hand-recorded
    hits), and the model then learns to fire before the sound. Trimming makes the
    start of the array coincide with the attack.

    Returns:
        ``(trimmed_audio, removed_leading_seconds)``. Silent or empty input is
        returned unchanged with ``0.0``.
    """
    magnitude = np.abs(audio)
    if magnitude.size == 0:
        return audio, 0.0
    peak = float(magnitude.max())
    if peak <= 0.0:
        return audio, 0.0
    attack = int(np.argmax(magnitude >= attack_fraction * peak))
    start = max(0, attack - round(pre_roll_seconds * sample_rate))
    above_tail = np.flatnonzero(magnitude >= tail_fraction * peak)
    end = int(above_tail[-1]) + 1 if above_tail.size else magnitude.size
    trimmed = audio[start:end].astype(np.float32, copy=True)
    fade = min(round(TAIL_FADE_SECONDS * sample_rate), trimmed.size)
    if fade > 1:
        trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return trimmed, start / float(sample_rate)


@dataclass
class KitClassStatus:
    """Per-class inventory of user one-shots."""

    class_name: str
    n_user_wavs: int
    paths: list[str] = field(default_factory=list)
    source: str = "procedural"  # "user" | "procedural" | "mixed" (unused)
    mean_trimmed_lead_ms: float = 0.0


@dataclass
class KitBankReport:
    """Summary written next to generated calibration data."""

    kit_root: str
    classes: list[str]
    has_any_user_samples: bool
    per_class: list[KitClassStatus]
    n_phrases: int
    used_personal_kit: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_user_one_shots(
    kit_root: str | Path,
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
) -> dict[str, list[Path]]:
    """Return sorted WAV paths per class under ``kit_root/<class>/``."""
    root = Path(kit_root)
    found: dict[str, list[Path]] = {}
    for class_name in classes:
        class_dir = root / class_name
        if not class_dir.is_dir():
            found[class_name] = []
            continue
        found[class_name] = sorted(class_dir.glob("*.wav"))
    return found


def inspect_kit(
    kit_root: str | Path = DEFAULT_KIT_ROOT,
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
) -> KitBankReport:
    """Inspect the personal kit folder without loading audio."""
    root = Path(kit_root)
    found = list_user_one_shots(root, classes=classes)
    per_class: list[KitClassStatus] = []
    has_any = False
    for class_name in classes:
        paths = found.get(class_name, [])
        has_any = has_any or bool(paths)
        per_class.append(
            KitClassStatus(
                class_name=class_name,
                n_user_wavs=len(paths),
                paths=[str(p.as_posix()) for p in paths],
                source="user" if paths else "procedural",
            )
        )
    notes = [
        "WAV lengths may differ between files; longer hits simply ring longer in the mix.",
        "Simultaneous hits are created automatically when mixing phrases — no need to "
        "record stacked hits unless you want real microphone bleed.",
    ]
    if not has_any:
        notes.append("No personal WAVs found — phrases will use procedural one-shots only.")
    else:
        missing = [c.class_name for c in per_class if c.n_user_wavs == 0]
        if missing:
            notes.append(
                "Missing personal samples for: "
                + ", ".join(missing)
                + " — those classes use procedural fallback."
            )
    return KitBankReport(
        kit_root=str(root.as_posix()),
        classes=list(classes),
        has_any_user_samples=has_any,
        per_class=per_class,
        n_phrases=0,
        used_personal_kit=has_any,
        notes=notes,
    )


def build_calibration_bank(
    kit_root: str | Path = DEFAULT_KIT_ROOT,
    *,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 42,
    procedural_per_missing_class: int = 4,
    trim_silence: bool = True,
) -> tuple[dict[str, list[np.ndarray]], KitBankReport]:
    """Load user one-shots; synthesize in-memory hits for any missing class.

    Does **not** write procedural WAVs into ``kit_root`` (keeps the folder clean).
    Sample lengths are unrestricted, but with ``trim_silence`` (default) the leading
    silence before the attack and the near-silent tail are removed in memory
    (``trim_one_shot``) so that phrase labels line up with the attack.
    """
    report = inspect_kit(kit_root, classes=classes)
    root = Path(kit_root)
    bank = load_one_shot_bank(root, classes=classes, sample_rate=sample_rate)
    rng = np.random.default_rng(seed)

    for status in report.per_class:
        name = status.class_name
        if bank.get(name):
            status.source = "user"
            if trim_silence:
                leads: list[float] = []
                trimmed_hits: list[np.ndarray] = []
                for hit in bank[name]:
                    trimmed, lead = trim_one_shot(hit, sample_rate)
                    trimmed_hits.append(trimmed)
                    leads.append(lead)
                bank[name] = trimmed_hits
                status.mean_trimmed_lead_ms = float(np.mean(leads)) * 1000.0
                report.notes.append(
                    f"{name}: trimmed {status.mean_trimmed_lead_ms:.0f} ms of leading "
                    f"silence on average ({len(leads)} file(s))."
                )
            continue
        status.source = "procedural"
        bank[name] = [
            synthesize_one_shot(name, sample_rate=sample_rate, rng=rng)
            for _ in range(procedural_per_missing_class)
        ]
        LOGGER.info(
            "Class '%s': no user WAVs under %s — using %s procedural hits",
            name,
            root / name,
            procedural_per_missing_class,
        )

    report.used_personal_kit = report.has_any_user_samples
    return bank, report


def prepare_calibration_dataset(
    *,
    kit_root: str | Path = DEFAULT_KIT_ROOT,
    output_dir: str | Path = DEFAULT_CALIBRATION_OUTPUT,
    splits_dir: str | Path = DEFAULT_CALIBRATION_SPLITS,
    manifest_path: str | Path = DEFAULT_CALIBRATION_MANIFEST,
    n_phrases: int = 100,
    bars: int = 2,
    bpm: float = 120.0,
    seed: int = 42,
    classes: Sequence[str] = MVP_DRUM_CLASSES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    trim_silence: bool = True,
) -> tuple[pd.DataFrame, KitBankReport]:
    """Build mixed bank, generate auto-mixed phrases, write splits + report JSON."""
    bank, report = build_calibration_bank(
        kit_root,
        classes=classes,
        sample_rate=sample_rate,
        seed=seed,
        trim_silence=trim_silence,
    )
    source = "kit_calibrated" if report.has_any_user_samples else "synthetic_procedural"
    prefix = "kit" if report.has_any_user_samples else "proc"
    frame = generate_synthetic_dataset(
        output_dir,
        n_phrases=n_phrases,
        bars=bars,
        bpm=bpm,
        classes=classes,
        sample_rate=sample_rate,
        seed=seed,
        write_splits=True,
        manifest_path=manifest_path,
        splits_dir=splits_dir,
        ensure_procedural=False,
        bank=bank,
        source_label=source,
        recording_prefix=prefix,
    )
    report.n_phrases = len(frame)
    report_path = Path(output_dir) / "kit_bank_report.json"
    save_json(report_path, report.to_dict())
    LOGGER.info(
        "Calibration data ready (%s phrases, personal_kit=%s). Report: %s",
        len(frame),
        report.has_any_user_samples,
        report_path,
    )
    return frame, report
