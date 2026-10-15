"""CSV manifest builders for one-shots and full drum phrases."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from drum_transcription.constants import DRUM_CLASSES

LOGGER = logging.getLogger(__name__)

ONE_SHOT_COLUMNS = ("path", "class", "source", "recording_id", "license")
PHRASE_COLUMNS = (
    "audio_path",
    "midi_path",
    "bpm",
    "duration",
    "source",
    "recording_id",
    "split",
)


def build_one_shot_manifest(
    one_shots_root: str | Path,
    *,
    source: str = "local",
    license_name: str = "unknown",
    extensions: tuple[str, ...] = (".wav", ".flac", ".aiff", ".aif"),
) -> pd.DataFrame:
    """Scan ``one_shots/<class>/*.wav`` and return a manifest DataFrame."""
    root = Path(one_shots_root)
    rows: list[dict[str, str]] = []
    for class_name in DRUM_CLASSES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in extensions:
                continue
            rows.append(
                {
                    "path": str(path.as_posix()),
                    "class": class_name,
                    "source": source,
                    "recording_id": path.stem,
                    "license": license_name,
                }
            )
    frame = pd.DataFrame(rows, columns=list(ONE_SHOT_COLUMNS))
    LOGGER.info("One-shot manifest: %s files from %s", len(frame), root)
    return frame


def build_phrase_manifest(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a phrase manifest from a list of row dictionaries."""
    frame = pd.DataFrame(rows)
    missing = [col for col in PHRASE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Phrase manifest missing columns: {missing}")
    return frame[list(PHRASE_COLUMNS)]


def save_manifest(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a manifest CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    LOGGER.info("Wrote manifest %s (%s rows)", out, len(frame))
    return out


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a manifest CSV."""
    frame = pd.read_csv(path)
    LOGGER.info("Loaded manifest %s (%s rows)", path, len(frame))
    return frame
