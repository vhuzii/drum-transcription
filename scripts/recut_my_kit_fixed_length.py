#!/usr/bin/env python3
"""Rebuild ``data/raw/my_kit`` as fixed-length clips cut from continuous series.

Short one-shots previously caused digital zero-padding. This script re-cuts each
hit as a full ``CLIP_SECONDS`` window from the long session WAVs so the room
tail is real audio, not synthetic noise or zeros.

Default sources (repo root, other recording session vs ``WavFiles/singles``):
    bass.wav              → kick
    snare.wav             → snare
    closed hi hat.wav     → hihat_closed

Usage:
    .venv/bin/python scripts/recut_my_kit_fixed_length.py
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.training.single_hit import CLIP_SECONDS, export_fixed_length_hits

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "data" / "raw" / "my_kit"
BACKUP = ROOT / "data" / "raw" / "my_kit_short_backup"
SOURCES: dict[str, Path] = {
    "kick": ROOT / "bass.wav",
    "snare": ROOT / "snare.wav",
    "hihat_closed": ROOT / "closed hi hat.wav",
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    missing = [f"{k}: {p}" for k, p in SOURCES.items() if not p.is_file()]
    if missing:
        raise SystemExit("Missing long series WAVs:\n  " + "\n  ".join(missing))

    if KIT.exists() and not BACKUP.exists():
        logging.info("Backing up short one-shots → %s", BACKUP)
        shutil.copytree(KIT, BACKUP)
    elif KIT.exists():
        logging.info("Backup already exists at %s — refreshing kit folders only", BACKUP)

    # Clear class folders we will rebuild (keep optional empty classes).
    for name in MVP_DRUM_CLASSES:
        class_dir = KIT / name
        if class_dir.exists():
            shutil.rmtree(class_dir)
        class_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for name, series in SOURCES.items():
        paths = export_fixed_length_hits(
            series,
            KIT / name,
            class_name=name,
            stem=name,
            clip_seconds=CLIP_SECONDS,
        )
        total += len(paths)
        logging.info("%s: %s clips (%.2fs each) from %s", name, len(paths), CLIP_SECONDS, series.name)

    logging.info(
        "Done. Wrote %s fixed-length clips to %s (clip=%.2fs). Short backup: %s",
        total,
        KIT,
        CLIP_SECONDS,
        BACKUP if BACKUP.exists() else "(none)",
    )


if __name__ == "__main__":
    main()
