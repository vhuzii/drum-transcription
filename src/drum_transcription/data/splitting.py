"""Train / validation / test splits by recording_id (no leakage)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drum_transcription.constants import (
    TEST_SPLIT_RATIO,
    TRAIN_SPLIT_RATIO,
    VAL_SPLIT_RATIO,
)

LOGGER = logging.getLogger(__name__)


def split_by_recording_id(
    frame: pd.DataFrame,
    *,
    recording_col: str = "recording_id",
    seed: int = 42,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
) -> pd.DataFrame:
    """Assign each unique ``recording_id`` to train, validation or test.

    Fragments from the same recording never appear in more than one split.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if recording_col not in frame.columns:
        raise ValueError(f"Column '{recording_col}' not in frame")

    ids = sorted(frame[recording_col].astype(str).unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)
    # Remainder goes to test so counts always sum to n.
    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train : n_train + n_val])

    def _split_name(recording_id: str) -> str:
        if recording_id in train_ids:
            return "train"
        if recording_id in val_ids:
            return "validation"
        return "test"

    out = frame.copy()
    out["split"] = out[recording_col].astype(str).map(_split_name)
    _log_split_counts(out)
    return out


def write_split_csvs(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    split_col: str = "split",
) -> dict[str, Path]:
    """Write train.csv / validation.csv / test.csv under ``output_dir``."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in ("train", "validation", "test"):
        subset = frame[frame[split_col] == name]
        path = root / f"{name}.csv"
        subset.to_csv(path, index=False)
        paths[name] = path
        LOGGER.info("Wrote %s (%s rows)", path, len(subset))
    return paths


def assert_no_recording_leakage(
    train: Sequence[str],
    val: Sequence[str],
    test: Sequence[str],
) -> None:
    """Raise if any recording_id appears in more than one split."""
    sets = (set(train), set(val), set(test))
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("recording_id leakage between splits")


def _log_split_counts(frame: pd.DataFrame) -> None:
    counts = frame["split"].value_counts().to_dict()
    LOGGER.info("Split sizes (rows): %s", counts)
