"""Synthetic data and split tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.splitting import assert_no_recording_leakage, split_by_recording_id
from drum_transcription.data.synthetic import (
    generate_random_pattern,
    generate_synthetic_dataset,
    synthesize_one_shot,
)


def test_synthesize_one_shot_shapes() -> None:
    for name in MVP_DRUM_CLASSES:
        audio = synthesize_one_shot(name, sample_rate=22050, duration=0.2)
        assert audio.ndim == 1
        assert audio.dtype == np.float32
        assert np.max(np.abs(audio)) <= 1.0 + 1e-5


def test_generate_random_pattern_multilabel() -> None:
    rng = np.random.default_rng(1)
    events = generate_random_pattern(
        n_steps=32,
        bpm=120.0,
        classes=MVP_DRUM_CLASSES,
        density=0.9,
        multi_label_prob=0.9,
        rng=rng,
    )
    by_time: dict[float, set[str]] = {}
    for event in events:
        # Quantize roughly to detect stacks.
        key = round(event.timestamp, 2)
        by_time.setdefault(key, set()).add(event.instrument)
    assert any(len(v) >= 2 for v in by_time.values())


def test_split_by_recording_id_no_leakage() -> None:
    rows = [{"recording_id": f"rec_{i // 3}", "value": i} for i in range(30)]
    frame = pd.DataFrame(rows)
    split = split_by_recording_id(frame, seed=0)
    train = split.loc[split["split"] == "train", "recording_id"]
    val = split.loc[split["split"] == "validation", "recording_id"]
    test = split.loc[split["split"] == "test", "recording_id"]
    assert_no_recording_leakage(train, val, test)


def test_generate_tiny_synthetic_dataset(tmp_path: Path) -> None:
    out = tmp_path / "synth"
    frame = generate_synthetic_dataset(
        out,
        n_phrases=8,
        bars=1,
        bpm=120.0,
        seed=0,
        one_shots_root=tmp_path / "one_shots",
        write_splits=False,
        manifest_path=tmp_path / "manifest.csv",
    )
    assert len(frame) == 8
    assert set(frame["split"]) <= {"train", "validation", "test"}
    assert (out / "audio").is_dir()
    assert list((out / "audio").glob("*.wav"))
