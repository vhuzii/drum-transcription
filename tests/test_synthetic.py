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
    by_time: dict[int, set[str]] = {}
    for event in events:
        key = round(event.timestamp / 0.125)
        by_time.setdefault(key, set()).add(event.instrument)
    assert any(len(v) >= 2 for v in by_time.values())


def _steps_by_class(seed: int, n_phrases: int = 200, **kwargs: object) -> list[set[str]]:
    """Active classes per 1/16 step over many generated phrases."""
    rng = np.random.default_rng(seed)
    step = 0.125
    steps: list[set[str]] = []
    for _ in range(n_phrases):
        by_index: dict[int, set[str]] = {}
        for event in generate_random_pattern(n_steps=32, bpm=120.0, rng=rng, **kwargs):
            by_index.setdefault(round(event.timestamp / step), set()).add(event.instrument)
        steps.extend(by_index.values())
    return steps


def test_generate_random_pattern_has_snare_and_hihat_without_kick() -> None:
    steps = _steps_by_class(seed=3)
    snare_steps = [s for s in steps if "snare" in s]
    hihat_steps = [s for s in steps if "hihat_closed" in s]
    assert sum("kick" not in s for s in snare_steps) / len(snare_steps) > 0.5
    assert sum(s == {"snare"} for s in steps) > 50
    assert sum(s == {"hihat_closed"} for s in steps) > 50
    assert sum("kick" not in s for s in hihat_steps) / len(hihat_steps) > 0.5
    assert sum("kick" in s for s in steps) / len(steps) < 0.6


def test_groove_template_puts_backbeat_on_two_and_four() -> None:
    steps_by_position: dict[int, int] = {}
    rng = np.random.default_rng(5)
    for _ in range(100):
        for event in generate_random_pattern(n_steps=16, bpm=120.0, groove_prob=1.0, rng=rng):
            if event.instrument == "snare":
                position = round(event.timestamp / 0.125) % 16
                steps_by_position[position] = steps_by_position.get(position, 0) + 1
    backbeat = steps_by_position.get(4, 0) + steps_by_position.get(12, 0)
    assert backbeat / sum(steps_by_position.values()) > 0.7


def test_generate_random_pattern_jitter_is_bounded() -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        for event in generate_random_pattern(n_steps=32, bpm=120.0, rng=rng):
            deviation = event.timestamp - round(event.timestamp / 0.125) * 0.125
            assert abs(deviation) <= 0.01 + 1e-9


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
