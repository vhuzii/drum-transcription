"""Tests for YAML experiment configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from drum_transcription.config import load_config
from drum_transcription.constants import MVP_DRUM_CLASSES

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_load_baseline_cnn_config() -> None:
    config = load_config(CONFIGS / "baseline_cnn.yaml")
    assert config.experiment_name == "baseline_cnn"
    assert config.model.name == "cnn"
    assert config.model.classes == MVP_DRUM_CLASSES
    assert config.audio.sample_rate == 22050
    assert config.audio.n_mels == 128
    assert config.quantization.subdivision == 16
    assert config.inference.velocity == 100
    assert config.inference.default_threshold == 0.5


def test_load_crnn_config() -> None:
    config = load_config(CONFIGS / "crnn.yaml")
    assert config.model.name == "crnn"
    assert config.seed == 42


def test_unknown_class_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  name: cnn\n  classes: [kick, cowbell]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown drum classes"):
        load_config(path)


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")
