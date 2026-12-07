"""YAML experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from drum_transcription.constants import (
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_NOTE_DURATION_SECONDS,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_THRESHOLD,
    DEFAULT_VELOCITY,
    DRUM_CLASSES,
    MVP_DRUM_CLASSES,
    SIXTEENTH_SUBDIVISION,
)


@dataclass(frozen=True)
class AudioConfig:
    """Log-mel spectrogram and loading parameters."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    n_fft: int = DEFAULT_N_FFT
    hop_length: int = DEFAULT_HOP_LENGTH
    n_mels: int = DEFAULT_N_MELS
    f_min: float = DEFAULT_F_MIN
    f_max: float = DEFAULT_F_MAX
    normalize: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Which architecture to train and which drum classes to predict."""

    name: str = "cnn"
    classes: tuple[str, ...] = MVP_DRUM_CLASSES


@dataclass(frozen=True)
class SchedulerConfig:
    """Learning-rate scheduler (used from Phase 5)."""

    name: str = "reduce_on_plateau"
    factor: float = 0.5
    patience: int = 5


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation hyperparameters (used from Phase 5)."""

    batch_size: int = 16
    max_epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    early_stopping_patience: int = 10
    gradient_clip_norm: float = 1.0
    pos_weight: tuple[float, ...] | None = None
    num_workers: int = 0
    segment_frames: int = 256
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass(frozen=True)
class InferenceConfig:
    """Onset decoding and MIDI rendering parameters."""

    default_threshold: float = DEFAULT_THRESHOLD
    note_duration_seconds: float = DEFAULT_NOTE_DURATION_SECONDS
    velocity: int = DEFAULT_VELOCITY
    peak_min_distance_seconds: float = 0.03


@dataclass(frozen=True)
class QuantizationConfig:
    """Rhythmic grid. Only 1/16 notes are supported in the first version."""

    subdivision: int = SIXTEENTH_SUBDIVISION


@dataclass(frozen=True)
class DataConfig:
    """Split manifests. Paths are relative to the repository root."""

    train_manifest: str = "data/splits/train.csv"
    val_manifest: str = "data/splits/validation.csv"
    test_manifest: str = "data/splits/test.csv"
    # For live phrases only: snap a MIDI onset to the nearest 1/16 if it is
    # within this many milliseconds of the slot (0 disables). Softens imprecise
    # DAW markers without forcing clearly off-grid hits onto the grid.
    live_label_snap_ms: float = 25.0
    # Train-only: probability of each domain-gap waveform transform (0 disables).
    augment_prob: float = 0.0


@dataclass(frozen=True)
class ExperimentConfig:
    """Full experiment configuration loaded from YAML."""

    seed: int = 42
    experiment_name: str = "baseline_cnn"
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    data: DataConfig = field(default_factory=DataConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML file.

    Args:
        path: Path to a YAML config such as ``configs/baseline_cnn.yaml``.

    Returns:
        Parsed ``ExperimentConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If required fields are missing or invalid.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return experiment_config_from_dict(raw)


def experiment_config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    """Build ``ExperimentConfig`` from a plain dictionary."""
    audio = AudioConfig(**_mapping(raw, "audio"))
    model_raw = _mapping(raw, "model")
    classes = tuple(model_raw.get("classes", MVP_DRUM_CLASSES))
    _validate_classes(classes)
    model = ModelConfig(name=str(model_raw.get("name", "cnn")), classes=classes)

    training_raw = _mapping(raw, "training")
    scheduler_raw = training_raw.get("scheduler", {})
    if scheduler_raw and not isinstance(scheduler_raw, dict):
        raise ValueError("training.scheduler must be a mapping")
    scheduler = SchedulerConfig(**(scheduler_raw or {}))
    training_fields = {k: v for k, v in training_raw.items() if k != "scheduler"}
    if "pos_weight" in training_fields and training_fields["pos_weight"] is not None:
        training_fields["pos_weight"] = tuple(training_fields["pos_weight"])
    training = TrainingConfig(scheduler=scheduler, **training_fields)

    inference = InferenceConfig(**_mapping(raw, "inference"))
    quantization = QuantizationConfig(**_mapping(raw, "quantization"))
    if quantization.subdivision != SIXTEENTH_SUBDIVISION:
        raise ValueError(
            f"Only 1/16 quantization is supported, got subdivision={quantization.subdivision}"
        )
    data = DataConfig(**_mapping(raw, "data"))

    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        experiment_name=str(raw.get("experiment_name", "experiment")),
        audio=audio,
        model=model,
        training=training,
        inference=inference,
        quantization=quantization,
        data=data,
    )


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return value


def _validate_classes(classes: tuple[str, ...]) -> None:
    if not classes:
        raise ValueError("model.classes must not be empty")
    unknown = [name for name in classes if name not in DRUM_CLASSES]
    if unknown:
        raise ValueError(f"Unknown drum classes: {unknown}. Allowed: {list(DRUM_CLASSES)}")
    if len(set(classes)) != len(classes):
        raise ValueError(f"Duplicate drum classes: {classes}")
