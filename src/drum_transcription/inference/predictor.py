"""High-level model inference on a single audio file."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from drum_transcription.audio.features import compute_log_mel
from drum_transcription.audio.loading import load_audio
from drum_transcription.config import AudioConfig, ExperimentConfig, load_config
from drum_transcription.constants import DEFAULT_VELOCITY, MVP_DRUM_CLASSES
from drum_transcription.data.labels import DrumEvent
from drum_transcription.device import get_device
from drum_transcription.inference.postprocessing import probabilities_to_events
from drum_transcription.models.registry import build_model
from drum_transcription.training.checkpointing import load_checkpoint

LOGGER = logging.getLogger(__name__)


class DrumPredictor:
    """Load a checkpoint and predict drum onsets from WAV audio."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        config: ExperimentConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.device = get_device(device)
        ckpt = load_checkpoint(checkpoint_path, map_location=self.device)
        self.class_names: list[str] = list(ckpt.get("class_names", MVP_DRUM_CLASSES))
        self.class_thresholds: dict[str, float] = dict(
            ckpt.get("class_thresholds", {n: 0.5 for n in self.class_names})
        )
        ckpt_config = ckpt.get("config")
        if config is not None:
            self.config = config
        elif ckpt_config:
            from drum_transcription.config import experiment_config_from_dict

            # asdict produces nested dicts compatible with experiment_config_from_dict
            self.config = experiment_config_from_dict(_flatten_config_dict(ckpt_config))
        else:
            self.config = load_config("configs/baseline_cnn.yaml")

        model_name = self.config.model.name
        if isinstance(ckpt_config, dict):
            model_section = ckpt_config.get("model") or {}
            if isinstance(model_section, dict) and model_section.get("name"):
                model_name = str(model_section["name"])

        self.model = build_model(
            model_name,
            n_classes=len(self.class_names),
            n_mels=self.config.audio.n_mels,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        LOGGER.info(
            "Loaded predictor from %s (%s, classes=%s)",
            checkpoint_path,
            model_name,
            self.class_names,
        )

    def load_waveform(self, audio_path: str | Path) -> torch.Tensor:
        """Load audio as the model expects it: mono ``[1, n]`` at the config rate."""
        audio_cfg: AudioConfig = self.config.audio
        waveform, _sr = load_audio(
            audio_path,
            sample_rate=audio_cfg.sample_rate,
            normalize=audio_cfg.normalize,
        )
        return waveform

    @torch.no_grad()
    def probabilities_from_waveform(self, waveform: torch.Tensor) -> np.ndarray:
        """Return sigmoid probabilities ``[time, classes]`` for a loaded waveform."""
        audio_cfg: AudioConfig = self.config.audio
        mel = compute_log_mel(
            waveform,
            sample_rate=audio_cfg.sample_rate,
            n_fft=audio_cfg.n_fft,
            hop_length=audio_cfg.hop_length,
            n_mels=audio_cfg.n_mels,
            f_min=audio_cfg.f_min,
            f_max=audio_cfg.f_max,
        )
        # [1, 1, M, T]
        x = mel.unsqueeze(0).unsqueeze(0).to(self.device)
        logits = self.model(x)
        return torch.sigmoid(logits)[0].cpu().numpy()

    def predict_probabilities(self, audio_path: str | Path) -> np.ndarray:
        """Return sigmoid probabilities ``[time, classes]``."""
        return self.probabilities_from_waveform(self.load_waveform(audio_path))

    def predict_events(
        self,
        audio_path: str | Path,
        *,
        thresholds: Mapping[str, float] | None = None,
        min_distance_seconds: float | None = None,
        velocity: int = DEFAULT_VELOCITY,
    ) -> list[DrumEvent]:
        """Predict discrete onsets for a WAV file."""
        return self.events_from_probabilities(
            self.predict_probabilities(audio_path),
            thresholds=thresholds,
            min_distance_seconds=min_distance_seconds,
            velocity=velocity,
        )

    def events_from_probabilities(
        self,
        probs: np.ndarray,
        *,
        thresholds: Mapping[str, float] | None = None,
        min_distance_seconds: float | None = None,
        velocity: int = DEFAULT_VELOCITY,
    ) -> list[DrumEvent]:
        """Peak-pick onsets from probabilities returned by ``probabilities_from_waveform``."""
        thr = thresholds or self.class_thresholds
        min_dist = (
            min_distance_seconds
            if min_distance_seconds is not None
            else self.config.inference.peak_min_distance_seconds
        )
        return probabilities_to_events(
            probs,
            class_names=self.class_names,
            thresholds=thr,
            hop_length=self.config.audio.hop_length,
            sample_rate=self.config.audio.sample_rate,
            min_distance_seconds=min_dist,
            velocity=velocity,
        )


def _flatten_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert ``asdict(ExperimentConfig)`` output into loadable form.

    Nested dataclasses become dicts already; SchedulerConfig is nested under training.
    """
    return raw
