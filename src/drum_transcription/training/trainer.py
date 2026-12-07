"""Training and validation loops."""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from drum_transcription.config import ExperimentConfig
from drum_transcription.data.dataset import DrumPhraseDataset
from drum_transcription.device import get_device, seed_everything
from drum_transcription.models.registry import build_model
from drum_transcription.training.checkpointing import (
    load_checkpoint,
    make_run_dir,
    save_checkpoint,
    save_json,
    write_experiment_metadata,
)
from drum_transcription.training.losses import build_bce_loss, estimate_pos_weight
from drum_transcription.training.metrics import frame_metrics, tune_thresholds

LOGGER = logging.getLogger(__name__)


class Trainer:
    """Train a CNN/CRNN drum transcription model from an ``ExperimentConfig``."""

    def __init__(self, config: ExperimentConfig, *, device: str | None = None) -> None:
        self.config = config
        self.device = get_device(device)
        seed_everything(config.seed)
        self.class_names = list(config.model.classes)
        self.model = build_model(
            config.model.name,
            n_classes=len(self.class_names),
            n_mels=config.audio.n_mels,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=config.training.scheduler.factor,
            patience=config.training.scheduler.patience,
        )
        self.criterion = build_bce_loss(config.training.pos_weight)
        self.criterion = self.criterion.to(self.device)
        self.class_thresholds = {
            name: config.inference.default_threshold for name in self.class_names
        }
        self.history: list[dict[str, float]] = []
        self.run_dir: Path | None = None

    def fit(
        self,
        *,
        resume_from: str | Path | None = None,
        init_from: str | Path | None = None,
    ) -> Path:
        """Run full training and return the run directory.

        ``resume_from`` continues epoch/optimizer state. ``init_from`` loads only
        model weights (fine-tune / calibration) and starts from epoch 0.
        """
        if resume_from is not None and init_from is not None:
            raise ValueError("Pass only one of resume_from or init_from")

        train_loader = self._make_loader(self.config.data.train_manifest, shuffle=True)
        val_loader = self._make_loader(self.config.data.val_manifest, shuffle=False)

        # Estimate pos_weight from a small train batch if not provided.
        if self.config.training.pos_weight is None:
            self._maybe_set_pos_weight(train_loader)

        start_epoch = 0
        best_f1 = -1.0
        if init_from is not None:
            self._init_weights(init_from)
        elif resume_from is not None:
            start_epoch, best_f1 = self._resume(resume_from)

        self.run_dir = make_run_dir(self.config.experiment_name)
        write_experiment_metadata(
            self.run_dir,
            config=asdict(self.config),
            device=self.device,
            manifests={
                "train": self.config.data.train_manifest,
                "val": self.config.data.val_manifest,
                "test": self.config.data.test_manifest,
            },
            seed=self.config.seed,
        )

        patience_left = self.config.training.early_stopping_patience
        for epoch in range(start_epoch, self.config.training.max_epochs):
            train_loss = self._train_epoch(train_loader)
            val_loss, val_probs, val_targets = self._validate(val_loader)
            self.class_thresholds = tune_thresholds(
                val_probs, val_targets, class_names=self.class_names
            )
            pred = self._apply_thresholds(val_probs)
            report = frame_metrics(val_targets, pred, class_names=self.class_names)
            self.scheduler.step(report.macro_f1)

            row = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": report.macro_f1,
                "val_micro_f1": report.micro_f1,
            }
            self.history.append(row)
            self._append_history_csv(row)
            LOGGER.info(
                "Epoch %s  train_loss=%.4f  val_loss=%.4f  macro_F1=%.4f",
                epoch,
                train_loss,
                val_loss,
                report.macro_f1,
            )

            metrics = report.to_dict()
            save_checkpoint(
                self.run_dir / "last_model.pt",
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics=metrics,
                config=asdict(self.config),
                class_thresholds=self.class_thresholds,
                class_names=self.class_names,
            )
            if report.macro_f1 > best_f1:
                best_f1 = report.macro_f1
                patience_left = self.config.training.early_stopping_patience
                save_checkpoint(
                    self.run_dir / "best_model.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=metrics,
                    config=asdict(self.config),
                    class_thresholds=self.class_thresholds,
                    class_names=self.class_names,
                )
                save_json(self.run_dir / "metrics.json", metrics)
                save_json(self.run_dir / "class_thresholds.json", self.class_thresholds)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    LOGGER.info("Early stopping at epoch %s", epoch)
                    break

        return self.run_dir

    def _make_loader(self, manifest: str, *, shuffle: bool) -> DataLoader:
        dataset = DrumPhraseDataset(
            manifest,
            class_names=self.class_names,
            audio_config=self.config.audio,
            segment_frames=self.config.training.segment_frames,
            live_label_snap_ms=self.config.data.live_label_snap_ms,
            # Augment only the shuffled (train) loader; val/test stay clean.
            augment_prob=self.config.data.augment_prob if shuffle else 0.0,
            augment_seed=self.config.seed,
        )
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=shuffle,
            num_workers=self.config.training.num_workers,
        )

    def _maybe_set_pos_weight(self, loader: DataLoader) -> None:
        targets = []
        for i, batch in enumerate(loader):
            targets.append(batch["target"])
            if i >= 4:
                break
        if not targets:
            return
        stacked = torch.cat(targets, dim=0)
        weights = estimate_pos_weight(stacked)
        self.criterion = build_bce_loss(weights.tolist())
        self.criterion = self.criterion.to(self.device)
        LOGGER.info("Estimated pos_weight=%s", weights.tolist())

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for batch in loader:
            mel = batch["mel"].to(self.device)
            target = batch["target"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(mel)
            # Align time dims if pooling changed length (should match with pool=(2,1)).
            if logits.shape[1] != target.shape[1]:
                target = _resample_time(target, logits.shape[1])
            loss = self.criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.training.gradient_clip_norm
            )
            self.optimizer.step()
            total += float(loss.item()) * mel.shape[0]
            n += mel.shape[0]
        return total / max(n, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray]:
        self.model.eval()
        total = 0.0
        n = 0
        probs_list: list[np.ndarray] = []
        targets_list: list[np.ndarray] = []
        for batch in loader:
            mel = batch["mel"].to(self.device)
            target = batch["target"].to(self.device)
            logits = self.model(mel)
            if logits.shape[1] != target.shape[1]:
                target = _resample_time(target, logits.shape[1])
            loss = self.criterion(logits, target)
            total += float(loss.item()) * mel.shape[0]
            n += mel.shape[0]
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs.reshape(-1, probs.shape[-1]))
            targets_list.append(target.cpu().numpy().reshape(-1, target.shape[-1]))
        if probs_list:
            probs_all = np.concatenate(probs_list, axis=0)
        else:
            probs_all = np.zeros((0, len(self.class_names)))
        targets_all = (
            np.concatenate(targets_list, axis=0)
            if targets_list
            else np.zeros((0, len(self.class_names)))
        )
        return total / max(n, 1), probs_all, targets_all

    def _apply_thresholds(self, probs: np.ndarray) -> np.ndarray:
        out = np.zeros_like(probs, dtype=np.float32)
        for index, name in enumerate(self.class_names):
            thr = self.class_thresholds.get(name, 0.5)
            out[:, index] = (probs[:, index] >= thr).astype(np.float32)
        return out

    def _append_history_csv(self, row: dict[str, float]) -> None:
        assert self.run_dir is not None
        path = self.run_dir / "training_history.csv"
        write_header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _init_weights(self, path: str | Path) -> None:
        """Load model weights for fine-tuning; keep a fresh optimizer/epoch counter."""
        ckpt = load_checkpoint(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("class_thresholds"):
            self.class_thresholds = ckpt["class_thresholds"]
        LOGGER.info("Initialised weights from %s (fine-tune / calibration)", path)

    def _resume(self, path: str | Path) -> tuple[int, float]:
        ckpt = load_checkpoint(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.class_thresholds = ckpt.get("class_thresholds", self.class_thresholds)
        metrics = ckpt.get("metrics", {})
        best_f1 = float(metrics.get("macro_f1", -1.0))
        epoch = int(ckpt.get("epoch", 0)) + 1
        LOGGER.info("Resumed from %s at epoch %s", path, epoch)
        return epoch, best_f1


def _resample_time(target: torch.Tensor, new_t: int) -> torch.Tensor:
    """Nearest-neighbour resample of ``[B, T, C]`` along time."""
    # Use interpolate on [B, C, T]
    x = target.permute(0, 2, 1)
    x = torch.nn.functional.interpolate(x, size=new_t, mode="nearest")
    return x.permute(0, 2, 1)


def evaluate_checkpoint(
    config: ExperimentConfig,
    checkpoint: str | Path,
    *,
    split: str = "test",
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint on a manifest split."""
    from drum_transcription.training.checkpointing import load_checkpoint

    device_str = get_device(device)
    ckpt = load_checkpoint(checkpoint, map_location=device_str)
    class_names = list(ckpt.get("class_names", config.model.classes))
    model = build_model(config.model.name, n_classes=len(class_names), n_mels=config.audio.n_mels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device_str)
    model.eval()
    thresholds = ckpt.get(
        "class_thresholds", {n: config.inference.default_threshold for n in class_names}
    )

    manifest = {
        "train": config.data.train_manifest,
        "validation": config.data.val_manifest,
        "test": config.data.test_manifest,
    }[split]
    dataset = DrumPhraseDataset(
        manifest,
        class_names=class_names,
        audio_config=config.audio,
        segment_frames=config.training.segment_frames,
        live_label_snap_ms=config.data.live_label_snap_ms,
    )
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=False)

    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            mel = batch["mel"].to(device_str)
            target = batch["target"]
            logits = model(mel)
            if logits.shape[1] != target.shape[1]:
                target = _resample_time(target, logits.shape[1])
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs.reshape(-1, probs.shape[-1]))
            targets_list.append(target.numpy().reshape(-1, target.shape[-1]))

    probs = np.concatenate(probs_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    pred = np.zeros_like(probs)
    for i, name in enumerate(class_names):
        pred[:, i] = (probs[:, i] >= thresholds.get(name, 0.5)).astype(np.float32)
    report = frame_metrics(targets, pred, class_names=class_names)
    return report.to_dict()
