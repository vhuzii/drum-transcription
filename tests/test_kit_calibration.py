"""Personal kit calibration: variable-length one-shots, fallback, CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from drum_transcription.cli import main
from drum_transcription.config import load_config
from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.kit_calibration import (
    build_calibration_bank,
    inspect_kit,
    prepare_calibration_dataset,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.data.synthetic import render_pattern, write_wav
from drum_transcription.models.registry import build_model
from drum_transcription.training.checkpointing import save_checkpoint
from drum_transcription.training.trainer import Trainer


def _write_tone(path: Path, *, duration: float, sample_rate: int = 22050) -> None:
    n = int(duration * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    audio = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    write_wav(path, audio, sample_rate)


def test_inspect_empty_kit(tmp_path: Path) -> None:
    report = inspect_kit(tmp_path / "my_kit", classes=MVP_DRUM_CLASSES)
    assert report.has_any_user_samples is False
    assert all(c.n_user_wavs == 0 for c in report.per_class)


def test_variable_length_one_shots_mix(tmp_path: Path) -> None:
    kit = tmp_path / "my_kit"
    for name, dur in (("kick", 0.12), ("snare", 0.28), ("hihat_closed", 0.05)):
        class_dir = kit / name
        class_dir.mkdir(parents=True)
        _write_tone(class_dir / f"{name}.wav", duration=dur)

    bank, report = build_calibration_bank(kit, classes=MVP_DRUM_CLASSES, seed=0)
    assert report.has_any_user_samples is True
    assert {c.source for c in report.per_class} == {"user"}
    assert len(bank["kick"][0]) != len(bank["snare"][0])

    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("snare", 0.0),
        DrumEvent("hihat_closed", 0.125),
    ]
    mix = render_pattern(events, bank, bpm=120.0, duration_seconds=1.0, noise_std=0.0)
    assert mix.shape[0] == 22050
    assert float(np.max(np.abs(mix))) > 0.1


def test_partial_kit_uses_procedural_fallback(tmp_path: Path) -> None:
    kit = tmp_path / "my_kit"
    (kit / "kick").mkdir(parents=True)
    _write_tone(kit / "kick" / "k.wav", duration=0.1)

    bank, report = build_calibration_bank(kit, classes=MVP_DRUM_CLASSES, seed=1)
    assert report.has_any_user_samples is True
    by_name = {c.class_name: c for c in report.per_class}
    assert by_name["kick"].source == "user"
    assert by_name["snare"].source == "procedural"
    assert bank["snare"] and bank["hihat_closed"]
    # Procedural fallback must not pollute the user kit folder.
    assert not (kit / "snare").exists() or not list((kit / "snare").glob("*.wav"))


def test_prepare_dataset_without_user_kit(tmp_path: Path) -> None:
    out = tmp_path / "out"
    splits = tmp_path / "splits"
    frame, report = prepare_calibration_dataset(
        kit_root=tmp_path / "empty_kit",
        output_dir=out,
        splits_dir=splits,
        manifest_path=tmp_path / "manifest.csv",
        n_phrases=6,
        bars=1,
        seed=2,
    )
    assert report.has_any_user_samples is False
    assert len(frame) == 6
    assert (splits / "train.csv").is_file()
    assert (out / "kit_bank_report.json").is_file()
    assert set(frame["source"]) == {"synthetic_procedural"}


def test_cli_calibrate_inspect_and_skip_train(tmp_path: Path) -> None:
    kit = tmp_path / "my_kit"
    for name in MVP_DRUM_CLASSES:
        (kit / name).mkdir(parents=True)
        _write_tone(kit / name / "a.wav", duration=0.08)

    assert (
        main(
            [
                "calibrate-kit",
                "--kit-root",
                str(kit),
                "--inspect-only",
            ]
        )
        == 0
    )

    out = tmp_path / "processed"
    splits = tmp_path / "splits"
    code = main(
        [
            "calibrate-kit",
            "--kit-root",
            str(kit),
            "--output-dir",
            str(out),
            "--splits-dir",
            str(splits),
            "--manifest",
            str(tmp_path / "m.csv"),
            "--n-phrases",
            "6",
            "--bars",
            "1",
            "--skip-train",
        ]
    )
    assert code == 0
    assert list((out / "audio").glob("*.wav"))


def test_trainer_init_from_loads_weights(tmp_path: Path) -> None:
    config = load_config("configs/calibrate_cnn.yaml")
    model = build_model("cnn", n_classes=3, n_mels=128)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.123)
    ckpt_path = tmp_path / "seed.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        epoch=3,
        metrics={"macro_f1": 0.5},
        config={},
        class_thresholds={"kick": 0.7, "snare": 0.7, "hihat_closed": 0.7},
        class_names=list(MVP_DRUM_CLASSES),
    )

    trainer = Trainer(config, device="cpu")
    trainer._init_weights(ckpt_path)
    for key, tensor in model.state_dict().items():
        assert torch.allclose(trainer.model.state_dict()[key], tensor)
    assert trainer.class_thresholds["kick"] == 0.7
