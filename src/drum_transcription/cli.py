"""Command-line interface for drum transcription."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from drum_transcription import __version__
from drum_transcription.config import load_config
from drum_transcription.constants import (
    DEFAULT_NOTE_DURATION_SECONDS,
    DEFAULT_VELOCITY,
    MVP_DRUM_CLASSES,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.services.transcription_service import (
    transcribe_audio_to_midi,
    transcribe_events_to_midi,
)

LOGGER = logging.getLogger("drum_transcription")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the selected subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=getattr(args, "verbose", False))
    if not hasattr(args, "handler"):
        parser.print_help()
        return 1
    try:
        return int(args.handler(args))
    except Exception as exc:
        LOGGER.error("%s", exc)
        if getattr(args, "verbose", False):
            LOGGER.exception("Details:")
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drum-transcription",
        description="Automatic drum transcription from audio to a quantized MIDI 1/16 grid.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    prep = subparsers.add_parser(
        "prepare-data",
        help="Build one-shot manifest and ensure procedural samples exist.",
    )
    prep.add_argument("--one-shots-root", type=Path, default=Path("data/raw/one_shots"))
    prep.add_argument("--output", type=Path, default=Path("data/manifests/one_shots.csv"))
    prep.add_argument("--source", type=str, default="local")
    prep.add_argument("--license", dest="license_name", type=str, default="unknown")
    prep.set_defaults(handler=_prepare_data)

    gen = subparsers.add_parser(
        "generate-synthetic",
        help="Generate synthetic multi-label drum phrases, MIDI and splits.",
    )
    gen.add_argument("--output-dir", type=Path, default=Path("data/processed/synthetic"))
    gen.add_argument("--n-phrases", type=int, default=60)
    gen.add_argument("--bars", type=int, default=2)
    gen.add_argument("--bpm", type=float, default=120.0)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--one-shots-root", type=Path, default=Path("data/raw/one_shots"))
    gen.set_defaults(handler=_generate_synthetic)

    train = subparsers.add_parser("train", help="Train a CNN/CRNN model from a YAML config.")
    train.add_argument("--config", type=Path, default=Path("configs/baseline_cnn.yaml"))
    train.add_argument("--resume", type=Path, default=None)
    train.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Load model weights only (fine-tune). Mutually exclusive with --resume.",
    )
    train.add_argument("--device", type=str, default=None)
    train.set_defaults(handler=_train)

    cal = subparsers.add_parser(
        "calibrate-kit",
        help=(
            "Build phrases from personal one-shots (data/raw/my_kit) or procedural "
            "fallback, then fine-tune / train a model."
        ),
    )
    cal.add_argument(
        "--kit-root",
        type=Path,
        default=Path("data/raw/my_kit"),
        help="Folder with <class>/*.wav one-shots (lengths may differ).",
    )
    cal.add_argument("--output-dir", type=Path, default=Path("data/processed/kit_calibrated"))
    cal.add_argument("--splits-dir", type=Path, default=Path("data/splits/kit_calibrated"))
    cal.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/kit_calibrated_phrases.csv"),
    )
    cal.add_argument("--n-phrases", type=int, default=100)
    cal.add_argument("--bars", type=int, default=2)
    cal.add_argument("--bpm", type=float, default=120.0)
    cal.add_argument("--seed", type=int, default=42)
    cal.add_argument("--config", type=Path, default=Path("configs/calibrate_cnn.yaml"))
    cal.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional best_model.pt to fine-tune from. If omitted, train from scratch.",
    )
    cal.add_argument("--device", type=str, default=None)
    cal.add_argument(
        "--skip-train",
        action="store_true",
        help="Only generate mixed phrases and splits; do not train.",
    )
    cal.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print kit inventory and exit (no generation / training).",
    )
    cal.set_defaults(handler=_calibrate_kit)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on a data split.")
    evaluate.add_argument("--config", type=Path, default=Path("configs/baseline_cnn.yaml"))
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="test")
    evaluate.add_argument("--device", type=str, default=None)
    evaluate.add_argument("--output", type=Path, default=None)
    evaluate.set_defaults(handler=_evaluate)

    transcribe = subparsers.add_parser(
        "transcribe",
        help="Transcribe a WAV file to quantized MIDI using a trained checkpoint.",
    )
    transcribe.add_argument("--input", type=Path, required=True)
    transcribe.add_argument("--checkpoint", type=Path, required=True)
    transcribe.add_argument("--bpm", type=float, required=True)
    transcribe.add_argument("--output-midi", type=Path, required=True)
    transcribe.add_argument("--output-events", type=Path, default=None)
    transcribe.add_argument("--device", type=str, default=None)
    transcribe.set_defaults(handler=_transcribe)

    export_parser = subparsers.add_parser(
        "export-events",
        help="Quantize a JSON list of drum onsets to 1/16 and write MIDI.",
    )
    export_parser.add_argument("--input", type=Path, required=True)
    export_parser.add_argument("--bpm", type=float, required=True)
    export_parser.add_argument("--output-midi", type=Path, required=True)
    export_parser.add_argument("--output-events", type=Path, default=None)
    export_parser.add_argument("--note-duration", type=float, default=DEFAULT_NOTE_DURATION_SECONDS)
    export_parser.add_argument("--velocity", type=int, default=DEFAULT_VELOCITY)
    export_parser.set_defaults(handler=_export_events)

    config_parser = subparsers.add_parser("show-config", help="Validate and print a YAML config.")
    config_parser.add_argument("--config", type=Path, required=True)
    config_parser.set_defaults(handler=_show_config)
    return parser


def _prepare_data(args: argparse.Namespace) -> int:
    from drum_transcription.data.manifests import build_one_shot_manifest, save_manifest
    from drum_transcription.data.synthetic import ensure_procedural_one_shots

    ensure_procedural_one_shots(args.one_shots_root, classes=MVP_DRUM_CLASSES)
    frame = build_one_shot_manifest(
        args.one_shots_root,
        source=args.source,
        license_name=args.license_name,
    )
    save_manifest(frame, args.output)
    LOGGER.info("Prepared %s one-shot entries", len(frame))
    return 0


def _generate_synthetic(args: argparse.Namespace) -> int:
    from drum_transcription.data.synthetic import generate_synthetic_dataset

    frame = generate_synthetic_dataset(
        args.output_dir,
        n_phrases=args.n_phrases,
        bars=args.bars,
        bpm=args.bpm,
        seed=args.seed,
        one_shots_root=args.one_shots_root,
        classes=MVP_DRUM_CLASSES,
    )
    LOGGER.info("Synthetic dataset ready: %s phrases", len(frame))
    return 0


def _train(args: argparse.Namespace) -> int:
    from drum_transcription.training.trainer import Trainer

    config = load_config(args.config)
    trainer = Trainer(config, device=args.device)
    run_dir = trainer.fit(resume_from=args.resume, init_from=getattr(args, "init_from", None))
    LOGGER.info("Training finished. Run dir: %s", run_dir)
    return 0


def _calibrate_kit(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from drum_transcription.data.kit_calibration import (
        inspect_kit,
        prepare_calibration_dataset,
    )
    from drum_transcription.training.trainer import Trainer, evaluate_checkpoint

    report = inspect_kit(args.kit_root, classes=MVP_DRUM_CLASSES)
    for status in report.per_class:
        LOGGER.info(
            "  %-14s  user_wavs=%s  → %s",
            status.class_name,
            status.n_user_wavs,
            status.source,
        )
    for note in report.notes:
        LOGGER.info("%s", note)

    if args.inspect_only:
        return 0

    _frame, report = prepare_calibration_dataset(
        kit_root=args.kit_root,
        output_dir=args.output_dir,
        splits_dir=args.splits_dir,
        manifest_path=args.manifest,
        n_phrases=args.n_phrases,
        bars=args.bars,
        bpm=args.bpm,
        seed=args.seed,
        classes=MVP_DRUM_CLASSES,
    )
    LOGGER.info(
        "Generated %s phrases (personal_kit=%s)",
        report.n_phrases,
        report.has_any_user_samples,
    )

    if args.skip_train:
        return 0

    config = load_config(args.config)
    config = replace(
        config,
        data=replace(
            config.data,
            train_manifest=str(args.splits_dir / "train.csv"),
            val_manifest=str(args.splits_dir / "validation.csv"),
            test_manifest=str(args.splits_dir / "test.csv"),
        ),
        experiment_name=(
            "calibrate_cnn" if report.has_any_user_samples else "calibrate_procedural"
        ),
    )
    trainer = Trainer(config, device=args.device)
    init_from = args.checkpoint if args.checkpoint is not None else None
    if init_from is None:
        LOGGER.info("No --checkpoint given: training from scratch on calibration phrases")
    else:
        LOGGER.info("Fine-tuning from %s", init_from)
    run_dir = trainer.fit(init_from=init_from)
    metrics = evaluate_checkpoint(
        config, run_dir / "best_model.pt", split="test", device=args.device
    )
    LOGGER.info(
        "Calibration done. Run dir: %s  test macro_F1=%.4f",
        run_dir,
        metrics["macro_f1"],
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from drum_transcription.training.checkpointing import save_json
    from drum_transcription.training.trainer import evaluate_checkpoint

    config = load_config(args.config)
    metrics = evaluate_checkpoint(
        config,
        args.checkpoint,
        split=args.split,
        device=args.device,
    )
    LOGGER.info("macro_F1=%.4f  micro_F1=%.4f", metrics["macro_f1"], metrics["micro_f1"])
    if args.output:
        save_json(args.output, metrics)
    return 0


def _transcribe(args: argparse.Namespace) -> int:
    result = transcribe_audio_to_midi(
        args.input,
        args.checkpoint,
        bpm=args.bpm,
        midi_path=args.output_midi,
        events_path=args.output_events,
        device=args.device,
    )
    LOGGER.info(
        "Wrote %s events → %s",
        len(result.quantized_events),
        result.midi_path,
    )
    return 0


def _export_events(args: argparse.Namespace) -> int:
    events = _load_events_json(args.input)
    result = transcribe_events_to_midi(
        events,
        bpm=args.bpm,
        midi_path=args.output_midi,
        events_path=args.output_events,
        note_duration_seconds=args.note_duration,
        velocity=args.velocity,
    )
    LOGGER.info("Exported %s quantized events to %s", len(result.events), result.midi_path)
    return 0


def _show_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    LOGGER.info("Loaded experiment '%s' (seed=%s)", config.experiment_name, config.seed)
    LOGGER.info("Model: %s  classes: %s", config.model.name, list(config.model.classes))
    return 0


def _load_events_json(path: Path) -> list[DrumEvent]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw_events = payload.get("raw_events") or payload.get("events")
    elif isinstance(payload, list):
        raw_events = payload
    else:
        raise ValueError("Events JSON must be a list or an object with 'events'.")
    if not isinstance(raw_events, list):
        raise ValueError("Events JSON does not contain a list of events.")
    events: list[DrumEvent] = []
    for item in raw_events:
        timestamp = item.get("timestamp", item.get("raw_timestamp"))
        if timestamp is None:
            raise ValueError(f"Event is missing timestamp: {item}")
        events.append(
            DrumEvent(
                instrument=str(item["instrument"]),
                timestamp=float(timestamp),
                velocity=int(item.get("velocity", DEFAULT_VELOCITY)),
            )
        )
    return events


def _configure_logging(*, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


if __name__ == "__main__":
    sys.exit(main())
