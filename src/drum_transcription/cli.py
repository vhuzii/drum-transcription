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
from drum_transcription.inference.pulse_regularize import DEFAULT_FILL_MAX_GAPS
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
        "--no-trim",
        action="store_true",
        help=(
            "Keep leading silence and tails of one-shots as recorded. By default the "
            "silence before the attack is removed so labels match the sound."
        ),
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
    transcribe.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Tempo in BPM. If omitted, BPM (and the grid offset) is estimated from the audio.",
    )
    transcribe.add_argument(
        "--grid-offset",
        type=_grid_offset_arg,
        default=None,
        metavar="SECONDS|auto",
        help=(
            "Time of 1/16 grid line 0 in seconds, or 'auto' to estimate it from the "
            "audio (default, also with --bpm). Use 0 to anchor the grid at the file start."
        ),
    )
    transcribe.add_argument("--output-midi", type=Path, required=True)
    transcribe.add_argument("--output-events", type=Path, default=None)
    transcribe.add_argument("--device", type=str, default=None)
    transcribe.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="CLASS=VALUE",
        help=(
            "Override a class onset threshold (0-1), e.g. --threshold kick=0.92 "
            "--threshold hihat_closed=0.7. Repeatable; unset classes keep "
            "checkpoint defaults."
        ),
    )
    transcribe.add_argument(
        "--no-regularize-pulse",
        action="store_true",
        help=(
            "Disable snapping hi-hat (and other pulse instruments) to a steady "
            "pulse on the 1/16 grid."
        ),
    )
    transcribe.add_argument(
        "--pulse-fill-max-gaps",
        type=int,
        default=DEFAULT_FILL_MAX_GAPS,
        help=(
            "Max consecutive missing hi-hat pulse hits to insert; only used for "
            "quarter-note or slower pulses (default: %(default)s, 0 = never invent notes)."
        ),
    )
    transcribe.add_argument(
        "--no-onset-refine",
        action="store_true",
        help="Keep model frame times instead of snapping onsets to audio attacks.",
    )
    transcribe.add_argument(
        "--no-kick-snare-filter",
        action="store_true",
        help="Keep kicks reported on snare hits even without kick-like low end.",
    )
    transcribe.add_argument(
        "--no-hihat-attack-filter",
        action="store_true",
        help=(
            "Keep hi-hat onsets even without a high-band attack. By default a "
            "hi-hat with no 5-11 kHz jump is treated as a sustained/repeated hit "
            "and dropped."
        ),
    )
    transcribe.add_argument(
        "--pulse-period",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Force hi-hat pulse length in 1/16 steps (2=eighths, 4=quarters). "
            "Default: estimate from detected onsets."
        ),
    )
    transcribe.add_argument(
        "--allow-slot-duplicates",
        action="store_true",
        help=(
            "Keep multiple same-instrument notes on one 1/16 slot. "
            "Default: collapse to one note per (instrument, slot)."
        ),
    )
    transcribe.add_argument(
        "--print-scores",
        action="store_true",
        help=(
            "Print per-class max confidence (%%) for the whole file, then each "
            "kept onset with its peak sigmoid as a percentage."
        ),
    )
    transcribe.set_defaults(handler=_transcribe)

    tempo = subparsers.add_parser(
        "estimate-tempo",
        help="Estimate BPM and 1/16 grid offset of a drum recording (no model needed).",
    )
    tempo.add_argument("--input", type=Path, required=True)
    tempo.set_defaults(handler=_estimate_tempo)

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
    export_parser.add_argument(
        "--grid-offset",
        type=float,
        default=0.0,
        help="Time of 1/16 grid line 0 in seconds (default: 0).",
    )
    export_parser.set_defaults(handler=_export_events)

    eval_midi = subparsers.add_parser(
        "evaluate-midi",
        help=(
            "Score a transcription against a reference (onset F1 per class) and print "
            "reference-free diagnostics."
        ),
    )
    eval_midi.add_argument(
        "--pred",
        type=Path,
        required=True,
        help=(
            "Predicted MIDI, or a transcribe JSON sidecar. JSON reports both "
            "raw (pre-quantize) and quantized onset F1 against --ref."
        ),
    )
    eval_midi.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Reference MIDI or JSON (e.g. a hand-corrected transcription).",
    )
    eval_midi.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Onset matching tolerance in seconds (default: 0.05).",
    )
    eval_midi.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Tempo for grid diagnostics (default: from the file).",
    )
    eval_midi.add_argument(
        "--grid-offset",
        type=float,
        default=None,
        help="Grid line 0 in seconds for diagnostics (default: from the JSON, else 0).",
    )
    eval_midi.set_defaults(handler=_evaluate_midi)

    classify = subparsers.add_parser(
        "classify-hit",
        help=(
            "Score a single drum-hit WAV with per-class confidences (max sigmoid "
            "over time from the onset model)."
        ),
    )
    classify.add_argument("--input", type=Path, required=True, help="One-shot WAV/M4A path.")
    classify.add_argument("--checkpoint", type=Path, required=True)
    classify.add_argument("--device", type=str, default=None)
    classify.add_argument(
        "--min-score",
        type=float,
        default=0.3,
        help="Minimum confidence (0-1) to list a class as predicted (default: 0.3).",
    )
    classify.set_defaults(handler=_classify_hit)

    spectra = subparsers.add_parser(
        "analyze-class-spectra",
        help=(
            "Average spectral descriptors (centroid, bandwidth, band energy) per "
            "drum class from one-shot folders — for coursework tables."
        ),
    )
    spectra.add_argument(
        "--kit-root",
        type=Path,
        default=Path("data/raw/my_kit"),
        help="Root with <class>/*.wav one-shots (default: data/raw/my_kit).",
    )
    spectra.add_argument(
        "--singles-dir",
        type=Path,
        default=None,
        help=(
            "Optional folder of named one-shots (kick.wav, snare.wav, "
            "hihat_closed.wav), e.g. WavFiles/singles."
        ),
    )
    spectra.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/class_spectra.json"),
        help="JSON report path (default: outputs/class_spectra.json).",
    )
    spectra.add_argument(
        "--output-md",
        type=Path,
        default=Path("outputs/class_spectra.md"),
        help="Markdown table path (default: outputs/class_spectra.md).",
    )
    spectra.set_defaults(handler=_analyze_class_spectra)

    hit_train = subparsers.add_parser(
        "train-hit-classifier",
        help=(
            "Split WavFiles/singles/<class>.wav into attacks and train a separate "
            "softmax CNN for single-hit classification (not the onset model)."
        ),
    )
    hit_train.add_argument(
        "--singles-dir",
        type=Path,
        default=Path("WavFiles/singles"),
        help="Folder with kick.wav / snare.wav / hihat_closed.wav (default: WavFiles/singles).",
    )
    hit_train.add_argument(
        "--checkpoint-out",
        type=Path,
        default=Path("checkpoints/hit_classifier_singles.pt"),
    )
    hit_train.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("outputs/hit_classifier_metrics.json"),
    )
    hit_train.add_argument("--epochs", type=int, default=40)
    hit_train.add_argument("--device", type=str, default=None)
    hit_train.set_defaults(handler=_train_hit_classifier)

    hit_run = subparsers.add_parser(
        "classify-hits",
        help=(
            "Detect isolated attacks in a WAV, classify each with the single-hit "
            "CNN, print %% per class, and write MIDI (no 1/16 grid)."
        ),
    )
    hit_run.add_argument("--input", type=Path, required=True)
    hit_run.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/hit_classifier_singles.pt"),
    )
    hit_run.add_argument("--output-midi", type=Path, required=True)
    hit_run.add_argument("--bpm", type=float, default=120.0, help="Tempo metadata for MIDI.")
    hit_run.add_argument("--device", type=str, default=None)
    hit_run.set_defaults(handler=_classify_hits_file)

    mixed_run = subparsers.add_parser(
        "classify-mixed-hits",
        help=(
            "Detect attacks in a WAV, multi-label classify each with the mixed-hit "
            "CNN (sigmoid), print %% per class, and write MIDI (no 1/16 grid)."
        ),
    )
    mixed_run.add_argument("--input", type=Path, required=True)
    mixed_run.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/hit_classifier_mixed.pt"),
    )
    mixed_run.add_argument("--output-midi", type=Path, required=True)
    mixed_run.add_argument("--bpm", type=float, default=120.0, help="Tempo metadata for MIDI.")
    mixed_run.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Sigmoid threshold for 'yes' per class (default: 0.5).",
    )
    mixed_run.add_argument("--device", type=str, default=None)
    mixed_run.set_defaults(handler=_classify_mixed_hits_file)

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
        trim_silence=not args.no_trim,
    )
    for note in report.notes:
        if "trimmed" in note:
            LOGGER.info("%s", note)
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


def _grid_offset_arg(value: str) -> float | str:
    """Parse ``--grid-offset``: a non-negative number of seconds or ``auto``."""
    if value.strip().lower() == "auto":
        return "auto"
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected seconds or 'auto', got {value!r}") from exc
    if seconds < 0:
        raise argparse.ArgumentTypeError("grid offset must be non-negative")
    return seconds


def _parse_threshold_overrides(raw: list[str]) -> dict[str, float]:
    """Parse ``CLASS=VALUE`` pairs from ``--threshold`` into a dict."""
    overrides: dict[str, float] = {}
    for item in raw:
        if "=" not in item:
            raise ValueError(f"threshold must be CLASS=VALUE, got {item!r}")
        name, value_text = item.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"threshold class name is empty in {item!r}")
        try:
            value = float(value_text)
        except ValueError as exc:
            raise ValueError(f"threshold value must be a float in {item!r}") from exc
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"threshold for {name} must be in [0, 1], got {value}")
        overrides[name] = value
    return overrides


def _print_transcription_scores(result: object) -> None:
    """Log file-level max confidences and per-onset peak scores."""
    from collections import defaultdict

    peaks = getattr(result, "class_peak_scores", None) or {}
    if peaks:
        parts = [f"{name} {100.0 * float(peaks[name]):.1f}%" for name in peaks]
        LOGGER.info("Class max scores (file): %s", "  ".join(parts))

    by_class: dict[str, list[float]] = defaultdict(list)
    for event in getattr(result, "raw_events", ()):
        score = event.confidence
        if score is None:
            LOGGER.info("  t=%.3fs  %-14s  (no score)", event.timestamp, event.instrument)
            continue
        by_class[event.instrument].append(float(score))
        LOGGER.info(
            "  t=%.3fs  %-14s  %5.1f%%",
            event.timestamp,
            event.instrument,
            100.0 * float(score),
        )
    if by_class:
        summary = []
        for name in sorted(by_class):
            vals = by_class[name]
            mean = sum(vals) / len(vals)
            summary.append(
                f"{name} n={len(vals)} mean={100.0 * mean:.1f}% "
                f"min={100.0 * min(vals):.1f}% max={100.0 * max(vals):.1f}%"
            )
        LOGGER.info("Onset score summary: %s", " | ".join(summary))


def _transcribe(args: argparse.Namespace) -> int:
    thresholds = _parse_threshold_overrides(args.threshold)
    if thresholds:
        LOGGER.info("Threshold overrides: %s", thresholds)
    regularize = not args.no_regularize_pulse
    if regularize:
        LOGGER.info(
            "Pulse regularize enabled (hihat_closed, fill_max_gaps=%s, period=%s)",
            args.pulse_fill_max_gaps,
            args.pulse_period if args.pulse_period is not None else "auto",
        )
    result = transcribe_audio_to_midi(
        args.input,
        args.checkpoint,
        bpm=args.bpm,
        midi_path=args.output_midi,
        events_path=args.output_events,
        device=args.device,
        grid_offset=args.grid_offset,
        thresholds=thresholds or None,
        regularize_pulse=regularize,
        pulse_fill_max_gaps=args.pulse_fill_max_gaps,
        pulse_period_sixteenths=args.pulse_period,
        refine_onsets=not args.no_onset_refine,
        kick_snare_filter=not args.no_kick_snare_filter,
        hihat_attack_filter=not args.no_hihat_attack_filter,
        collapse_duplicates=not args.allow_slot_duplicates,
    )
    if result.tempo is not None and args.bpm is None:
        LOGGER.info(
            "Auto tempo: %.2f BPM, grid offset %.0f ms (confidence %.2f%s)",
            result.bpm,
            result.grid_offset * 1000.0,
            result.tempo.confidence,
            "" if result.tempo.reliable else ", UNRELIABLE → fallback",
        )
    if args.print_scores:
        _print_transcription_scores(result)
    LOGGER.info(
        "Wrote %s events → %s (BPM %.2f, duplicates collapsed: %s)",
        len(result.quantized_events),
        result.midi_path,
        result.bpm,
        result.n_collapsed,
    )
    return 0


def _estimate_tempo(args: argparse.Namespace) -> int:
    from drum_transcription.inference.tempo import estimate_tempo_from_file

    estimate = estimate_tempo_from_file(args.input)
    LOGGER.info(
        "BPM=%.2f  grid_offset=%.0f ms  confidence=%.2f  onsets=%s  reliable=%s",
        estimate.bpm,
        estimate.offset * 1000.0,
        estimate.confidence,
        estimate.n_onsets,
        estimate.reliable,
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
        grid_offset=args.grid_offset,
    )
    LOGGER.info("Exported %s quantized events to %s", len(result.events), result.midi_path)
    return 0


def _classify_hit(args: argparse.Namespace) -> int:
    from drum_transcription.inference.classify_hit import classify_drum_hit

    if not 0.0 <= args.min_score <= 1.0:
        raise ValueError(f"min_score must be in [0, 1], got {args.min_score}")
    result = classify_drum_hit(
        args.input,
        args.checkpoint,
        device=args.device,
        min_score=args.min_score,
    )
    parts = [f"{name} {result.percentages[name]:.1f}%" for name in result.class_names]
    LOGGER.info("Scores: %s", "  ".join(parts))
    if result.predicted:
        LOGGER.info(
            "Predicted (>= %.0f%%): %s  (top: %s)",
            100.0 * result.min_score,
            ", ".join(result.predicted),
            result.top_class,
        )
    else:
        LOGGER.info(
            "No class reached %.0f%%  (top: %s at %.1f%%)",
            100.0 * result.min_score,
            result.top_class,
            result.percentages[result.top_class],
        )
    return 0


def _train_hit_classifier(args: argparse.Namespace) -> int:
    from drum_transcription.constants import MVP_DRUM_CLASSES
    from drum_transcription.training.single_hit import (
        collect_hits_from_singles_dir,
        save_hit_classifier,
        train_hit_classifier,
    )

    hits = collect_hits_from_singles_dir(args.singles_dir, classes=MVP_DRUM_CLASSES)
    if not hits:
        raise FileNotFoundError(f"No hits found under {args.singles_dir}")
    model, metrics = train_hit_classifier(
        hits,
        class_names=MVP_DRUM_CLASSES,
        epochs=args.epochs,
        device=args.device,
    )
    save_hit_classifier(
        model,
        args.checkpoint_out,
        class_names=MVP_DRUM_CLASSES,
        metrics=metrics,
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info(
        "Hit classifier ready: %s hits, best val_acc=%.3f → %s",
        metrics["n_hits"],
        metrics["best_val_acc"],
        args.checkpoint_out,
    )
    return 0


def _classify_hits_file(args: argparse.Namespace) -> int:
    from drum_transcription.training.single_hit import transcribe_hits_file

    preds = transcribe_hits_file(
        args.input,
        args.checkpoint,
        args.output_midi,
        device=args.device,
        bpm=args.bpm,
    )
    LOGGER.info("Detected %s hits in %s", len(preds), args.input)
    for i, pred in enumerate(preds, start=1):
        parts = "  ".join(f"{name} {pred.percentages[name]:.1f}%" for name in pred.percentages)
        LOGGER.info(
            "Hit %s  t=%.3fs  → %s (%.1f%%)  |  %s",
            i,
            pred.timestamp,
            pred.instrument,
            100.0 * pred.confidence,
            parts,
        )
    LOGGER.info("Wrote MIDI → %s", args.output_midi)
    return 0


def _classify_mixed_hits_file(args: argparse.Namespace) -> int:
    from drum_transcription.training.mixed_hit import transcribe_mixed_hits_file

    preds = transcribe_mixed_hits_file(
        args.input,
        args.checkpoint,
        args.output_midi,
        device=args.device,
        bpm=args.bpm,
        threshold=args.threshold,
    )
    LOGGER.info("Detected %s attacks in %s", len(preds), args.input)
    for i, pred in enumerate(preds, start=1):
        parts = "  ".join(f"{name} {pred.percentages[name]:.1f}%" for name in pred.percentages)
        LOGGER.info(
            "Hit %s  t=%.3fs  → %s (%.1f%%)  |  %s",
            i,
            pred.timestamp,
            pred.instrument,
            100.0 * pred.confidence,
            parts,
        )
    LOGGER.info("Wrote MIDI → %s", args.output_midi)
    return 0


def _analyze_class_spectra(args: argparse.Namespace) -> int:
    from drum_transcription.analysis.class_spectra import (
        collect_hits_from_class_map,
        collect_hits_from_kit_dir,
        report_to_markdown,
        summarize_by_class,
        write_report,
    )

    hits = collect_hits_from_kit_dir(args.kit_root, classes=MVP_DRUM_CLASSES)
    if args.singles_dir is not None:
        singles_root = Path(args.singles_dir)
        mapping = {
            singles_root / f"{name}.wav": name
            for name in MVP_DRUM_CLASSES
            if (singles_root / f"{name}.wav").is_file()
        }
        hits.extend(collect_hits_from_class_map(mapping))
        LOGGER.info("Added %s hits from %s", len(mapping), singles_root)
    if not hits:
        raise FileNotFoundError(f"No analysable one-shots under {args.kit_root}")
    summaries = summarize_by_class(hits, classes=MVP_DRUM_CLASSES)
    write_report(
        summaries,
        hits,
        args.output_json,
        args.output_md,
        extra={"kit_root": str(args.kit_root), "singles_dir": str(args.singles_dir or "")},
    )
    for line in report_to_markdown(summaries).splitlines():
        LOGGER.info("%s", line)
    return 0


def _evaluate_midi(args: argparse.Namespace) -> int:
    from drum_transcription.inference.diagnostics import diagnose_transcription
    from drum_transcription.training.metrics import onset_scores_per_class

    layers = _load_transcription_layers(args.pred)
    bpm = args.bpm or layers["bpm"]
    offset = args.grid_offset if args.grid_offset is not None else layers["offset"]
    diag_events = layers["quantized"] or layers["raw"]
    LOGGER.info(
        "Prediction: %s (raw %s, quantized %s, BPM %.2f, grid offset %.0f ms)",
        args.pred,
        len(layers["raw"]),
        len(layers["quantized"]) if layers["quantized"] is not None else "n/a",
        bpm,
        offset * 1000.0,
    )

    if args.ref is not None:
        ref, _ref_bpm, _ref_offset = _load_transcription(args.ref)

        def _report(label: str, pred: list[DrumEvent]) -> None:
            names = sorted({e.instrument for e in ref} | {e.instrument for e in pred})
            scores, mae = onset_scores_per_class(
                ref, pred, tolerance_seconds=args.tolerance, class_names=names
            )
            LOGGER.info("--- %s ---", label)
            for score in scores:
                LOGGER.info(
                    "%-13s F1=%.3f  P=%.3f  R=%.3f  (ref %s, TP %s, FP %s, FN %s)",
                    score.name,
                    score.f1,
                    score.precision,
                    score.recall,
                    score.support,
                    score.true_positives,
                    score.false_positives,
                    score.false_negatives,
                )
            tp = sum(s.true_positives for s in scores)
            fp = sum(s.false_positives for s in scores)
            fn = sum(s.false_negatives for s in scores)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            LOGGER.info(
                "Overall %s F1=%.3f  timing MAE=%.1f ms  (tolerance ±%.0f ms)",
                label,
                f1,
                mae * 1000.0,
                args.tolerance * 1000.0,
            )

        # Raw = detection quality; quantized = detection + grid/pulse pipeline.
        if layers["quantized"] is not None and layers["raw"] is not layers["quantized"]:
            _report("raw onset (pre-quantize)", layers["raw"])
            _report("quantized onset", layers["quantized"])
        else:
            _report("onset", layers["raw"])

    diag = diagnose_transcription(diag_events, bpm, offset)
    LOGGER.info("Counts: %s", diag.counts)
    LOGGER.info("Kicks within 40 ms of a snare: %.1f%%", 100.0 * diag.kick_snare_coincidence)
    for name, phase in diag.phase.items():
        LOGGER.info(
            "Grid phase %-13s R=%.2f  mean=%+.2f of a 1/16", name, phase.resultant, phase.mean_phase
        )
    LOGGER.info("Hi-hat gaps (1/16 steps: count): %s", diag.hihat_gaps)
    return 0


def _load_transcription(path: Path) -> tuple[list[DrumEvent], float, float]:
    """Events, BPM and grid offset from a MIDI file or a transcribe JSON sidecar."""
    layers = _load_transcription_layers(path)
    events = layers["raw"]
    return events, layers["bpm"], layers["offset"]


def _load_transcription_layers(path: Path) -> dict[str, object]:
    """Load raw and (when available) quantized event layers from MIDI or JSON."""
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        bpm = float(payload.get("bpm", 120.0)) if isinstance(payload, dict) else 120.0
        offset = float(payload.get("grid_offset", 0.0)) if isinstance(payload, dict) else 0.0
        raw = _parse_event_list(
            payload.get("raw_events") if isinstance(payload, dict) else None
        )
        quantized = _parse_event_list(
            payload.get("events") if isinstance(payload, dict) else None
        )
        if raw is None and quantized is None and isinstance(payload, list):
            raw = _parse_event_list(payload)
        if raw is None:
            raw = quantized or []
        return {"raw": raw, "quantized": quantized, "bpm": bpm, "offset": offset}
    from drum_transcription.midi.exporter import load_midi_events

    events, bpm = load_midi_events(path)
    midi_events = list(events)
    return {"raw": midi_events, "quantized": midi_events, "bpm": float(bpm), "offset": 0.0}


def _show_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    LOGGER.info("Loaded experiment '%s' (seed=%s)", config.experiment_name, config.seed)
    LOGGER.info("Model: %s  classes: %s", config.model.name, list(config.model.classes))
    return 0


def _parse_event_list(raw_events: object) -> list[DrumEvent] | None:
    if raw_events is None:
        return None
    if not isinstance(raw_events, list):
        raise ValueError("Events JSON does not contain a list of events.")
    events: list[DrumEvent] = []
    for item in raw_events:
        if not isinstance(item, dict):
            raise ValueError(f"Event must be an object, got {item!r}")
        timestamp = item.get("timestamp", item.get("raw_timestamp"))
        if timestamp is None and "quantized_timestamp" in item:
            timestamp = item["quantized_timestamp"]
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


def _load_events_json(path: Path) -> list[DrumEvent]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        events = _parse_event_list(payload.get("raw_events") or payload.get("events"))
    elif isinstance(payload, list):
        events = _parse_event_list(payload)
    else:
        raise ValueError("Events JSON must be a list or an object with 'events'.")
    if events is None:
        raise ValueError("Events JSON does not contain a list of events.")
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
