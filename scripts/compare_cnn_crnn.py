#!/usr/bin/env python3
"""Train CNN and CRNN on a larger synthetic set and write a comparison table.

Usage:
    python scripts/compare_cnn_crnn.py
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path

from drum_transcription.config import load_config
from drum_transcription.data.synthetic import generate_synthetic_dataset
from drum_transcription.training.trainer import Trainer, evaluate_checkpoint
from drum_transcription.visualization.plots import plot_per_class_f1, plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("compare")

RESULTS_DIR = Path("results")
N_PHRASES = 200
BARS = 2
BPM = 120.0
SEED = 42
MAX_EPOCHS = 25
EARLY_STOPPING = 8


def prepare_data() -> None:
    LOGGER.info("Generating %s synthetic phrases…", N_PHRASES)
    generate_synthetic_dataset(
        "data/processed/synthetic",
        n_phrases=N_PHRASES,
        bars=BARS,
        bpm=BPM,
        seed=SEED,
        write_splits=True,
        manifest_path="data/manifests/synthetic_phrases.csv",
        splits_dir="data/splits",
    )


def train_model(config_path: str) -> tuple[Path, dict, float]:
    config = load_config(config_path)
    config = replace(
        config,
        training=replace(
            config.training,
            max_epochs=MAX_EPOCHS,
            early_stopping_patience=EARLY_STOPPING,
            batch_size=16,
            segment_frames=128,
        ),
    )
    LOGGER.info("Training %s …", config.model.name)
    started = time.perf_counter()
    trainer = Trainer(config)
    run_dir = trainer.fit()
    elapsed = time.perf_counter() - started
    ckpt = run_dir / "best_model.pt"
    metrics = evaluate_checkpoint(config, ckpt, split="test")
    history = run_dir / "training_history.csv"
    if history.is_file():
        plot_training_curves(history, run_dir / "plots" / "training_curves.png")
    if metrics.get("per_class"):
        plot_per_class_f1(metrics["per_class"], run_dir / "plots" / "per_class_f1.png")
    return run_dir, metrics, elapsed


def write_comparison(
    cnn: tuple[Path, dict, float],
    crnn: tuple[Path, dict, float],
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cnn_dir, cnn_m, cnn_t = cnn
    crnn_dir, crnn_m, crnn_t = crnn

    payload = {
        "dataset": {
            "type": "synthetic",
            "n_phrases": N_PHRASES,
            "bars": BARS,
            "bpm": BPM,
            "seed": SEED,
            "classes": ["kick", "snare", "hihat_closed"],
            "split": "70/15/15 by recording_id",
            "note": (
                "Open corpora (E-GMD / Groove MIDI) were not bundled; "
                "results are on procedural synthetic drums for a reproducible baseline."
            ),
        },
        "cnn": {
            "run_dir": str(cnn_dir),
            "train_seconds": cnn_t,
            "metrics": cnn_m,
        },
        "crnn": {
            "run_dir": str(crnn_dir),
            "train_seconds": crnn_t,
            "metrics": crnn_m,
        },
    }
    json_path = RESULTS_DIR / "cnn_vs_crnn.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def row(name: str, m: dict, t: float) -> str:
        return (
            f"| {name} | {m['macro_f1']:.3f} | {m['micro_f1']:.3f} | "
            f"{m.get('exact_match_accuracy', 0):.3f} | "
            f"{m.get('simultaneous_f1', 0):.3f} | {t / 60:.1f} |"
        )

    def class_rows(m: dict) -> str:
        lines = []
        for c in m.get("per_class", []):
            lines.append(
                "| {name} | {p:.3f} | {r:.3f} | {f:.3f} | {s} |".format(
                    name=c["name"],
                    p=c["precision"],
                    r=c["recall"],
                    f=c["f1"],
                    s=c["support"],
                )
            )
        return "\n".join(lines)

    winner = "CRNN" if crnn_m["macro_f1"] >= cnn_m["macro_f1"] else "CNN"
    best_f1 = max(crnn_m["macro_f1"], cnn_m["macro_f1"])
    md_lines = [
        "# CNN vs CRNN — comparison (synthetic drums)",
        "",
        (
            f"**Dataset:** {N_PHRASES} synthetic 2-bar phrases @ {BPM} BPM, "
            "classes kick / snare / hihat_closed."
        ),
        "**Split:** 70% / 15% / 15% by `recording_id` (no leakage).",
        (
            f"**Test metrics** after training up to {MAX_EPOCHS} epochs "
            f"(early stopping patience={EARLY_STOPPING})."
        ),
        "",
        "## Summary",
        "",
        "| Model | Macro F1 | Micro F1 | Exact-match | Simultaneous F1 | Train time (min) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        row("CNN", cnn_m, cnn_t),
        row("CRNN", crnn_m, crnn_t),
        "",
        "## Per-class F1 (test)",
        "",
        "### CNN",
        "",
        "| Class | Precision | Recall | F1 | Support (frames) |",
        "| --- | ---: | ---: | ---: | ---: |",
        class_rows(cnn_m),
        "",
        "### CRNN",
        "",
        "| Class | Precision | Recall | F1 | Support (frames) |",
        "| --- | ---: | ---: | ---: | ---: |",
        class_rows(crnn_m),
        "",
        "## Runs",
        "",
        f"- CNN: `{cnn_dir}`",
        f"- CRNN: `{crnn_dir}`",
        f"- Machine-readable: `{json_path}`",
        "",
        "## Notes for the thesis",
        "",
        "1. Frame accuracy is **not** the primary metric (empty frames dominate).",
        "2. CRNN adds a bidirectional GRU over CNN features for temporal context.",
        "3. These numbers are a **reproducible synthetic baseline**.",
        "   Repeat on E-GMD / Groove MIDI after placing them in `data/raw/`.",
        "4. Velocity is fixed at 100; BPM is given (no auto-tempo).",
        "",
        "## Winner (by macro F1)",
        "",
        f"**{winner}** (macro F1 {best_f1:.3f}).",
        "",
    ]
    md_path = RESULTS_DIR / "cnn_vs_crnn.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    LOGGER.info("Wrote %s and %s", md_path, json_path)
    return md_path


def main() -> int:
    prepare_data()
    cnn = train_model("configs/baseline_cnn.yaml")
    crnn = train_model("configs/crnn.yaml")
    path = write_comparison(cnn, crnn)
    print(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
