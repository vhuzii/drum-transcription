#!/usr/bin/env python3
"""Build the thesis DOCX from real experiment artefacts.

Usage (from the repository root):
    .venv/bin/python docs/thesis/build_thesis.py [--work-kind "Магістерська робота"]

Requires python-docx and matplotlib. Numbers are read from results/cnn_vs_crnn.json and
runs/*/training_history.csv, so re-running the experiments and this script refreshes the text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from bibliography import BIB  # noqa: E402
from content import write_thesis  # noqa: E402
from docx_builder import ThesisBuilder  # noqa: E402

from drum_transcription.inference.quantization import (  # noqa: E402
    quantize_timestamp,
    seconds_per_sixteenth,
)
from drum_transcription.models.registry import build_model  # noqa: E402

FIG_DIR = HERE / "figures"
OUTPUT = HERE / "Thesis_drum_transcription.docx"


def nbsp_int(value: int) -> str:
    return f"{value:,}".replace(",", "\u00a0")


def draw_pipeline(path: Path) -> None:
    labels = [
        "WAV\n(моно/стерео,\nбудь-яка fs)",
        "Ресемплінг\n22 050 Гц\nмоно, норма",
        "Лог-мел\n128 × T",
        "CNN / CRNN\nсигмоїди\n(T × C)",
        "Пороги +\nпошук піків",
        "Квантизація\n1/16 (BPM)",
        "GM MIDI\n+ JSON",
    ]
    fig, ax = plt.subplots(figsize=(11, 2.3))
    ax.set_xlim(0, len(labels) * 1.6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, text in enumerate(labels):
        x = i * 1.6 + 0.05
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.15),
                1.3,
                0.7,
                boxstyle="round,pad=0.02",
                fc="#e8eef7",
                ec="black",
                lw=1.0,
            )
        )
        ax.text(x + 0.65, 0.5, text, ha="center", va="center", fontsize=8.5)
        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(x + 1.6, 0.5),
                xytext=(x + 1.33, 0.5),
                arrowprops={"arrowstyle": "->", "lw": 1.2},
            )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_quantization(path: Path, bpm: float = 120.0) -> None:
    step = seconds_per_sixteenth(bpm)
    raw = [0.012, 0.141, 0.236, 0.392, 0.512]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    n_lines = 6
    for k in range(n_lines):
        ax.axvline(k * step, color="#9aa5b1", lw=1, ls="--")
        ax.text(k * step, 1.12, f"k={k}", ha="center", fontsize=8)
    for t in raw:
        k, q = quantize_timestamp(t, bpm)
        ax.plot([t], [0.65], "o", color="#c0392b", ms=6)
        ax.plot([q], [0.35], "s", color="#1f6feb", ms=6)
        ax.annotate(
            "", xy=(q, 0.38), xytext=(t, 0.62), arrowprops={"arrowstyle": "->", "color": "gray"}
        )
    ax.plot([], [], "o", color="#c0392b", label="сирий час t")
    ax.plot([], [], "s", color="#1f6feb", label="квантизований q = k·Δ")
    ax.set_ylim(0, 1.3)
    ax.set_xlim(-0.02, (n_lines - 1) * step + 0.02)
    ax.set_yticks([])
    ax.set_xlabel(f"час, с (Δ = {step * 1000:.1f} мс при {bpm:.0f} BPM)")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_context(work_kind: str) -> dict:
    data = json.loads((ROOT / "results" / "cnn_vs_crnn.json").read_text(encoding="utf-8"))
    cnn, crnn = data["cnn"], data["crnn"]
    class_names = data["dataset"]["classes"]
    cnn_dir, crnn_dir = ROOT / cnn["run_dir"], ROOT / crnn["run_dir"]

    def history(run_dir: Path) -> pd.DataFrame:
        return pd.read_csv(run_dir / "training_history.csv")

    h_cnn, h_crnn = history(cnn_dir), history(crnn_dir)
    env = json.loads((cnn_dir / "environment.json").read_text(encoding="utf-8"))
    thr_cnn = json.loads((cnn_dir / "class_thresholds.json").read_text(encoding="utf-8"))
    thr_crnn = json.loads((crnn_dir / "class_thresholds.json").read_text(encoding="utf-8"))

    n_classes = len(class_names)
    params = {
        name: sum(p.numel() for p in build_model(name, n_classes=n_classes).parameters())
        for name in ("cnn", "crnn")
    }

    def totals(metrics: dict) -> tuple[int, int, int]:
        pc = metrics["per_class"]
        return (
            sum(c["tp"] for c in pc),
            sum(c["fp"] for c in pc),
            sum(c["fn"] for c in pc),
        )

    tp_c, fp_c, fn_c = totals(cnn["metrics"])
    tp_r, fp_r, fn_r = totals(crnn["metrics"])
    support = [c["support"] for c in cnn["metrics"]["per_class"]]
    support_total = sum(support)
    # Number of matrix cells is derived from the accuracy identity acc = 1 - (fp+fn)/N.
    n_cells = round((fp_c + fn_c) / (1 - cnn["metrics"]["grid_accuracy"]))
    n_test = 30
    n_val = 30
    n_train = data["dataset"]["n_phrases"] - n_test - n_val

    def fmt_thr(d: dict) -> str:
        return ", ".join(f"{k} = {str(v).replace('.', ',')}" for k, v in d.items())

    sr, hop, n_fft = 22050, 256, 1024
    return {
        "work_kind": work_kind,
        "cnn": cnn["metrics"],
        "crnn": crnn["metrics"],
        "cnn_classes": cnn["metrics"]["per_class"],
        "crnn_classes": crnn["metrics"]["per_class"],
        "class_names": class_names,
        "cnn_params": nbsp_int(params["cnn"]),
        "crnn_params": nbsp_int(params["crnn"]),
        "n_phrases": data["dataset"]["n_phrases"],
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "support_total": support_total,
        "support_str": ", ".join(
            f"{n}: {s}" for n, s in zip(class_names, support, strict=True)
        ),
        "frame_ms": hop / sr * 1000,
        "win_ms": n_fft / sr * 1000,
        "device": env["device"].upper(),
        "torch": env["torch_version"],
        "python": env["python_version"],
        "cnn_minutes": cnn["train_seconds"] / 60,
        "crnn_minutes": crnn["train_seconds"] / 60,
        "cnn_val_loss_min": float(h_cnn["val_loss"].min()),
        "cnn_val_loss_last": float(h_cnn["val_loss"].iloc[-1]),
        "crnn_val_loss_min": float(h_crnn["val_loss"].min()),
        "crnn_val_loss_last": float(h_crnn["val_loss"].iloc[-1]),
        "cnn_best_epoch": int(h_cnn.loc[h_cnn["val_macro_f1"].idxmax(), "epoch"]) + 1,
        "crnn_best_epoch": int(h_crnn.loc[h_crnn["val_macro_f1"].idxmax(), "epoch"]) + 1,
        "cnn_best_val": float(h_cnn["val_macro_f1"].max()),
        "crnn_best_val": float(h_crnn["val_macro_f1"].max()),
        "cnn_tp": tp_c,
        "cnn_fp": fp_c,
        "cnn_fn": fn_c,
        "crnn_tp": tp_r,
        "crnn_fp": fp_r,
        "crnn_fn": fn_r,
        "thr_cnn": fmt_thr(thr_cnn),
        "thr_crnn": fmt_thr(thr_crnn),
        "n_cells": nbsp_int(n_cells),
        "trivial_acc": 1 - support_total / n_cells,
        "fig_cnn_f1": cnn_dir / "plots" / "per_class_f1.png",
        "fig_crnn_f1": crnn_dir / "plots" / "per_class_f1.png",
        "fig_cnn_curve": cnn_dir / "plots" / "training_curves.png",
        "fig_crnn_curve": crnn_dir / "plots" / "training_curves.png",
    }


def build(ctx: dict) -> ThesisBuilder:
    ctx = dict(ctx, n_tables=0, n_figs=0)
    first = ThesisBuilder(BIB)
    write_thesis(first, ctx)
    ctx["n_tables"] = sum(1 for k in first.new_labels if k.startswith("tab:"))
    ctx["n_figs"] = sum(1 for k in first.new_labels if k.startswith("fig:"))
    final = ThesisBuilder(BIB, labels=first.new_labels)
    write_thesis(final, ctx)
    assert final.new_labels == first.new_labels, "label numbering changed between passes"
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-kind", default="Магістерська робота")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    draw_pipeline(FIG_DIR / "pipeline.png")
    draw_quantization(FIG_DIR / "quantization.png")

    ctx = load_context(args.work_kind)
    ctx["fig_pipeline"] = FIG_DIR / "pipeline.png"
    ctx["fig_quant"] = FIG_DIR / "quantization.png"
    builder = build(ctx)
    out = builder.save(args.output)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
