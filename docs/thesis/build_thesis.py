#!/usr/bin/env python3
"""Build the master's thesis DOCX from real experiment artefacts.

Usage (from the repository root):
    .venv/bin/python docs/thesis/build_thesis.py

Numbers are read from checkpoints/, results/, runs/ and outputs/, so re-running the
experiments (see appendix А of the thesis) and this script refreshes the text.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from bibliography import BIB
from content import write_thesis
from docx_builder import ThesisBuilder

from drum_transcription.inference.quantization import (
    quantize_timestamp,
    seconds_per_sixteenth,
)
from drum_transcription.models.hit_classifier import HitClassifierCNN
from drum_transcription.training.single_hit import (
    clip_to_log_mel,
    collect_hits_from_singles_dir,
)

FIG_DIR = HERE / "figures"
PRES_FIG = ROOT / "docs" / "presentation" / "figures"
OUTPUT = HERE / "Thesis_drum_transcription.docx"
CLASS_UA = {"kick": "kick", "snare": "snare", "hihat_closed": "hi-hat"}


def pretty(label: str) -> str:
    return " + ".join(CLASS_UA.get(part, part) for part in label.split("+"))


def comma(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# --------------------------------------------------------------------- figures


def _boxes(ax, labels: list[str], y: float, color: str, x0: float = 0.0, step: float = 1.6):
    for i, text in enumerate(labels):
        x = x0 + i * step + 0.05
        ax.add_patch(FancyBboxPatch((x, y), 1.3, 0.7, boxstyle="round,pad=0.02",
                                    fc=color, ec="black", lw=1.0))
        ax.text(x + 0.65, y + 0.35, text, ha="center", va="center", fontsize=8.5)
        if i < len(labels) - 1:
            ax.annotate("", xy=(x + step, y + 0.35), xytext=(x + 1.33, y + 0.35),
                        arrowprops={"arrowstyle": "->", "lw": 1.2})


def draw_onset_pipeline(path: Path) -> None:
    labels = ["WAV\n(моно/стерео)", "Ресемплінг\n22 050 Гц", "Лог-мел\n128 × T",
              "CNN / CRNN\nсигмоїди\nT × C", "Пороги +\nпошук піків", "Квантизація\n1/16 (BPM)",
              "GM MIDI"]
    fig, ax = plt.subplots(figsize=(11, 1.9))
    ax.set_xlim(0, len(labels) * 1.6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _boxes(ax, labels, 0.15, "#e8eef7")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_two_step(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 8.2)
    ax.set_ylim(-1.6, 1.0)
    ax.axis("off")
    _boxes(ax, ["WAV", "Детектор атак\n(огинаюча,\nзростання ×2)", "Фрагмент\n0,28 с",
                "Лог-мел\n128 × 32", "CNN\n4 блоки,\n60 771 пар."], 0.15, "#e8eef7")
    cnn_x = 4 * 1.6 + 0.05 + 0.65
    for x_center, text, color in (
        (3.0, "Крок 1: softmax\nрівно 1 клас\nhit_classifier_singles.pt", "#d5f0ec"),
        (5.9, "Крок 2: sigmoid\n1–3 класи\nhit_classifier_mixed.pt", "#ead9f2"),
    ):
        ax.add_patch(FancyBboxPatch((x_center - 1.0, -0.9), 2.0, 0.75,
                                    boxstyle="round,pad=0.02", fc=color, ec="black", lw=1.0))
        ax.text(x_center, -0.52, text, ha="center", va="center", fontsize=8.5)
        ax.annotate("", xy=(x_center, -0.13), xytext=(cnn_x, 0.13),
                    arrowprops={"arrowstyle": "->", "lw": 1.2})
        ax.annotate("", xy=(4.45, -1.35), xytext=(x_center, -0.92),
                    arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "gray"})
    ax.text(4.45, -1.5, "MIDI (kick 36, snare 38, hi-hat 42) + відсотки для кожного удару",
            ha="center", va="center", fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_quantization(path: Path, bpm: float = 120.0) -> None:
    step = seconds_per_sixteenth(bpm)
    raw = [0.012, 0.141, 0.236, 0.392, 0.512]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for k in range(6):
        ax.axvline(k * step, color="#9aa5b1", lw=1, ls="--")
        ax.text(k * step, 1.12, f"k={k}", ha="center", fontsize=8)
    for t in raw:
        _, q = quantize_timestamp(t, bpm)
        ax.plot([t], [0.65], "o", color="#c0392b", ms=6)
        ax.plot([q], [0.35], "s", color="#1f6feb", ms=6)
        ax.annotate("", xy=(q, 0.38), xytext=(t, 0.62),
                    arrowprops={"arrowstyle": "->", "color": "gray"})
    ax.plot([], [], "o", color="#c0392b", label="виміряний момент t")
    ax.plot([], [], "s", color="#1f6feb", label="квантизований q = k·Δ")
    ax.set_ylim(0, 1.3)
    ax.set_xlim(-0.02, 5 * step + 0.02)
    ax.set_yticks([])
    ax.set_xlabel(f"час, с (Δ = {comma(step * 1000)} мс при {bpm:.0f} BPM)")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_examples(path: Path) -> None:
    hits = collect_hits_from_singles_dir(ROOT / "WavFiles" / "singles")
    by_class: dict[str, list] = defaultdict(list)
    for hit in hits:
        by_class[hit.instrument].append(hit)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    mel_hz = 700 * (10 ** (np.linspace(2595 * np.log10(1 + 20 / 700),
                                       2595 * np.log10(1 + 11025 / 700), 128) / 2595) - 1)
    for ax, name in zip(axes, ("kick", "snare", "hihat_closed"), strict=True):
        clip = by_class[name][len(by_class[name]) // 2]
        mel = clip_to_log_mel(clip.waveform)[0].numpy()
        image = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma",
                          extent=(0, mel.shape[1] * 256 / 22050 * 1000, 0, 128), vmin=-14, vmax=6)
        ax.set_title(CLASS_UA[name])
        ax.set_xlabel("час, мс")
        ticks = [0, 32, 64, 96, 127]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{mel_hz[t]:.0f}" for t in ticks])
    axes[0].set_ylabel("частота мел-смуги, Гц")
    fig.colorbar(image, ax=axes, shrink=0.85, label="ln(енергія)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_hit_curves(path: Path, rows1: list[dict], rows2: list[dict]) -> None:
    h1 = {k: [r[k] for r in rows1] for k in rows1[0]}
    h2 = {k: [r[k] for r in rows2] for k in rows2[0]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].plot(h1["epoch"], h1["train_loss"], label="втрата (навчання)")
    axes[0].plot(h1["epoch"], h1["val_loss"], label="втрата (валідація)")
    axes[0].plot(h1["epoch"], h1["val_acc"], label="точність (валідація)", ls="--")
    axes[0].set_title("Крок 1: softmax, крос-ентропія")
    axes[1].plot(h2["epoch"], h2["train_loss"], label="втрата (навчання)")
    axes[1].plot(h2["epoch"], h2["val_loss"], label="втрата (валідація)")
    axes[1].plot(h2["epoch"], h2["val_f1"], label="F1 (валідація)", ls="--")
    axes[1].set_title("Крок 2: sigmoid, бінарна крос-ентропія")
    for ax in axes:
        ax.set_xlabel("епоха")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_confusion(path: Path, left: list[list[int]], right: list[list[int]]) -> None:
    names = ["kick", "snare", "hi-hat"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, matrix, title in (
        (axes[0], left, "Короткі + нулі"),
        (axes[1], right, "Фіксована вирізка 0,28 с"),
    ):
        m = np.array(matrix)
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                share = m[i, j] / m[i].sum()
                ax.text(j, i, f"{m[i, j]}\n({comma(100 * share)} %)", ha="center", va="center",
                        fontsize=9, color="white" if share > 0.6 else "black")
        ax.set_xticks(range(3), names)
        ax.set_yticks(range(3), names)
        ax.set_xlabel("передбачений клас")
        ax.set_ylabel("правильний клас")
        ax.set_title(f"{title}: точність {comma(100 * np.trace(m) / m.sum())} %")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- context


def summary_rows(rows: list[dict]) -> list[list[str]]:
    by: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by[row["pred"]].append(float(row["conf"]))
    return [
        [pretty(label), str(len(v)), comma(float(np.mean(v))), comma(min(v))]
        for label, v in sorted(by.items(), key=lambda kv: -len(kv[1]))
    ]


def load_context() -> dict:
    syn = json.loads((ROOT / "results" / "cnn_vs_crnn.json").read_text(encoding="utf-8"))
    ft_run = ROOT / "runs" / "calibrate_cnn_mixed_singles_ft_2026-11-10_221442"
    ft = pd.read_csv(ft_run / "training_history.csv")
    best = ft.loc[ft["val_macro_f1"].idxmax()]

    ck1 = torch.load(ROOT / "checkpoints" / "hit_classifier_singles.pt", map_location="cpu",
                     weights_only=False)["metrics"]
    ck2 = torch.load(ROOT / "checkpoints" / "hit_classifier_mixed.pt", map_location="cpu",
                     weights_only=False)["metrics"]
    cross = json.loads((ROOT / "results" / "hit_classifier_eval.json").read_text(encoding="utf-8"))
    x1, x2 = cross["step1"], cross["step2"]
    singles = json.loads((ROOT / "outputs" / "одиночні2_90bpm_scores.json").read_text("utf-8"))
    mixed = json.loads((ROOT / "outputs" / "110bpm_mixed_scores.json").read_text("utf-8"))

    params = sum(p.numel() for p in HitClassifierCNN().parameters())
    x1_rows = [
        [CLASS_UA[r["class"]], str(r["support"]), comma(r["precision"], 3),
         comma(r["recall"], 3), comma(r["f1"], 3)]
        for r in x1["per_class"]
    ]
    x1_rows.append(["Разом (accuracy)", str(x1["n"]), "", "", comma(x1["accuracy"], 3)])
    x2_rows = [
        [pretty(combo), str(row["n"]), f"{comma(100 * row['exact_match'])} %"]
        for combo, row in x2["by_combo"].items()
    ]
    x2_rows.append(["Разом", str(x2["n"]), f"{comma(100 * x2['exact_match'])} %"])

    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    n_tests = sum(int(line.rsplit(":", 1)[1]) for line in collected.splitlines()
                  if line.startswith("tests/") and line.rsplit(":", 1)[1].strip().isdigit())
    return {
        "cnn": syn["cnn"]["metrics"],
        "crnn": syn["crnn"]["metrics"],
        "cnn_minutes": syn["cnn"]["train_seconds"] / 60,
        "crnn_minutes": syn["crnn"]["train_seconds"] / 60,
        "syn_n": syn["dataset"]["n_phrases"],
        "syn_curves": ROOT / syn["cnn"]["run_dir"] / "plots" / "training_curves.png",
        "ft_best": float(best["val_macro_f1"]),
        "ft_best_epoch": int(best["epoch"]),
        "ft_epochs": int(ft["epoch"].max()),
        "hit_params": f"{params:,}".replace(",", "\u00a0"),
        "s_n": ck1["n_hits"],
        "s_kick": ck1["counts"]["kick"],
        "s_snare": ck1["counts"]["snare"],
        "s_hh": ck1["counts"]["hihat_closed"],
        "s_train": ck1["n_train"],
        "s_val": ck1["n_val"],
        "s_epochs": len(ck1["history"]),
        "s_history": ck1["history"],
        "m_n": ck2["n_clips"],
        "m_train": ck2["n_train"],
        "m_val": ck2["n_val"],
        "m_epochs": len(ck2["history"]),
        "m_first_f1": ck2["history"][0]["val_f1"],
        "m_history": ck2["history"],
        # Ablation on short one-shots (zeros) vs fixed-length cuts / noise floor.
        "x1_acc": x1.get("zero_pad_accuracy", x1["accuracy"]),
        "x1_floor_acc": x1["accuracy"],  # fixed-length real-room cuts (pipeline)
        "x1_hh_as_kick": x1.get("zero_pad_confusion", x1["confusion"])[2][0],
        "x1_hh_n": sum(x1.get("zero_pad_confusion", x1["confusion"])[2]),
        "x1_snare_as_kick": x1.get("zero_pad_confusion", x1["confusion"])[1][0],
        "x1_floor_hh_as_kick": x1["confusion"][2][0],
        "x1_padded_hh_acc": (
            x1.get("zero_padded", {}).get("hihat_closed", {}).get("accuracy", 0.0)
        ),
        "x1_confusion": x1.get("zero_pad_confusion", x1["confusion"]),
        "x1_floor_confusion": x1["confusion"],
        "x1_table": x1_rows,
        "x2_f1": x2["macro_f1"],
        "x2_exact": x2["exact_match"],
        "x2_n": x2["n"],
        "x2_table": x2_rows,
        "d1_n": len(singles),
        "d1_table": summary_rows(singles),
        "d1_full": [
            [str(r["hit"]), comma(r["t"], 2), pretty(r["pred"]), comma(r["kick_pct"]),
             comma(r["snare_pct"]), comma(r["hihat_closed_pct"])]
            for r in singles
        ],
        "d2_n": len(mixed),
        "d2_table": summary_rows(mixed),
        "d2_low": sum(1 for r in mixed if r["pred"] == "hihat_closed" and r["conf"] < 50),
        "d2_counts": Counter(r["pred"] for r in mixed),
        "n_tests": n_tests,
    }


def build(ctx: dict) -> ThesisBuilder:
    ctx = dict(ctx, n_tables=0, n_figs=0, n_sources=len(BIB))
    first = ThesisBuilder(BIB)
    write_thesis(first, ctx)
    ctx["n_tables"] = sum(1 for k in first.new_labels
                          if k.startswith("tab:") and k.split(":")[1] != "full")
    ctx["n_figs"] = sum(1 for k in first.new_labels if k.startswith("fig:"))
    final = ThesisBuilder(BIB, labels=first.new_labels)
    write_thesis(final, ctx)
    assert final.new_labels == first.new_labels, "label numbering changed between passes"
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.disable(logging.INFO)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    draw_onset_pipeline(FIG_DIR / "pipeline.png")
    draw_two_step(FIG_DIR / "two_step.png")
    draw_quantization(FIG_DIR / "quantization.png")
    draw_examples(FIG_DIR / "example_hits.png")
    draw_hit_curves(FIG_DIR / "hit_training_curves.png", ctx["s_history"], ctx["m_history"])
    draw_confusion(FIG_DIR / "confusion_step1.png", ctx["x1_confusion"],
                   ctx["x1_floor_confusion"])
    for name in ("sixteenth_grid.png", "mel_energy_by_drum.png", "logmel_singles_class_means.png",
                 "logmel_mixed_class_means.png", "logmel_class_means.png",
                 "double_hit_envelope.png", "scores_timeline.png"):
        shutil.copy2(PRES_FIG / name, FIG_DIR / name)

    ctx.update(
        fig_onset_pipeline=FIG_DIR / "pipeline.png",
        fig_two_step=FIG_DIR / "two_step.png",
        fig_quant=FIG_DIR / "quantization.png",
        fig_examples=FIG_DIR / "example_hits.png",
        fig_hit_curves=FIG_DIR / "hit_training_curves.png",
        fig_confusion=FIG_DIR / "confusion_step1.png",
        fig_grid=FIG_DIR / "sixteenth_grid.png",
        fig_schema=FIG_DIR / "mel_energy_by_drum.png",
        fig_singles_means=FIG_DIR / "logmel_singles_class_means.png",
        fig_mixed_means=FIG_DIR / "logmel_mixed_class_means.png",
        fig_frame_means=FIG_DIR / "logmel_class_means.png",
        fig_double=FIG_DIR / "double_hit_envelope.png",
        fig_scores=FIG_DIR / "scores_timeline.png",
        fig_syn_curves=ctx["syn_curves"],
    )
    out = build(ctx).save(args.output)
    print(f"Saved {out}  (tests counted: {ctx['n_tests']})")


if __name__ == "__main__":
    main()
