"""Optional plotting helpers for training reports and the Streamlit UI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def plot_training_curves(
    history_csv: str | Path,
    output_path: str | Path,
) -> Path:
    """Save train/val loss and val F1 curves."""
    import csv

    import matplotlib.pyplot as plt

    rows: list[dict[str, float]] = []
    with Path(history_csv).open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})

    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["val_macro_f1"] for r in rows], label="macro F1")
    axes[1].set_title("Validation F1")
    axes[1].legend()
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_per_class_f1(
    per_class: Sequence[dict[str, object]],
    output_path: str | Path,
) -> Path:
    """Bar chart of per-class F1 scores."""
    import matplotlib.pyplot as plt

    names = [str(c["name"]) for c in per_class]
    scores = [float(c["f1"]) for c in per_class]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, scores)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_mel_with_onsets(
    log_mel: np.ndarray,
    true_times: Sequence[float],
    pred_times: Sequence[float],
    *,
    hop_length: int,
    sample_rate: int,
    output_path: str | Path,
) -> Path:
    """Mel spectrogram with GT and predicted onset markers."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(log_mel, origin="lower", aspect="auto", cmap="magma")
    for t in true_times:
        x = t * sample_rate / hop_length
        ax.axvline(x, color="cyan", alpha=0.6, linewidth=1)
    for t in pred_times:
        x = t * sample_rate / hop_length
        ax.axvline(x, color="lime", alpha=0.5, linewidth=1, linestyle="--")
    ax.set_title("Log-mel with GT (cyan) and predicted (lime) onsets")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def grid_matrix_figure(
    grid: np.ndarray,
    class_names: Sequence[str],
    title: str = "Drum grid",
):
    """Return a matplotlib figure for a multi-hot 1/16 grid (for Streamlit)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, grid.shape[0] * 0.25), 2 + 0.35 * len(class_names)))
    ax.imshow(grid.T, aspect="auto", origin="upper", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(list(class_names))
    ax.set_xlabel("1/16 step")
    ax.set_title(title)
    fig.tight_layout()
    return fig
