#!/usr/bin/env python3
"""Cross-session check of both hit classifiers on the ``data/raw/my_kit`` one-shots.

The classifiers were trained on hits cut from ``WavFiles/singles``; the my_kit
clips come from other long session WAVs (``bass.wav`` / ``snare.wav`` /
``closed hi hat.wav``), re-cut to fixed ``CLIP_SECONDS`` so each window includes
real room tail.

Usage:
    .venv/bin/python scripts/evaluate_hit_classifiers.py
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from drum_transcription.audio.loading import load_audio, waveform_to_numpy
from drum_transcription.constants import DEFAULT_SAMPLE_RATE, MVP_DRUM_CLASSES
from drum_transcription.training.mixed_hit import (
    build_mixed_dataset,
    classify_clip_multilabel,
    load_mixed_classifier,
)
from drum_transcription.training.single_hit import (
    CLIP_SECONDS,
    PAD_NOISE_DB,
    HitClip,
    classify_clip,
    detect_hit_times,
    extract_clip,
    load_hit_classifier,
)

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "data" / "raw" / "my_kit"
SHORT_BACKUP = ROOT / "data" / "raw" / "my_kit_short_backup"
OUT = ROOT / "results" / "hit_classifier_eval.json"
MIX_SEED = 7
MIX_PER_COMBO = 200


def load_kit_hits(
    kit_root: Path,
    *,
    pad_mode: str = "zeros",
    rng: np.random.Generator | None = None,
) -> list[HitClip]:
    hits: list[HitClip] = []
    for name in MVP_DRUM_CLASSES:
        for path in sorted((kit_root / name).glob("*.wav")):
            # Keep the room tail: fixed-length kit clips must not be re-trimmed.
            waveform, sr = load_audio(
                path,
                sample_rate=DEFAULT_SAMPLE_RATE,
                normalize=True,
                trim_trailing_silence=False,
            )
            mono = waveform_to_numpy(waveform)
            # Fixed-length exports are already aligned; short backups need peak-picking.
            if mono.size / sr >= CLIP_SECONDS - 1e-3:
                onset = 0.02
            else:
                times = detect_hit_times(mono, sr)
                onset = times[0] if times else float(np.argmax(np.abs(mono))) / sr
            clip = extract_clip(
                mono, sr, onset, pad_mode=pad_mode, noise_db=PAD_NOISE_DB, rng=rng
            )
            hits.append(HitClip(name, path.name, onset, clip))
    return hits


def per_class_prf(confusion: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for i, name in enumerate(MVP_DRUM_CLASSES):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append(
            {
                "class": name,
                "precision": p,
                "recall": r,
                "f1": f1,
                "support": int(confusion[i].sum()),
            }
        )
    return rows


def confusion_for(model, names, device, hits: list[HitClip]):
    index = {name: i for i, name in enumerate(MVP_DRUM_CLASSES)}
    confusion = np.zeros((3, 3), dtype=int)
    errors: list[dict] = []
    padded = Counter()
    padded_correct = Counter()
    short_files = Counter()
    for hit in hits:
        pred = classify_clip(model, hit.waveform, names, device=device)
        confusion[index[hit.instrument], index[pred.instrument]] += 1
        dur = hit.waveform.size / DEFAULT_SAMPLE_RATE
        if dur + 1e-6 < CLIP_SECONDS or float(np.mean(hit.waveform == 0)) > 0.1:
            short_files[hit.instrument] += 1
        if float(np.mean(hit.waveform == 0)) > 0.1:
            padded[hit.instrument] += 1
            padded_correct[hit.instrument] += int(pred.instrument == hit.instrument)
        if pred.instrument != hit.instrument:
            errors.append(
                {
                    "file": hit.source,
                    "true": hit.instrument,
                    "pred": pred.instrument,
                    "confidence": round(100 * pred.confidence, 1),
                }
            )
    return confusion, errors, padded, padded_correct, short_files


def main() -> None:
    logging.disable(logging.INFO)
    model1, names1, dev1 = load_hit_classifier(ROOT / "checkpoints" / "hit_classifier_singles.pt")

    hits_fixed = load_kit_hits(KIT, pad_mode="zeros")
    confusion, errors, padded, padded_correct, short_files = confusion_for(
        model1, names1, dev1, hits_fixed
    )
    fixed_acc = float(np.trace(confusion) / max(confusion.sum(), 1))

    # Ablation on old short one-shots (if backup present): zeros vs was the problem.
    zero_acc = None
    noise_acc = None
    confusion_zeros = None
    confusion_noise = None
    zero_padded_stats: dict = {}
    if SHORT_BACKUP.exists():
        hits_short_zeros = load_kit_hits(SHORT_BACKUP, pad_mode="zeros")
        confusion_zeros, _, padded, padded_correct, _ = confusion_for(
            model1, names1, dev1, hits_short_zeros
        )
        zero_acc = float(np.trace(confusion_zeros) / confusion_zeros.sum())
        zero_padded_stats = {
            name: {"n": padded[name], "accuracy": padded_correct[name] / padded[name]}
            for name in MVP_DRUM_CLASSES
            if padded[name]
        }
        rng = np.random.default_rng(0)
        hits_short_noise = load_kit_hits(SHORT_BACKUP, pad_mode="noise", rng=rng)
        confusion_noise, _, _, _, _ = confusion_for(model1, names1, dev1, hits_short_noise)
        noise_acc = float(np.trace(confusion_noise) / confusion_noise.sum())

    step1 = {
        "n": len(hits_fixed),
        "counts": dict(Counter(h.instrument for h in hits_fixed)),
        "clip_seconds": CLIP_SECONDS,
        "kit_source": "fixed_length_cuts_from_long_series",
        # Primary metric: fixed-length real-audio cuts (the fix the user asked for).
        "accuracy": fixed_acc,
        "confusion": confusion.tolist(),
        "per_class": per_class_prf(confusion),
        "errors": errors,
        "short_or_padded_files": dict(short_files),
        # Ablations on archived short one-shots.
        "zero_pad_accuracy": zero_acc if zero_acc is not None else fixed_acc,
        "zero_pad_confusion": (confusion_zeros if confusion_zeros is not None else confusion).tolist(),
        "zero_padded": zero_padded_stats,
        "noise_floor_db": PAD_NOISE_DB,
        "noise_floor_accuracy": noise_acc if noise_acc is not None else fixed_acc,
        "noise_floor_confusion": (
            confusion_noise if confusion_noise is not None else confusion
        ).tolist(),
        "noise_floor_per_class": per_class_prf(
            confusion_noise if confusion_noise is not None else confusion
        ),
    }

    model2, names2, dev2 = load_mixed_classifier(ROOT / "checkpoints" / "hit_classifier_mixed.pt")
    mixes = build_mixed_dataset(hits_fixed, max_per_combo=MIX_PER_COMBO, seed=MIX_SEED)
    by_combo: dict[str, list[int]] = defaultdict(list)
    tp = np.zeros(3)
    fp = np.zeros(3)
    fn = np.zeros(3)
    for clip in mixes:
        truth = {n for n, v in zip(MVP_DRUM_CLASSES, clip.labels, strict=True) if v}
        pred = set(
            classify_clip_multilabel(model2, clip.waveform, names2, device=dev2).instrument.split(
                "+"
            )
        )
        by_combo["+".join(n for n in MVP_DRUM_CLASSES if n in truth)].append(int(pred == truth))
        for i, name in enumerate(MVP_DRUM_CLASSES):
            tp[i] += name in pred and name in truth
            fp[i] += name in pred and name not in truth
            fn[i] += name not in pred and name in truth
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    step2 = {
        "n": len(mixes),
        "exact_match": float(np.mean([v for vals in by_combo.values() for v in vals])),
        "by_combo": {
            k: {"n": len(v), "exact_match": float(np.mean(v))} for k, v in by_combo.items()
        },
        "per_class_f1": {name: float(f1[i]) for i, name in enumerate(MVP_DRUM_CLASSES)},
        "macro_f1": float(f1.mean()),
        "mix_seed": MIX_SEED,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"step1": step1, "step2": step2}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"step1 accuracy (fixed {CLIP_SECONDS:.2f}s cuts)={step1['accuracy']:.3f} "
        f"n={step1['n']} errors={len(errors)}"
    )
    if zero_acc is not None:
        print(f"ablation short+zeros={zero_acc:.3f}  short+noise={noise_acc:.3f}")
    print(f"step2 exact={step2['exact_match']:.3f} macro_f1={step2['macro_f1']:.3f}")
    for combo, row in step2["by_combo"].items():
        print(f"  {combo:28s} n={row['n']:4d} exact={row['exact_match']:.3f}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
