"""Evaluation metrics for multi-label drum transcription."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.labels import DrumEvent


@dataclass
class ClassScores:
    """Precision / recall / F1 for one class."""

    name: str
    precision: float
    recall: float
    f1: float
    support: int
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0


@dataclass
class MetricReport:
    """Aggregated transcription metrics."""

    per_class: list[ClassScores] = field(default_factory=list)
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    micro_f1: float = 0.0
    exact_match_accuracy: float = 0.0
    grid_accuracy: float = 0.0
    onset_f1: float = 0.0
    mean_abs_timing_error: float = 0.0
    simultaneous_f1: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
            "exact_match_accuracy": self.exact_match_accuracy,
            "grid_accuracy": self.grid_accuracy,
            "onset_f1": self.onset_f1,
            "mean_abs_timing_error": self.mean_abs_timing_error,
            "simultaneous_f1": self.simultaneous_f1,
            "per_class": [
                {
                    "name": c.name,
                    "precision": c.precision,
                    "recall": c.recall,
                    "f1": c.f1,
                    "support": c.support,
                    "tp": c.true_positives,
                    "fp": c.false_positives,
                    "fn": c.false_negatives,
                }
                for c in self.per_class
            ],
        }


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def frame_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
) -> MetricReport:
    """Compute frame-level multi-label metrics.

    Arrays must be binary with shape ``[time, classes]`` or ``[batch, time, classes]``.
    """
    names = tuple(class_names) if class_names is not None else MVP_DRUM_CLASSES
    true = y_true.reshape(-1, y_true.shape[-1]).astype(bool)
    pred = y_pred.reshape(-1, y_pred.shape[-1]).astype(bool)
    if true.shape[1] != len(names):
        raise ValueError("class_names length must match last dimension")

    per_class: list[ClassScores] = []
    tp_all = fp_all = fn_all = 0
    for index, name in enumerate(names):
        t = true[:, index]
        p = pred[:, index]
        tp = int(np.logical_and(t, p).sum())
        fp = int(np.logical_and(~t, p).sum())
        fn = int(np.logical_and(t, ~p).sum())
        precision, recall, f1 = _prf(tp, fp, fn)
        per_class.append(
            ClassScores(
                name=name,
                precision=precision,
                recall=recall,
                f1=f1,
                support=int(t.sum()),
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
            )
        )
        tp_all += tp
        fp_all += fp
        fn_all += fn

    macro_p = float(np.mean([c.precision for c in per_class])) if per_class else 0.0
    macro_r = float(np.mean([c.recall for c in per_class])) if per_class else 0.0
    macro_f = float(np.mean([c.f1 for c in per_class])) if per_class else 0.0
    _, _, micro_f1 = _prf(tp_all, fp_all, fn_all)

    exact = float(np.all(true == pred, axis=1).mean()) if len(true) else 0.0
    grid_acc = float((true == pred).mean()) if true.size else 0.0

    # Simultaneous: frames where ≥2 classes are active in GT.
    multi_mask = true.sum(axis=1) >= 2
    if multi_mask.any():
        t_m = true[multi_mask]
        p_m = pred[multi_mask]
        tp = int(np.logical_and(t_m, p_m).sum())
        fp = int(np.logical_and(~t_m, p_m).sum())
        fn = int(np.logical_and(t_m, ~p_m).sum())
        _, _, sim_f1 = _prf(tp, fp, fn)
    else:
        sim_f1 = 0.0

    return MetricReport(
        per_class=per_class,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f,
        micro_f1=micro_f1,
        exact_match_accuracy=exact,
        grid_accuracy=grid_acc,
        simultaneous_f1=sim_f1,
    )


def onset_f1_score(
    true_events: Sequence[DrumEvent],
    pred_events: Sequence[DrumEvent],
    *,
    tolerance_seconds: float = 0.05,
    class_names: Sequence[str] | None = None,
) -> tuple[float, float]:
    """Onset F1 with temporal tolerance, plus mean absolute timing error.

    Matching is greedy per class: each GT onset pairs with at most one prediction.
    Returns ``(onset_f1, mean_abs_timing_error)``.
    """
    per_class, mae = onset_scores_per_class(
        true_events,
        pred_events,
        tolerance_seconds=tolerance_seconds,
        class_names=class_names,
    )
    tp = sum(s.true_positives for s in per_class)
    fp = sum(s.false_positives for s in per_class)
    fn = sum(s.false_negatives for s in per_class)
    _, _, f1 = _prf(tp, fp, fn)
    return f1, mae


def onset_scores_per_class(
    true_events: Sequence[DrumEvent],
    pred_events: Sequence[DrumEvent],
    *,
    tolerance_seconds: float = 0.05,
    class_names: Sequence[str] | None = None,
) -> tuple[list[ClassScores], float]:
    """Per-class onset precision/recall/F1 with temporal tolerance.

    Uses the same greedy matching as ``onset_f1_score``. Returns the per-class
    scores and the mean absolute timing error over all matched onsets.
    """
    names = tuple(class_names) if class_names is not None else MVP_DRUM_CLASSES
    timing_errors: list[float] = []
    scores: list[ClassScores] = []

    for name in names:
        gt = sorted(e.timestamp for e in true_events if e.instrument == name)
        pr = sorted(e.timestamp for e in pred_events if e.instrument == name)
        used = [False] * len(pr)
        tp = fn = 0
        for g in gt:
            best_j = -1
            best_err = tolerance_seconds + 1.0
            for j, p in enumerate(pr):
                if used[j]:
                    continue
                err = abs(p - g)
                if err <= tolerance_seconds and err < best_err:
                    best_err = err
                    best_j = j
            if best_j >= 0:
                used[best_j] = True
                tp += 1
                timing_errors.append(best_err)
            else:
                fn += 1
        fp = sum(1 for u in used if not u)
        precision, recall, f1 = _prf(tp, fp, fn)
        scores.append(
            ClassScores(
                name=name,
                precision=precision,
                recall=recall,
                f1=f1,
                support=len(gt),
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
            )
        )

    mae = float(np.mean(timing_errors)) if timing_errors else 0.0
    return scores, mae


def grid_metrics_from_events(
    true_events: Sequence[DrumEvent],
    pred_events: Sequence[DrumEvent],
    bpm: float,
    *,
    duration_seconds: float,
    class_names: Sequence[str] | None = None,
) -> MetricReport:
    """Quantize events to 1/16 and compute frame/grid metrics."""
    from drum_transcription.data.labels import events_to_multihot

    names = tuple(class_names) if class_names is not None else MVP_DRUM_CLASSES
    y_true = events_to_multihot(
        true_events, bpm, duration_seconds=duration_seconds, class_names=names
    )
    y_pred = events_to_multihot(
        pred_events, bpm, duration_seconds=duration_seconds, class_names=names
    )
    report = frame_metrics(y_true, y_pred, class_names=names)
    onset_f1, mae = onset_f1_score(true_events, pred_events, class_names=names)
    report.onset_f1 = onset_f1
    report.mean_abs_timing_error = mae
    return report


def tune_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    class_names: Sequence[str],
    candidates: Sequence[float] | None = None,
) -> dict[str, float]:
    """Pick per-class thresholds on validation to maximise F1.

    ``probs`` and ``targets`` shaped ``[time, classes]`` (or flattened batch).
    """
    thresholds = candidates or [i / 20 for i in range(1, 20)]
    flat_p = probs.reshape(-1, probs.shape[-1])
    flat_t = targets.reshape(-1, targets.shape[-1])
    best: dict[str, float] = {}
    for index, name in enumerate(class_names):
        best_f1 = -1.0
        best_thr = 0.5
        for thr in thresholds:
            pred = flat_p[:, index] >= thr
            true = flat_t[:, index].astype(bool)
            tp = int(np.logical_and(true, pred).sum())
            fp = int(np.logical_and(~true, pred).sum())
            fn = int(np.logical_and(true, ~pred).sum())
            _, _, f1 = _prf(tp, fp, fn)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        best[name] = best_thr
    return best
