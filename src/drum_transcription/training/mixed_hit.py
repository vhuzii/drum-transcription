"""Multi-label classifier for simultaneous drum hits (separate from singles softmax).

Training clips:
* real one-shots from ``WavFiles/singles`` (single-label multi-hot)
* synthetic mixes: align attack peaks of two (or three) clips and sum
  (cross-join sampled per combination so peaks coincide after silence).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from drum_transcription.constants import (
    DEFAULT_SAMPLE_RATE,
    MVP_DRUM_CLASSES,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.device import get_device
from drum_transcription.midi.exporter import export_midi
from drum_transcription.models.hit_classifier import HitClassifierCNN
from drum_transcription.training.single_hit import (
    CLIP_SECONDS,
    HitClip,
    HitPrediction,
    clip_to_log_mel,
    detect_hit_times,
    extract_clip,
    pad_audio,
)

LOGGER = logging.getLogger(__name__)

PAIR_COMBOS: tuple[tuple[str, ...], ...] = (
    ("kick", "snare"),
    ("kick", "hihat_closed"),
    ("snare", "hihat_closed"),
    ("kick", "snare", "hihat_closed"),
)
MAX_MIXES_PER_COMBO = 250


@dataclass(frozen=True)
class MixedHitClip:
    """Clip with multi-hot labels over ``MVP_DRUM_CLASSES``."""

    waveform: np.ndarray
    labels: tuple[int, ...]  # 0/1 per class
    source: str


def _peak_index(clip: np.ndarray) -> int:
    return int(np.argmax(np.abs(clip)))


def align_and_sum(clips: list[np.ndarray]) -> np.ndarray:
    """Align clips so peak samples coincide, sum, peak-normalise."""
    peaks = [_peak_index(c) for c in clips]
    length = max(c.size for c in clips)
    # Place each peak at the same absolute index = max(peaks)
    target_peak = max(peaks)
    canvas = np.zeros(length + target_peak, dtype=np.float32)
    for clip, peak in zip(clips, peaks, strict=True):
        start = target_peak - peak
        canvas[start : start + clip.size] += clip
    # Trim to CLIP length around the shared peak.
    sr_len = int(round(CLIP_SECONDS * DEFAULT_SAMPLE_RATE))
    pre = int(round(0.02 * DEFAULT_SAMPLE_RATE))
    start = max(0, target_peak - pre)
    end = start + sr_len
    out = canvas[start:end]
    if out.size < sr_len:
        out = pad_audio(out, right=sr_len - out.size, mode="zeros")
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = out / peak * 0.95
    return out.astype(np.float32)


def build_mixed_dataset(
    singles_hits: list[HitClip],
    *,
    class_names: tuple[str, ...] = MVP_DRUM_CLASSES,
    max_per_combo: int = MAX_MIXES_PER_COMBO,
    seed: int = 42,
) -> list[MixedHitClip]:
    """Singles (as multi-hot) + sampled aligned cross-join mixes."""
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[HitClip]] = {c: [] for c in class_names}
    for hit in singles_hits:
        by_class[hit.instrument].append(hit)

    out: list[MixedHitClip] = []
    index = {c: i for i, c in enumerate(class_names)}

    for hit in singles_hits:
        labels = [0] * len(class_names)
        labels[index[hit.instrument]] = 1
        out.append(MixedHitClip(hit.waveform, tuple(labels), f"single:{hit.instrument}"))

    for combo in PAIR_COMBOS:
        pools = [by_class[c] for c in combo]
        if any(len(p) == 0 for p in pools):
            continue
        # Sample index tuples.
        n = min(max_per_combo, int(np.prod([len(p) for p in pools])))
        chosen: set[tuple[int, ...]] = set()
        attempts = 0
        while len(chosen) < n and attempts < n * 20:
            attempts += 1
            idxs = tuple(int(rng.integers(0, len(p))) for p in pools)
            chosen.add(idxs)
        for idxs in chosen:
            clips = [pools[i][idxs[i]].waveform for i in range(len(combo))]
            mixed = align_and_sum(clips)
            labels = [0] * len(class_names)
            for c in combo:
                labels[index[c]] = 1
            out.append(
                MixedHitClip(mixed, tuple(labels), f"mix:{'+'.join(combo)}")
            )
        LOGGER.info("Combo %s: added %s mixes", "+".join(combo), len(chosen))

    counts = Counter("+".join(c for c, v in zip(class_names, m.labels) if v) or "none" for m in out)
    LOGGER.info("Mixed dataset size=%s label_counts=%s", len(out), dict(counts))
    return out


class MixedHitDataset(Dataset):
    def __init__(self, clips: list[MixedHitClip]) -> None:
        self.clips = clips
        self._cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def __len__(self) -> int:
        return len(self.clips)

    def _prepare(self) -> None:
        if self._cache is not None:
            return
        cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for clip in self.clips:
            mel = clip_to_log_mel(clip.waveform)
            y = torch.tensor(clip.labels, dtype=torch.float32)
            cache.append((mel, y))
        self._cache = cache

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self._prepare()
        assert self._cache is not None
        mel, y = self._cache[index]
        return {"mel": mel, "label": y}


def _split_indices(n: int, val_ratio: float = 0.2, seed: int = 42) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    idxs = np.arange(n)
    rng.shuffle(idxs)
    n_val = max(1, int(round(n * val_ratio)))
    return list(idxs[n_val:]), list(idxs[:n_val])


def train_mixed_hit_classifier(
    clips: list[MixedHitClip],
    *,
    class_names: tuple[str, ...] = MVP_DRUM_CLASSES,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[HitClassifierCNN, dict[str, Any]]:
    """Train multi-label BCE CNN; return model + metrics."""
    device_t = get_device(device)
    torch.manual_seed(seed)
    dataset = MixedHitDataset(clips)
    train_idx, val_idx = _split_indices(len(dataset), seed=seed)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)

    model = HitClassifierCNN(n_classes=len(class_names)).to(device_t)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_state = None
    best_f1 = -1.0
    history: list[dict[str, float]] = []

    def _batch_f1(logits: torch.Tensor, y: torch.Tensor, thr: float = 0.5) -> float:
        pred = (torch.sigmoid(logits) >= thr).float()
        tp = (pred * y).sum().item()
        fp = (pred * (1 - y)).sum().item()
        fn = ((1 - pred) * y).sum().item()
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        return float(2 * prec * rec / (prec + rec + 1e-8))

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for batch in train_loader:
            mel = batch["mel"].to(device_t)
            y = batch["label"].to(device_t)
            opt.zero_grad(set_to_none=True)
            logits = model(mel)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * y.size(0)
            tr_n += int(y.size(0))
        tr_loss /= max(1, tr_n)

        model.eval()
        va_loss = 0.0
        va_n = 0
        f1_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                mel = batch["mel"].to(device_t)
                y = batch["label"].to(device_t)
                logits = model(mel)
                loss = criterion(logits, y)
                va_loss += float(loss.item()) * y.size(0)
                va_n += int(y.size(0))
                f1_sum += _batch_f1(logits, y) * y.size(0)
        va_loss /= max(1, va_n)
        va_f1 = f1_sum / max(1, va_n)
        history.append(
            {"epoch": float(epoch), "train_loss": tr_loss, "val_loss": va_loss, "val_f1": va_f1}
        )
        LOGGER.info("mixed epoch %s/%s train_loss=%.4f val_f1=%.3f", epoch, epochs, tr_loss, va_f1)
        if va_f1 >= best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = {
        "n_clips": len(clips),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "best_val_f1": best_f1,
        "history": history,
        "class_names": list(class_names),
        "task": "multi_label_mixed",
    }
    return model, metrics


def save_mixed_classifier(
    model: HitClassifierCNN,
    path: str | Path,
    *,
    class_names: tuple[str, ...] | list[str],
    metrics: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(class_names),
            "model_name": "hit_classifier_mixed",
            "multi_label": True,
            "metrics": metrics or {},
        },
        out,
    )
    LOGGER.info("Saved mixed hit classifier → %s (val_f1=%.3f)", out, (metrics or {}).get("best_val_f1", -1))
    return out


def load_mixed_classifier(
    path: str | Path,
    *,
    device: str | None = None,
) -> tuple[HitClassifierCNN, list[str], torch.device]:
    device_t = get_device(device)
    ckpt = torch.load(path, map_location=device_t, weights_only=False)
    class_names = list(ckpt.get("class_names", MVP_DRUM_CLASSES))
    model = HitClassifierCNN(n_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device_t)
    model.eval()
    return model, class_names, device_t


@torch.no_grad()
def classify_clip_multilabel(
    model: HitClassifierCNN,
    clip: np.ndarray,
    class_names: list[str] | tuple[str, ...],
    *,
    device: torch.device,
    threshold: float = 0.5,
) -> HitPrediction:
    """Return top class + percentages; ``instrument`` may be ``kick+snare`` etc."""
    mel = clip_to_log_mel(clip).unsqueeze(0).to(device)
    probs = torch.sigmoid(model(mel)[0]).cpu().numpy()
    percentages = {name: float(100.0 * probs[i]) for i, name in enumerate(class_names)}
    active = [name for i, name in enumerate(class_names) if probs[i] >= threshold]
    if not active:
        idx = int(probs.argmax())
        active = [class_names[idx]]
    instrument = "+".join(active)
    confidence = float(max(probs[i] for i, name in enumerate(class_names) if name in active))
    return HitPrediction(0.0, instrument, confidence, percentages)


def transcribe_mixed_hits_file(
    audio_path: str | Path,
    checkpoint: str | Path,
    midi_path: str | Path,
    *,
    device: str | None = None,
    bpm: float = 120.0,
    threshold: float = 0.5,
) -> list[HitPrediction]:
    """Detect attacks; multi-label classify; write one MIDI note per active class."""
    model, class_names, device_t = load_mixed_classifier(checkpoint, device=device)
    from drum_transcription.audio.loading import load_audio, waveform_to_numpy

    waveform, sr = load_audio(audio_path, sample_rate=DEFAULT_SAMPLE_RATE, normalize=True)
    mono = waveform_to_numpy(waveform)
    times = detect_hit_times(mono, sr)
    predictions: list[HitPrediction] = []
    for t in times:
        clip = extract_clip(mono, sr, t)
        if float(np.max(np.abs(clip))) < 0.02:
            continue
        pred = classify_clip_multilabel(
            model, clip, class_names, device=device_t, threshold=threshold
        )
        predictions.append(
            HitPrediction(t, pred.instrument, pred.confidence, pred.percentages)
        )
    events: list[DrumEvent] = []
    for pred in predictions:
        for name in pred.instrument.split("+"):
            events.append(
                DrumEvent(
                    name,
                    float(pred.timestamp),
                    max(1, min(127, int(round(pred.percentages[name] / 100.0 * 127)))),
                    confidence=pred.percentages[name] / 100.0,
                )
            )
    export_midi(events, midi_path, bpm=bpm, use_quantized_time=False)
    return predictions
