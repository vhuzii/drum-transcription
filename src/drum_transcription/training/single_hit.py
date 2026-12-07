"""Train and run a single-hit drum classifier from long labelled WAVs.

Pipeline:
1. Peak-pick attacks inside ``WavFiles/singles/<class>.wav``.
2. Cut a short window around each attack → fixed log-mel clip.
3. Train a small softmax CNN (separate from the onset-transcription model).
4. On a test recording: detect attacks, classify each, write MIDI + print %.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from drum_transcription.audio.features import compute_log_mel
from drum_transcription.audio.loading import load_audio, waveform_to_numpy
from drum_transcription.constants import (
    DEFAULT_F_MAX,
    DEFAULT_F_MIN,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_SAMPLE_RATE,
    MVP_DRUM_CLASSES,
)
from drum_transcription.data.labels import DrumEvent
from drum_transcription.device import get_device
from drum_transcription.midi.exporter import export_midi
from drum_transcription.models.hit_classifier import HitClassifierCNN

LOGGER = logging.getLogger(__name__)

CLIP_SECONDS = 0.28
PRE_ATTACK_SECONDS = 0.02
N_TIME_FRAMES = 32  # ~0.37 s at hop 256; clips are padded/cropped to this
# Short one-shots are shorter than CLIP_SECONDS; pad with quiet room-like noise
# instead of digital zeros (training cuts from long series almost never need this).
PAD_NOISE_DB = -50.0
# Refractory gap: snares often ring and create a 2nd amp peak ~200-250 ms later.
MIN_HIT_GAP_SECONDS = 0.30
# After classification, drop a same-class repeat closer than this (keep stronger).
SAME_CLASS_MERGE_SECONDS = 0.30
AMP_PEAK_FRACTION = 0.08
# Peak must rise this much above the recent envelope floor to count as a *new* hit.
# Soft closed-hats often ramp for ~60-100 ms, so a short mean-lookback sits on the
# ramp itself and kills the rise ratio; use a longer window + low percentile.
AMP_RISE_RATIO = 2.0
AMP_LOOKBACK_SECONDS = 0.20
AMP_FLOOR_PERCENTILE = 20.0


@dataclass(frozen=True)
class HitClip:
    """One labelled attack window."""

    instrument: str
    source: str
    onset_seconds: float
    waveform: np.ndarray  # mono float32 clip


@dataclass(frozen=True)
class HitPrediction:
    """Classifier decision for one detected attack."""

    timestamp: float
    instrument: str
    confidence: float
    percentages: dict[str, float]


def detect_hit_times(
    mono: np.ndarray,
    sample_rate: int,
    *,
    min_gap_seconds: float = MIN_HIT_GAP_SECONDS,
    peak_fraction: float = AMP_PEAK_FRACTION,
    rise_ratio: float = AMP_RISE_RATIO,
    lookback_seconds: float = AMP_LOOKBACK_SECONDS,
    floor_percentile: float = AMP_FLOOR_PERCENTILE,
) -> list[float]:
    """Amplitude-envelope peak times (seconds) for isolated drum hits.

    A candidate must be a local max *and* rise clearly above the recent
    envelope floor (``rise_ratio``). The floor is a low percentile over
    ``lookback_seconds`` so a soft attack ramp does not inflate the baseline.
    That rejects a second peak on the same decaying hit while keeping quiet
    closed-hats. Peaks closer than ``min_gap_seconds`` collapse to the stronger one.
    """
    if mono.size == 0:
        return []
    frame = max(1, int(0.02 * sample_rate))
    hop = frame
    amps = np.array(
        [float(np.max(np.abs(mono[i : i + frame]))) for i in range(0, max(1, mono.size - frame), hop)],
        dtype=np.float64,
    )
    if amps.size < 3:
        return []
    thr = peak_fraction * float(amps.max())
    min_gap = max(1, int(min_gap_seconds * sample_rate / hop))
    lookback = max(1, int(lookback_seconds * sample_rate / hop))
    idxs: list[int] = []
    for i in range(1, amps.size - 1):
        if amps[i] < thr:
            continue
        if amps[i] < amps[i - 1] or amps[i] <= amps[i + 1]:
            continue
        prior = amps[max(0, i - lookback) : i]
        floor = float(np.percentile(prior, floor_percentile)) if prior.size else 0.0
        if amps[i] < rise_ratio * max(floor, 1e-6):
            # Loud, but not a fresh attack relative to what was already playing.
            continue
        if not idxs or i - idxs[-1] >= min_gap:
            idxs.append(i)
        elif amps[i] > amps[idxs[-1]]:
            idxs[-1] = i
    return [i * hop / float(sample_rate) for i in idxs]


def merge_close_same_class(
    predictions: list[HitPrediction],
    *,
    min_gap_seconds: float = SAME_CLASS_MERGE_SECONDS,
) -> list[HitPrediction]:
    """Keep at most one onset per instrument inside ``min_gap_seconds``.

    When the peak picker still emits two attacks for one physical hit and both
    classify as the same drum, keep the higher-confidence prediction.
    """
    if min_gap_seconds <= 0 or len(predictions) < 2:
        return list(predictions)
    ordered = sorted(predictions, key=lambda p: (p.timestamp, -p.confidence))
    kept: list[HitPrediction] = []
    last_time: dict[str, float] = {}
    dropped = 0
    for pred in ordered:
        previous = last_time.get(pred.instrument)
        if previous is not None and pred.timestamp - previous < min_gap_seconds:
            dropped += 1
            continue
        kept.append(pred)
        last_time[pred.instrument] = pred.timestamp
    kept.sort(key=lambda p: p.timestamp)
    if dropped:
        LOGGER.info(
            "Merged close same-class hits: %s → %s (gap %.0f ms)",
            len(predictions),
            len(kept),
            min_gap_seconds * 1000.0,
        )
    return kept


def pad_audio(
    audio: np.ndarray,
    left: int = 0,
    right: int = 0,
    *,
    mode: str = "zeros",
    noise_db: float = PAD_NOISE_DB,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Extend ``audio`` on the left/right with zeros or quiet Gaussian noise.

    Prefer fixing short one-shots by re-cutting a full ``CLIP_SECONDS`` window from
    a continuous recording (real room tail). ``mode="noise"`` remains as a rare
    fallback / ablation when no longer source exists.
    """
    if left < 0 or right < 0:
        raise ValueError("pad lengths must be non-negative")
    if left == 0 and right == 0:
        return np.asarray(audio, dtype=np.float32)

    def _chunk(n: int) -> np.ndarray:
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if mode == "zeros":
            return np.zeros(n, dtype=np.float32)
        if mode != "noise":
            raise ValueError(f"Unknown pad mode: {mode!r}")
        local = rng if rng is not None else np.random.default_rng()
        sigma = float(10 ** (noise_db / 20.0))
        return local.normal(0.0, sigma, size=n).astype(np.float32)

    parts = [_chunk(left), np.asarray(audio, dtype=np.float32), _chunk(right)]
    return np.concatenate(parts)


def extract_clip(
    mono: np.ndarray,
    sample_rate: int,
    onset: float,
    *,
    clip_seconds: float = CLIP_SECONDS,
    pre_attack_seconds: float = PRE_ATTACK_SECONDS,
    pad_mode: str = "zeros",
    noise_db: float = PAD_NOISE_DB,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Cut ``clip_seconds`` of audio starting ``pre_attack_seconds`` before onset.

    On continuous series this window already includes room after the hit. Padding
    should be rare (only near file edges); prefer re-exporting fixed-length clips
    with ``export_fixed_length_hits`` instead of padding short one-shots.
    """
    start = int(round((onset - pre_attack_seconds) * sample_rate))
    length = int(round(clip_seconds * sample_rate))
    end = start + length
    left = max(0, -start)
    right = max(0, end - mono.size)
    body_start = max(0, start)
    body_end = min(mono.size, end)
    chunk = mono[body_start:body_end]
    local_rng = rng if rng is not None else np.random.default_rng(0)
    chunk = pad_audio(
        chunk, left=left, right=right, mode=pad_mode, noise_db=noise_db, rng=local_rng
    )
    if chunk.size < length:
        chunk = pad_audio(
            chunk,
            right=length - chunk.size,
            mode=pad_mode,
            noise_db=noise_db,
            rng=local_rng,
        )
    return chunk[:length].astype(np.float32)


def export_fixed_length_hits(
    series_path: str | Path,
    out_dir: str | Path,
    *,
    class_name: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = CLIP_SECONDS,
    pre_attack_seconds: float = PRE_ATTACK_SECONDS,
    stem: str | None = None,
    min_peak: float = 0.02,
) -> list[Path]:
    """Detect hits in a continuous series and write fixed-length WAVs with room tail.

    Each file is exactly ``clip_seconds`` of real audio cut from ``series_path``
    (no digital zero-pad in the middle of the series). Clips that would stick past
    the end of the file are skipped so every exported sample has true room noise.
    """
    import wave

    series_path = Path(series_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    waveform, sr = load_audio(series_path, sample_rate=sample_rate, normalize=True)
    mono = waveform_to_numpy(waveform)
    times = detect_hit_times(mono, sr)
    length = int(round(clip_seconds * sample_rate))
    prefix = stem or class_name
    written: list[Path] = []
    for i, t in enumerate(times, start=1):
        start = int(round((t - pre_attack_seconds) * sr))
        end = start + length
        if start < 0 or end > mono.size:
            # Would need padding — skip; keep only full real-audio windows.
            continue
        clip = mono[start:end]
        if float(np.max(np.abs(clip))) < min_peak:
            continue
        path = out / f"{prefix}_{i:03d}.wav"
        pcm = np.clip(clip, -1.0, 1.0)
        pcm_i16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm_i16.tobytes())
        written.append(path)
    LOGGER.info(
        "Exported %s fixed %.2fs clips (%s) from %s → %s",
        len(written),
        clip_seconds,
        class_name,
        series_path.name,
        out,
    )
    return written


def collect_hits_from_singles_dir(
    singles_dir: str | Path,
    *,
    classes: tuple[str, ...] = MVP_DRUM_CLASSES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[HitClip]:
    """Split ``<class>.wav`` files under ``singles_dir`` into labelled hit clips."""
    root = Path(singles_dir)
    hits: list[HitClip] = []
    for name in classes:
        path = root / f"{name}.wav"
        if not path.is_file():
            LOGGER.warning("Missing singles file: %s", path)
            continue
        waveform, sr = load_audio(path, sample_rate=sample_rate, normalize=True)
        mono = waveform_to_numpy(waveform)
        times = detect_hit_times(mono, sr)
        for t in times:
            clip = extract_clip(mono, sr, t)
            # Skip near-silent / failed cuts.
            if float(np.max(np.abs(clip))) < 0.02:
                continue
            hits.append(HitClip(name, str(path), float(t), clip))
        LOGGER.info("Split %s → %s hits from %s", name, len(times), path.name)
    return hits


def clip_to_log_mel(
    clip: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_time_frames: int = N_TIME_FRAMES,
) -> torch.Tensor:
    """Return log-mel ``[1, n_mels, n_time_frames]`` for one clip."""
    tensor = torch.from_numpy(np.ascontiguousarray(clip)).float().unsqueeze(0)
    mel = compute_log_mel(
        tensor,
        sample_rate=sample_rate,
        n_fft=DEFAULT_N_FFT,
        hop_length=DEFAULT_HOP_LENGTH,
        n_mels=DEFAULT_N_MELS,
        f_min=DEFAULT_F_MIN,
        f_max=DEFAULT_F_MAX,
    )
    # mel: [n_mels, T]
    t = mel.shape[-1]
    if t < n_time_frames:
        mel = torch.nn.functional.pad(mel, (0, n_time_frames - t))
    elif t > n_time_frames:
        mel = mel[:, :n_time_frames]
    return mel.unsqueeze(0)  # [1, M, T]


class HitClipDataset(Dataset):
    """Fixed-length log-mel clips with hard class labels."""

    def __init__(
        self,
        hits: list[HitClip],
        *,
        class_names: tuple[str, ...] = MVP_DRUM_CLASSES,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.hits = hits
        self.class_names = class_names
        self.class_to_index = {name: i for i, name in enumerate(class_names)}
        self.sample_rate = sample_rate
        self._cache: list[tuple[torch.Tensor, int]] | None = None

    def __len__(self) -> int:
        return len(self.hits)

    def _prepare(self) -> None:
        if self._cache is not None:
            return
        cache: list[tuple[torch.Tensor, int]] = []
        for hit in self.hits:
            mel = clip_to_log_mel(hit.waveform, sample_rate=self.sample_rate)
            cache.append((mel, self.class_to_index[hit.instrument]))
        self._cache = cache

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self._prepare()
        assert self._cache is not None
        mel, label = self._cache[index]
        return {"mel": mel, "label": torch.tensor(label, dtype=torch.long)}


def _stratified_split(
    labels: list[int],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(i)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for lab, idxs in by_class.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio))) if len(idxs) > 1 else 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:] or idxs)
    return train_idx, val_idx


def train_hit_classifier(
    hits: list[HitClip],
    *,
    class_names: tuple[str, ...] = MVP_DRUM_CLASSES,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[HitClassifierCNN, dict[str, Any]]:
    """Train softmax CNN; return best model and metrics dict."""
    if not hits:
        raise ValueError("No hit clips to train on")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_t = get_device(device)
    dataset = HitClipDataset(hits, class_names=class_names)
    labels = [dataset.class_to_index[h.instrument] for h in hits]
    train_idx, val_idx = _stratified_split(labels, seed=seed)
    train_loader = DataLoader(
        Subset(dataset, train_idx), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx), batch_size=batch_size, shuffle=False
    ) if val_idx else None

    model = HitClassifierCNN(n_classes=len(class_names), n_mels=DEFAULT_N_MELS).to(device_t)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_state: dict[str, torch.Tensor] | None = None
    best_acc = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_n = 0
        for batch in train_loader:
            mel = batch["mel"].to(device_t)
            y = batch["label"].to(device_t)
            opt.zero_grad(set_to_none=True)
            logits = model(mel)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            train_loss += float(loss.item()) * y.size(0)
            train_correct += int((logits.argmax(1) == y).sum().item())
            train_n += int(y.size(0))
        train_acc = train_correct / max(1, train_n)
        train_loss /= max(1, train_n)

        val_acc = train_acc
        val_loss = train_loss
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_n = 0
            with torch.no_grad():
                for batch in val_loader:
                    mel = batch["mel"].to(device_t)
                    y = batch["label"].to(device_t)
                    logits = model(mel)
                    loss = criterion(logits, y)
                    val_loss += float(loss.item()) * y.size(0)
                    val_correct += int((logits.argmax(1) == y).sum().item())
                    val_n += int(y.size(0))
            val_acc = val_correct / max(1, val_n)
            val_loss /= max(1, val_n)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        LOGGER.info(
            "epoch %s/%s  train_acc=%.3f  val_acc=%.3f",
            epoch,
            epochs,
            train_acc,
            val_acc,
        )
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    counts = Counter(h.instrument for h in hits)
    metrics = {
        "n_hits": len(hits),
        "counts": dict(counts),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "best_val_acc": best_acc,
        "history": history,
        "class_names": list(class_names),
    }
    return model, metrics


def save_hit_classifier(
    model: HitClassifierCNN,
    path: str | Path,
    *,
    class_names: tuple[str, ...] | list[str],
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Write checkpoint compatible with ``load_hit_classifier``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "model_name": "hit_classifier",
        "n_mels": DEFAULT_N_MELS,
        "n_time_frames": N_TIME_FRAMES,
        "metrics": metrics or {},
    }
    torch.save(payload, out)
    LOGGER.info("Saved hit classifier to %s (val_acc=%.3f)", out, (metrics or {}).get("best_val_acc", -1))
    return out


def load_hit_classifier(
    path: str | Path,
    *,
    device: str | None = None,
) -> tuple[HitClassifierCNN, list[str], torch.device]:
    """Load a ``save_hit_classifier`` checkpoint."""
    device_t = get_device(device)
    ckpt = torch.load(path, map_location=device_t, weights_only=False)
    class_names = list(ckpt.get("class_names", MVP_DRUM_CLASSES))
    model = HitClassifierCNN(n_classes=len(class_names), n_mels=int(ckpt.get("n_mels", DEFAULT_N_MELS)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device_t)
    model.eval()
    return model, class_names, device_t


@torch.no_grad()
def classify_clip(
    model: HitClassifierCNN,
    clip: np.ndarray,
    class_names: list[str] | tuple[str, ...],
    *,
    device: torch.device,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> HitPrediction:
    """Softmax classification for one mono clip (timestamp filled by caller)."""
    mel = clip_to_log_mel(clip, sample_rate=sample_rate).unsqueeze(0).to(device)
    logits = model(mel)[0]
    probs = torch.softmax(logits, dim=0).cpu().numpy()
    idx = int(probs.argmax())
    percentages = {name: float(100.0 * probs[i]) for i, name in enumerate(class_names)}
    return HitPrediction(
        timestamp=0.0,
        instrument=class_names[idx],
        confidence=float(probs[idx]),
        percentages=percentages,
    )


def transcribe_hits_file(
    audio_path: str | Path,
    checkpoint: str | Path,
    midi_path: str | Path,
    *,
    device: str | None = None,
    bpm: float = 120.0,
) -> list[HitPrediction]:
    """Detect attacks in ``audio_path``, classify each, write unquantized MIDI."""
    model, class_names, device_t = load_hit_classifier(checkpoint, device=device)
    waveform, sr = load_audio(audio_path, sample_rate=DEFAULT_SAMPLE_RATE, normalize=True)
    mono = waveform_to_numpy(waveform)
    times = detect_hit_times(mono, sr)
    predictions: list[HitPrediction] = []
    for t in times:
        clip = extract_clip(mono, sr, t)
        if float(np.max(np.abs(clip))) < 0.02:
            continue
        pred = classify_clip(model, clip, class_names, device=device_t, sample_rate=sr)
        predictions.append(
            HitPrediction(t, pred.instrument, pred.confidence, pred.percentages)
        )
    predictions = merge_close_same_class(predictions)
    events = [
        DrumEvent(
            pred.instrument,
            float(pred.timestamp),
            max(1, min(127, int(round(pred.confidence * 127)))),
            confidence=pred.confidence,
        )
        for pred in predictions
    ]
    export_midi(events, midi_path, bpm=bpm, use_quantized_time=False)
    return predictions


def run_singles_train_and_test(
    *,
    singles_dir: str | Path = Path("WavFiles/singles"),
    test_wav: str | Path = Path("WavFiles/not_corrected/test.wav"),
    checkpoint_out: str | Path = Path("checkpoints/hit_classifier_singles.pt"),
    midi_out: str | Path = Path("outputs/test_hit_classifier.mid"),
    metrics_out: str | Path = Path("outputs/hit_classifier_metrics.json"),
    epochs: int = 40,
    device: str | None = None,
) -> dict[str, Any]:
    """End-to-end: split singles → train → classify ``test.wav``."""
    hits = collect_hits_from_singles_dir(singles_dir)
    if not hits:
        raise FileNotFoundError(f"No hits extracted from {singles_dir}")
    model, metrics = train_hit_classifier(hits, epochs=epochs, device=device)
    save_hit_classifier(model, checkpoint_out, class_names=MVP_DRUM_CLASSES, metrics=metrics)
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    preds = transcribe_hits_file(test_wav, checkpoint_out, midi_out, device=device)
    return {
        "metrics": metrics,
        "checkpoint": str(checkpoint_out),
        "midi": str(midi_out),
        "predictions": [asdict(p) for p in preds],
    }
