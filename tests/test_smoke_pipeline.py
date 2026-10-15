"""End-to-end smoke test: synthetic audio → model → MIDI."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from drum_transcription.audio.features import compute_log_mel
from drum_transcription.audio.loading import load_audio
from drum_transcription.constants import MVP_DRUM_CLASSES
from drum_transcription.data.synthetic import (
    generate_random_pattern,
    render_pattern,
    synthesize_one_shot,
    write_wav,
)
from drum_transcription.inference.postprocessing import probabilities_to_events
from drum_transcription.inference.quantization import seconds_per_sixteenth
from drum_transcription.midi.exporter import export_midi, load_midi_events
from drum_transcription.models.cnn import CNNBaseline
from drum_transcription.services.transcription_service import transcribe_events_to_midi
from drum_transcription.training.checkpointing import save_checkpoint


def test_smoke_pipeline(tmp_path: Path) -> None:
    bpm = 120.0
    sample_rate = 22050
    n_steps = 16
    duration = n_steps * seconds_per_sixteenth(bpm)
    rng = __import__("numpy").random.default_rng(0)

    bank = {name: [synthesize_one_shot(name, rng=rng)] for name in MVP_DRUM_CLASSES}
    events = generate_random_pattern(n_steps=n_steps, bpm=bpm, classes=MVP_DRUM_CLASSES, rng=rng)
    assert events, "synthetic pattern should contain at least one hit"
    audio = render_pattern(
        events, bank, bpm=bpm, duration_seconds=duration, sample_rate=sample_rate, rng=rng
    )
    wav_path = tmp_path / "phrase.wav"
    write_wav(wav_path, audio, sample_rate)

    waveform, sr = load_audio(wav_path, sample_rate=sample_rate)
    mel = compute_log_mel(waveform, sample_rate=sr)
    assert mel.shape[0] == 128

    model = CNNBaseline(n_classes=len(MVP_DRUM_CLASSES), n_mels=128)
    model.eval()
    x = mel.unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0].numpy()

    # Untrained model: force a few peaks so postprocessing/MIDI path is exercised.
    probs = probs.copy()
    probs[0, 0] = 0.99
    probs[10, 1] = 0.99
    probs[20, 2] = 0.99

    predicted = probabilities_to_events(
        probs,
        class_names=MVP_DRUM_CLASSES,
        hop_length=256,
        sample_rate=sample_rate,
    )
    assert predicted

    midi_path = tmp_path / "out.mid"
    json_path = tmp_path / "out.json"
    transcribe_events_to_midi(predicted, bpm=bpm, midi_path=midi_path, events_path=json_path)
    assert midi_path.is_file()
    assert json_path.is_file()
    loaded, loaded_bpm = load_midi_events(midi_path)
    assert loaded_bpm == pytest.approx(bpm)
    assert loaded

    # Checkpoint round-trip for untrained weights.
    ckpt = tmp_path / "model.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=None,
        epoch=0,
        metrics={},
        config={"model": {"name": "cnn", "classes": list(MVP_DRUM_CLASSES)}},
        class_thresholds={n: 0.5 for n in MVP_DRUM_CLASSES},
        class_names=list(MVP_DRUM_CLASSES),
    )
    assert ckpt.is_file()


def test_export_midi_from_gt_events(tmp_path: Path) -> None:
    events = generate_random_pattern(n_steps=8, bpm=100.0, density=0.8)
    path = tmp_path / "gt.mid"
    export_midi(events, path, 100.0)
    loaded, bpm = load_midi_events(path)
    assert bpm == pytest.approx(100.0)
    assert len(loaded) >= 1
