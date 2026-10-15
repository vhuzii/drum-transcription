"""Thesis software acceptance tests (LNU master's deliverables)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_defense_prep_doc_exists() -> None:
    path = ROOT / "docs" / "lnu_defense_prep.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "ЛНУ" in text
    assert "multi-label" in text.lower() or "multi-label" in text


def test_cnn_crnn_results_artefacts() -> None:
    md = ROOT / "results" / "cnn_vs_crnn.md"
    js = ROOT / "results" / "cnn_vs_crnn.json"
    assert md.is_file(), "Run scripts/compare_cnn_crnn.py first"
    assert js.is_file()
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["cnn"]["metrics"]["macro_f1"] > 0.3
    assert payload["crnn"]["metrics"]["macro_f1"] > 0.3


def test_splits_exist_and_no_leakage() -> None:
    train_p = ROOT / "data" / "splits" / "train.csv"
    val_p = ROOT / "data" / "splits" / "validation.csv"
    test_p = ROOT / "data" / "splits" / "test.csv"
    if not (train_p.is_file() and val_p.is_file() and test_p.is_file()):
        pytest.skip("splits not generated yet")
    train = set(pd.read_csv(train_p)["recording_id"].astype(str))
    val = set(pd.read_csv(val_p)["recording_id"].astype(str))
    test = set(pd.read_csv(test_p)["recording_id"].astype(str))
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_checkpoint_or_skip() -> None:
    ckpts = [
        ROOT / "checkpoints" / "best_cnn.pt",
        ROOT / "checkpoints" / "best_model.pt",
        ROOT / "checkpoints" / "best_crnn.pt",
    ]
    if not any(p.is_file() for p in ckpts):
        pytest.skip("no trained checkpoint")
    assert any(p.is_file() and p.stat().st_size > 1000 for p in ckpts)


def test_e2e_transcribe_if_assets_present(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    audio_dir = ROOT / "data" / "processed" / "synthetic" / "audio"
    wavs = sorted(audio_dir.glob("*.wav")) if audio_dir.is_dir() else []
    ckpt = ROOT / "checkpoints" / "best_cnn.pt"
    if not ckpt.is_file():
        ckpt = ROOT / "checkpoints" / "best_model.pt"
    if not wavs or not ckpt.is_file():
        pytest.skip("need synthetic audio + checkpoint")

    from drum_transcription.services.transcription_service import transcribe_audio_to_midi

    midi = tmp_path / "out.mid"
    events = tmp_path / "out.json"
    result = transcribe_audio_to_midi(
        wavs[0],
        ckpt,
        bpm=120.0,
        midi_path=midi,
        events_path=events,
    )
    assert midi.is_file()
    assert midi.stat().st_size > 0
    assert events.is_file()
    assert isinstance(result.quantized_events, tuple)


def test_mvp_classes_in_constants() -> None:
    from drum_transcription.constants import DRUM_MIDI_MAP, MVP_DRUM_CLASSES

    assert MVP_DRUM_CLASSES == ("kick", "snare", "hihat_closed")
    assert DRUM_MIDI_MAP["kick"] == 36
    assert DRUM_MIDI_MAP["snare"] == 38
    assert DRUM_MIDI_MAP["hihat_closed"] == 42
