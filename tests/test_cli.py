"""CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drum_transcription.cli import main
from drum_transcription.midi.exporter import load_midi_events


def test_cli_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0


def test_transcribe_requires_arguments() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["transcribe"])
    assert exc_info.value.code == 2


def test_parse_threshold_overrides() -> None:
    from drum_transcription.cli import _parse_threshold_overrides

    assert _parse_threshold_overrides(["kick=0.92", "hihat_closed=0.7"]) == {
        "kick": 0.92,
        "hihat_closed": 0.7,
    }
    with pytest.raises(ValueError, match="CLASS=VALUE"):
        _parse_threshold_overrides(["kick"])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _parse_threshold_overrides(["kick=1.5"])


def test_show_config() -> None:
    assert main(["show-config", "--config", "configs/baseline_cnn.yaml"]) == 0


def test_export_events_cli(tmp_path: Path) -> None:
    events_path = tmp_path / "events.json"
    midi_path = tmp_path / "out.mid"
    sidecar = tmp_path / "out.json"
    events_path.write_text(
        json.dumps(
            {
                "events": [
                    {"instrument": "kick", "timestamp": 0.02},
                    {"instrument": "hihat_closed", "timestamp": 0.01},
                    {"instrument": "snare", "timestamp": 0.51},
                ]
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "export-events",
            "--input",
            str(events_path),
            "--bpm",
            "120",
            "--output-midi",
            str(midi_path),
            "--output-events",
            str(sidecar),
        ]
    )
    assert code == 0
    assert midi_path.is_file()
    loaded, bpm = load_midi_events(midi_path)
    assert bpm == pytest.approx(120.0)
    assert {item.instrument for item in loaded} == {"kick", "hihat_closed", "snare"}


def test_prepare_data_cli(tmp_path: Path) -> None:
    one_shots = tmp_path / "one_shots"
    out = tmp_path / "one_shots.csv"
    code = main(
        [
            "prepare-data",
            "--one-shots-root",
            str(one_shots),
            "--output",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file()
