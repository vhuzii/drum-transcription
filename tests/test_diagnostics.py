"""Reference-free transcription diagnostics and the evaluate-midi command."""

from __future__ import annotations

from pathlib import Path

import pytest

from drum_transcription.cli import main
from drum_transcription.data.labels import DrumEvent
from drum_transcription.inference.diagnostics import (
    diagnose_transcription,
    gap_histogram,
    grid_phase,
    kick_snare_coincidence,
)
from drum_transcription.midi.exporter import export_midi
from drum_transcription.training.metrics import onset_scores_per_class


def test_kick_snare_coincidence_counts_kicks_near_snares() -> None:
    events = [
        DrumEvent("kick", 0.0),
        DrumEvent("kick", 0.51),
        DrumEvent("snare", 0.5),
        DrumEvent("kick", 1.0),
        DrumEvent("kick", 1.5),
    ]
    assert kick_snare_coincidence(events) == pytest.approx(0.25)


def test_grid_phase_on_and_off_grid() -> None:
    offset = 0.04
    on_grid = [offset + 0.125 * i for i in range(10)]
    half_step = [t + 0.0625 for t in on_grid]
    assert grid_phase(on_grid, 120.0, offset).resultant == pytest.approx(1.0)
    assert grid_phase(on_grid, 120.0, offset).mean_phase == pytest.approx(0.0, abs=1e-9)
    assert abs(grid_phase(half_step, 120.0, offset).mean_phase) == pytest.approx(0.5)


def test_gap_histogram_in_sixteenths() -> None:
    hh = [DrumEvent("hihat_closed", t) for t in (0.0, 0.5, 1.0, 2.0)]
    assert gap_histogram(hh, "hihat_closed", 120.0) == {4: 2, 8: 1}
    diag = diagnose_transcription(hh, 120.0)
    assert diag.counts == {"hihat_closed": 4}
    assert diag.hihat_gaps == {4: 2, 8: 1}


def test_onset_scores_per_class() -> None:
    ref = [DrumEvent("kick", 0.0), DrumEvent("kick", 1.0), DrumEvent("snare", 0.5)]
    pred = [DrumEvent("kick", 0.02), DrumEvent("snare", 0.5), DrumEvent("snare", 2.0)]
    scores, _mae = onset_scores_per_class(ref, pred, class_names=("kick", "snare"))
    kick, snare = scores
    assert (kick.true_positives, kick.false_positives, kick.false_negatives) == (1, 0, 1)
    assert (snare.true_positives, snare.false_positives, snare.false_negatives) == (1, 1, 0)


def test_evaluate_midi_cli(tmp_path: Path) -> None:
    ref = [DrumEvent("kick", 0.0), DrumEvent("snare", 0.5), DrumEvent("hihat_closed", 0.0)]
    ref_path = tmp_path / "ref.mid"
    pred_path = tmp_path / "pred.mid"
    export_midi(ref, ref_path, 120.0)
    export_midi(ref[:2], pred_path, 120.0)
    assert main(["evaluate-midi", "--pred", str(pred_path), "--ref", str(ref_path)]) == 0
