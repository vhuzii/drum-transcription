"""Steady-pulse regularization for rhythmic instruments (hi-hat)."""

from __future__ import annotations

from drum_transcription.data.labels import DrumEvent
from drum_transcription.inference.pulse_regularize import (
    estimate_pulse_period_sixteenths,
    estimate_pulse_phase_sixteenths,
    regularize_drum_pulses,
)


def test_estimate_period_prefers_eighths_at_120() -> None:
    # Uneven eighths with some double gaps (missed hits).
    times = [0.0, 0.25, 0.50, 1.00, 1.25, 1.50, 1.75, 2.25, 2.50]
    assert estimate_pulse_period_sixteenths(times, 120.0) == 2


def test_estimate_phase_on_offbeat_eighths() -> None:
    # Hits on odd 16ths: 1, 3, 5, … → phase 1 with period 2.
    times = [0.125, 0.375, 0.625, 0.875, 1.125]
    period = estimate_pulse_period_sixteenths(times, 120.0)
    phase = estimate_pulse_phase_sixteenths(times, 120.0, period)
    assert period == 2
    assert phase == 1


def test_regularize_snaps_without_fill_by_default() -> None:
    bpm = 120.0
    raw_hh = [0.02, 0.27, 0.48, 1.27, 1.52, 1.74]
    events = [DrumEvent("hihat_closed", t) for t in raw_hh]
    events.append(DrumEvent("kick", 0.0))

    # Explicit period=2 (eighths): auto gate would skip dense streams.
    out = regularize_drum_pulses(events, bpm, fill_max_gaps=0, period_sixteenths=2)
    hh = sorted(e.timestamp for e in out if e.instrument == "hihat_closed")
    assert len(hh) == len(raw_hh)
    # All on the 1/8 grid (multiples of 0.25).
    assert all(abs((t / 0.25) - round(t / 0.25)) < 1e-6 for t in hh)


def test_regularize_never_fills_eighths() -> None:
    raw_hh = [0.02, 0.27, 0.48, 1.27, 1.52, 1.74]
    events = [DrumEvent("hihat_closed", t) for t in raw_hh]
    out = regularize_drum_pulses(events, 120.0, fill_max_gaps=2, period_sixteenths=2)
    assert sum(e.instrument == "hihat_closed" for e in out) == len(raw_hh)


def test_regularize_skips_dense_auto_period() -> None:
    # Eighth-note stream: auto period=2 < quarters → leave unchanged.
    raw_hh = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
    events = [DrumEvent("hihat_closed", t) for t in raw_hh]
    out = regularize_drum_pulses(events, 120.0, fill_max_gaps=1)
    hh = sorted(e.timestamp for e in out if e.instrument == "hihat_closed")
    assert hh == raw_hh


def test_regularize_fills_one_missing_quarter_only() -> None:
    # Quarters at 120 BPM; 1.5 is missing (one hole), 3.5 and 4.0 are missing (two).
    raw_hh = [0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.5, 5.0]
    events = [DrumEvent("hihat_closed", t) for t in raw_hh]
    out = regularize_drum_pulses(events, 120.0)
    hh = sorted(round(e.timestamp, 5) for e in out if e.instrument == "hihat_closed")
    assert hh == sorted([*raw_hh, 1.5])


def test_regularize_keeps_off_pulse_notes_on_sixteenth_grid() -> None:
    offset = 0.043
    quarters = [offset + 0.5 * i for i in range(8)]
    late = offset + 2.0 + 0.06  # within 1/16 of the pulse slot at 2.0
    offbeat = offset + 3.25  # an eighth between quarters: half a period away
    events = [DrumEvent("hihat_closed", t) for t in quarters if abs(t - (offset + 2.0)) > 1e-9]
    events += [DrumEvent("hihat_closed", late), DrumEvent("hihat_closed", offbeat)]
    out = regularize_drum_pulses(events, 120.0, offset=offset, fill_max_gaps=0)
    hh = sorted(round(e.timestamp, 5) for e in out if e.instrument == "hihat_closed")
    assert round(offset + 2.0, 5) in hh
    assert round(offbeat, 5) in hh
    assert len(hh) == len(events)


def test_regularize_skips_sparse_class() -> None:
    events = [
        DrumEvent("hihat_closed", 0.0),
        DrumEvent("hihat_closed", 0.5),
        DrumEvent("kick", 0.0),
    ]
    out = regularize_drum_pulses(events, 120.0, min_onsets=4)
    hh = [e for e in out if e.instrument == "hihat_closed"]
    assert len(hh) == 2
