"""Unit tests for 1/16-note grid duration and timestamp quantization."""

from __future__ import annotations

import pytest

from drum_transcription.inference.quantization import (
    grid_index_for_timestamp,
    n_sixteenth_steps,
    quantize_timestamp,
    seconds_per_sixteenth,
)


def test_seconds_per_sixteenth_at_120_bpm() -> None:
    assert seconds_per_sixteenth(120.0) == 0.125


def test_seconds_per_sixteenth_at_60_bpm() -> None:
    assert seconds_per_sixteenth(60.0) == 0.25


def test_seconds_per_sixteenth_at_100_bpm() -> None:
    assert seconds_per_sixteenth(100.0) == 0.15


def test_seconds_per_sixteenth_rejects_non_positive_bpm() -> None:
    with pytest.raises(ValueError, match="positive"):
        seconds_per_sixteenth(0)
    with pytest.raises(ValueError, match="positive"):
        seconds_per_sixteenth(-90)


def test_quantize_timestamp_on_the_grid() -> None:
    index, time = quantize_timestamp(0.5, 120.0)
    assert index == 4
    assert time == 0.5


def test_quantize_timestamp_zero() -> None:
    index, time = quantize_timestamp(0.0, 120.0)
    assert index == 0
    assert time == 0.0


def test_quantize_timestamp_rounds_to_nearest() -> None:
    # 0.13 / 0.125 = 1.04 → index 1
    index, time = quantize_timestamp(0.13, 120.0)
    assert index == 1
    assert time == pytest.approx(0.125)


def test_quantize_timestamp_formula_matches_spec() -> None:
    timestamp = 1.37
    bpm = 128.0
    step = 60.0 / bpm / 4.0
    expected_index = round(timestamp / step)
    expected_time = expected_index * step
    index, time = quantize_timestamp(timestamp, bpm)
    assert index == expected_index
    assert time == pytest.approx(expected_time)


def test_quantize_rejects_negative_timestamp() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        grid_index_for_timestamp(-0.01, 120.0)


def test_one_bar_of_four_four_has_sixteen_steps() -> None:
    # 4/4 bar at 120 BPM lasts 2.0 seconds and contains 16 sixteenth notes.
    assert n_sixteenth_steps(2.0, 120.0) == 16


def test_two_bars_have_thirty_two_steps() -> None:
    assert n_sixteenth_steps(4.0, 120.0) == 32


def test_quantize_timestamp_with_grid_offset() -> None:
    # Grid lines at 0.04, 0.165, 0.29 ... (step 0.125, offset 0.04).
    index, time = quantize_timestamp(0.30, 120.0, offset=0.04)
    assert index == 2
    assert time == pytest.approx(0.29)


def test_zero_offset_is_the_default_behaviour() -> None:
    assert quantize_timestamp(1.37, 128.0, offset=0.0) == quantize_timestamp(1.37, 128.0)


def test_events_before_first_grid_line_snap_to_index_zero() -> None:
    index, time = quantize_timestamp(0.0, 120.0, offset=0.1)
    assert index == 0
    assert time == pytest.approx(0.1)


def test_quantize_rejects_negative_offset() -> None:
    with pytest.raises(ValueError, match="offset"):
        grid_index_for_timestamp(0.5, 120.0, offset=-0.01)
