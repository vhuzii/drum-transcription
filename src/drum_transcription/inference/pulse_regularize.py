"""Snap sparse instrument onsets onto a steady pulse and fill short gaps.

After the model detects onsets, closed hi-hat (and optionally other timekeepers)
often lands on uneven gaps because of misses and jitter. This module:

1. Estimates a dominant period in 1/16-note units from inter-onset intervals.
2. Estimates the phase of that pulse on the shared 1/16 grid (same offset as
   quantization).
3. Snaps an onset to its pulse slot only when it is within one 1/16 of it;
   other onsets stay on the ordinary 1/16 grid.
4. Optionally inserts a missing pulse slot between two pulse hits (quarter
   notes or slower only), without filling long rests.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

from drum_transcription.data.labels import DrumEvent
from drum_transcription.inference.quantization import (
    grid_index_for_timestamp,
    seconds_per_sixteenth,
)

LOGGER = logging.getLogger(__name__)

# Periods (in 1/16 steps) considered for a steady ostinato.
_PERIOD_CANDIDATES = (1, 2, 4, 8)
_DEFAULT_INSTRUMENTS = ("hihat_closed",)
_MIN_ONSETS = 4
# Faster pulses (8ths, 16ths) are too dense to guess missing hits reliably.
MIN_FILL_PERIOD = 4
# Only regularize when the estimated pulse is at least this many 1/16 steps
# (quarters). Dense 8th/16th hi-hats are left alone so the gate cannot erase them.
MIN_REGULARIZE_PERIOD = 4
# Fraction of inter-onset gaps that must be multiples of the period.
_MIN_PERIOD_GAP_FRACTION = 0.35
# Or at least this many gaps exact/double the period (sparse but clear pulse).
_MIN_PERIOD_SUPPORT_GAPS = 3
DEFAULT_FILL_MAX_GAPS = 1


def should_regularize_pulse(
    times: Sequence[float],
    bpm: float,
    *,
    offset: float = 0.0,
    period_sixteenths: int | None = None,
    min_onsets: int = _MIN_ONSETS,
) -> tuple[bool, int]:
    """Decide whether a hi-hat (etc.) stream looks like a sparse quarter pulse.

    Returns ``(apply, period_sixteenths)``. When ``period_sixteenths`` is given
    explicitly the caller wins (CLI override). Otherwise regularization is
    skipped when the auto period is denser than quarters or not supported by
    most inter-onset gaps.
    """
    if len(times) < min_onsets:
        return False, period_sixteenths or 2
    if period_sixteenths is not None:
        return True, period_sixteenths
    period = estimate_pulse_period_sixteenths(times, bpm, offset=offset)
    if period < MIN_REGULARIZE_PERIOD:
        return False, period
    indices = sorted({grid_index_for_timestamp(t, bpm, offset) for t in times})
    gaps = [b - a for a, b in pairwise(indices) if b > a]
    if not gaps:
        return False, period
    on_period = sum(1 for gap in gaps if gap % period == 0)
    exact = sum(1 for gap in gaps if gap == period or gap == 2 * period)
    if (
        on_period / len(gaps) < _MIN_PERIOD_GAP_FRACTION
        and exact < _MIN_PERIOD_SUPPORT_GAPS
    ):
        return False, period
    return True, period


def regularize_drum_pulses(
    events: Sequence[DrumEvent],
    bpm: float,
    *,
    offset: float = 0.0,
    instruments: Sequence[str] = _DEFAULT_INSTRUMENTS,
    fill_max_gaps: int = DEFAULT_FILL_MAX_GAPS,
    min_onsets: int = _MIN_ONSETS,
    period_sixteenths: int | None = None,
) -> list[DrumEvent]:
    """Return events with selected instruments snapped to a steady pulse.

    Other instruments are left unchanged. When a class has fewer than
    ``min_onsets`` hits, it is left unchanged.

    Regularization is gated: dense 8th/16th streams and uncertain periods are
    left alone (see ``should_regularize_pulse``).

    ``period_sixteenths`` forces the pulse length in 1/16 steps (``2`` = eighths,
    ``4`` = quarters). ``None`` estimates it from the onsets. ``fill_max_gaps``
    is the most missing pulse hits inserted per hole; it only applies when the
    period is at least ``MIN_FILL_PERIOD`` (quarter notes).
    """
    if fill_max_gaps < 0:
        raise ValueError(f"fill_max_gaps must be >= 0, got {fill_max_gaps}")
    if period_sixteenths is not None and period_sixteenths <= 0:
        raise ValueError(f"period_sixteenths must be positive, got {period_sixteenths}")
    keep = [event for event in events if event.instrument not in instruments]
    for name in instruments:
        class_events = [event for event in events if event.instrument == name]
        if len(class_events) < min_onsets:
            keep.extend(class_events)
            continue
        times = [event.timestamp for event in class_events]
        apply, period = should_regularize_pulse(
            times,
            bpm,
            offset=offset,
            period_sixteenths=period_sixteenths,
            min_onsets=min_onsets,
        )
        if not apply:
            LOGGER.info(
                "Pulse regularize %s: skipped (period=%s/16, dense or uncertain)",
                name,
                period,
            )
            keep.extend(class_events)
            continue
        regularized = _regularize_one_instrument(
            class_events,
            bpm,
            offset=offset,
            fill_max_gaps=fill_max_gaps,
            period_sixteenths=period,
        )
        LOGGER.info(
            "Pulse regularize %s: %s → %s onsets (period/fill applied)",
            name,
            len(class_events),
            len(regularized),
        )
        keep.extend(regularized)
    keep.sort(key=lambda event: (event.timestamp, event.instrument))
    return keep


def estimate_pulse_period_sixteenths(
    times: Sequence[float],
    bpm: float,
    *,
    offset: float = 0.0,
) -> int:
    """Return the dominant inter-onset period in 1/16-note steps."""
    indices = sorted({grid_index_for_timestamp(t, bpm, offset) for t in times})
    if len(indices) < 2:
        return 2
    gaps = [b - a for a, b in pairwise(indices) if b > a]
    if not gaps:
        return 2
    counts = Counter(gaps)
    # Exact hits on a candidate period matter most; double-gaps (one miss) help
    # confirm the same pulse. Every gap is a multiple of 1, so period=1 must not
    # win just by divisibility.
    best_period = 2
    best_score = float("-inf")
    for period in _PERIOD_CANDIDATES:
        exact = counts.get(period, 0)
        double = counts.get(2 * period, 0)
        triple = counts.get(3 * period, 0)
        score = 3.0 * exact + 1.5 * double + 0.5 * triple
        if score > best_score:
            best_score = score
            best_period = period
    if best_score <= 0:
        # Fall back to median gap snapped to the nearest candidate.
        median = sorted(gaps)[len(gaps) // 2]
        best_period = min(_PERIOD_CANDIDATES, key=lambda p: abs(p - median))
    return best_period


def estimate_pulse_phase_sixteenths(
    times: Sequence[float],
    bpm: float,
    period_sixteenths: int,
    *,
    offset: float = 0.0,
) -> int:
    """Return pulse phase as ``grid_index % period`` via circular mean."""
    if period_sixteenths <= 0:
        raise ValueError(f"period_sixteenths must be positive, got {period_sixteenths}")
    indices = [grid_index_for_timestamp(t, bpm, offset) for t in times]
    if not indices:
        return 0
    angles = [
        2.0 * math.pi * ((index % period_sixteenths) / period_sixteenths) for index in indices
    ]
    mean_sin = sum(math.sin(angle) for angle in angles) / len(angles)
    mean_cos = sum(math.cos(angle) for angle in angles) / len(angles)
    mean_angle = math.atan2(mean_sin, mean_cos)
    if mean_angle < 0:
        mean_angle += 2.0 * math.pi
    phase = round((mean_angle / (2.0 * math.pi)) * period_sixteenths) % period_sixteenths
    return phase


def _regularize_one_instrument(
    events: Sequence[DrumEvent],
    bpm: float,
    *,
    offset: float,
    fill_max_gaps: int,
    period_sixteenths: int | None = None,
) -> list[DrumEvent]:
    times = [event.timestamp for event in events]
    period = (
        period_sixteenths
        if period_sixteenths is not None
        else estimate_pulse_period_sixteenths(times, bpm, offset=offset)
    )
    phase = estimate_pulse_phase_sixteenths(times, bpm, period, offset=offset)
    step = seconds_per_sixteenth(bpm)

    velocities: dict[int, int] = {}
    pulse_indices: set[int] = set()
    for event in events:
        position = (event.timestamp - offset) / step
        index = _snap_position_to_pulse(position, period, phase)
        if index is None:
            index = round(position)
        else:
            pulse_indices.add(index)
        velocities[index] = max(velocities.get(index, 0), event.velocity)

    instrument = events[0].instrument
    if fill_max_gaps > 0 and period >= MIN_FILL_PERIOD:
        filled = _fill_short_gaps(pulse_indices, period, fill_max_gaps) - pulse_indices
        fill_velocity = round(sum(velocities.values()) / len(velocities))
        for index in filled:
            if index not in velocities:
                velocities[index] = fill_velocity
        if filled:
            LOGGER.info("Pulse fill %s: inserted %s missing pulse hits", instrument, len(filled))

    LOGGER.debug(
        "%s pulse: period=%s/16 phase=%s fill_max=%s",
        instrument,
        period,
        phase,
        fill_max_gaps,
    )
    return [
        DrumEvent(instrument, offset + index * step, velocities[index])
        for index in sorted(velocities)
        if offset + index * step >= 0
    ]


def _snap_position_to_pulse(position: float, period: int, phase: int) -> int | None:
    """Pulse index for a grid position (in 1/16 steps), or ``None`` if off-pulse.

    The onset is snapped only when it lies within one 1/16 of the nearest pulse
    slot and clearly closer to it than to the slot half a period away.
    """
    n = round((position - phase) / period)
    slot = phase + n * period
    distance = abs(position - slot)
    if distance <= 1.0 and distance < period / 2.0:
        return slot
    return None


def _fill_short_gaps(
    indices: set[int],
    period: int,
    fill_max_gaps: int,
) -> set[int]:
    """Insert missing pulse slots when the hole is at most ``fill_max_gaps`` periods."""
    ordered = sorted(indices)
    if len(ordered) < 2:
        return set(indices)
    filled = set(indices)
    for left, right in pairwise(ordered):
        distance = right - left
        if distance <= period:
            continue
        n_periods = distance // period
        if distance % period != 0:
            continue
        # n_periods == 1 → adjacent pulses; > 1 → missing in between.
        missing = n_periods - 1
        if 1 <= missing <= fill_max_gaps:
            for step_i in range(1, n_periods):
                filled.add(left + step_i * period)
    return filled
