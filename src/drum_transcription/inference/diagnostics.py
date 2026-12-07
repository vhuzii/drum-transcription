"""Reference-free diagnostics of a transcription.

Used to judge a transcription of a live take when no hand-corrected MIDI is
available: how often kicks sit on snares, how tightly onsets follow the 1/16
grid, and how evenly the hi-hat is spaced.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from drum_transcription.data.labels import DrumEvent
from drum_transcription.inference.quantization import (
    grid_index_for_timestamp,
    seconds_per_sixteenth,
)

KICK_SNARE_WINDOW_SECONDS = 0.04


@dataclass(frozen=True)
class GridPhase:
    """Circular statistics of onset positions within a 1/16 step.

    ``resultant`` is 1.0 when every onset falls at the same position in the
    step and near 0 when positions are spread evenly. ``mean_phase`` is that
    position as a fraction of the step in ``[-0.5, 0.5)``; 0 means on the grid.
    """

    resultant: float
    mean_phase: float


@dataclass
class TranscriptionDiagnostics:
    """Summary numbers for one transcription."""

    counts: dict[str, int] = field(default_factory=dict)
    kick_snare_coincidence: float = 0.0
    phase: dict[str, GridPhase] = field(default_factory=dict)
    hihat_gaps: dict[int, int] = field(default_factory=dict)


def kick_snare_coincidence(
    events: Sequence[DrumEvent],
    *,
    window_seconds: float = KICK_SNARE_WINDOW_SECONDS,
) -> float:
    """Fraction of kicks that have a snare within ``window_seconds``."""
    kicks = [e.timestamp for e in events if e.instrument == "kick"]
    snares = np.array(sorted(e.timestamp for e in events if e.instrument == "snare"))
    if not kicks or snares.size == 0:
        return 0.0
    coincident = sum(float(np.min(np.abs(snares - t))) <= window_seconds for t in kicks)
    return coincident / len(kicks)


def grid_phase(times: Sequence[float], bpm: float, offset: float = 0.0) -> GridPhase:
    """Circular mean of onset positions within a 1/16 step relative to ``offset``."""
    if not times:
        return GridPhase(0.0, 0.0)
    step = seconds_per_sixteenth(bpm)
    angles = [2.0 * math.pi * (t - offset) / step for t in times]
    mean_sin = sum(math.sin(a) for a in angles) / len(angles)
    mean_cos = sum(math.cos(a) for a in angles) / len(angles)
    resultant = math.hypot(mean_sin, mean_cos)
    mean_phase = math.atan2(mean_sin, mean_cos) / (2.0 * math.pi)
    if mean_phase >= 0.5:
        mean_phase -= 1.0
    return GridPhase(resultant, mean_phase)


def gap_histogram(
    events: Sequence[DrumEvent],
    instrument: str,
    bpm: float,
    offset: float = 0.0,
) -> dict[int, int]:
    """Counts of gaps between consecutive onsets of one class, in 1/16 steps."""
    indices = sorted(
        {
            grid_index_for_timestamp(e.timestamp, bpm, offset)
            for e in events
            if e.instrument == instrument
        }
    )
    return dict(sorted(Counter(b - a for a, b in pairwise(indices)).items()))


def diagnose_transcription(
    events: Sequence[DrumEvent],
    bpm: float,
    offset: float = 0.0,
) -> TranscriptionDiagnostics:
    """Compute all reference-free diagnostics for ``events``."""
    instruments = sorted({e.instrument for e in events})
    return TranscriptionDiagnostics(
        counts={name: sum(e.instrument == name for e in events) for name in instruments},
        kick_snare_coincidence=kick_snare_coincidence(events),
        phase={
            name: grid_phase([e.timestamp for e in events if e.instrument == name], bpm, offset)
            for name in instruments
        },
        hihat_gaps=gap_histogram(events, "hihat_closed", bpm, offset),
    )
