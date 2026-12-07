"""Drum event types and multi-hot target matrices.

Targets are onset-based: a cell is 1 if that instrument has a quantized onset
on that 1/16 slot. Several instruments may be active on the same slot
(multi-label / multi-hot). Same-instrument duplicates on one slot collapse to 1.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from drum_transcription.constants import DEFAULT_VELOCITY, DRUM_CLASSES, MVP_DRUM_CLASSES
from drum_transcription.inference.quantization import (
    DEFAULT_LIVE_LABEL_SNAP_SECONDS,
    GridOffset,
    n_sixteenth_steps,
    quantize_timestamp,
    seconds_per_sixteenth,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DrumEvent:
    """A single unquantized drum onset."""

    instrument: str
    timestamp: float
    velocity: int = DEFAULT_VELOCITY
    confidence: float | None = None  # model sigmoid at the peak, if available

    def __post_init__(self) -> None:
        if self.instrument not in DRUM_CLASSES:
            raise ValueError(
                f"Unknown instrument '{self.instrument}'. Allowed: {list(DRUM_CLASSES)}"
            )
        if self.timestamp < 0:
            raise ValueError(f"timestamp must be non-negative, got {self.timestamp}")
        if not 1 <= self.velocity <= 127:
            raise ValueError(f"velocity must be in [1, 127], got {self.velocity}")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


def snap_events_near_grid(
    events: Sequence[DrumEvent],
    bpm: float,
    *,
    offset: GridOffset = 0.0,
    max_snap_seconds: float = DEFAULT_LIVE_LABEL_SNAP_SECONDS,
) -> list[DrumEvent]:
    """Snap onsets to the 1/16 grid only when they already lie near a slot.

    Used for live training labels edited in a DAW: notes within
    ``max_snap_seconds`` of a grid line are moved onto it; farther notes keep
    their raw times so real off-grid attacks are not forced onto empty slots.
    ``max_snap_seconds <= 0`` disables snapping and returns a copy of ``events``.
    """
    if max_snap_seconds < 0:
        raise ValueError(f"max_snap_seconds must be >= 0, got {max_snap_seconds}")
    if max_snap_seconds == 0:
        return list(events)
    snapped: list[DrumEvent] = []
    for event in events:
        _index, slot = quantize_timestamp(event.timestamp, bpm, offset)
        if abs(event.timestamp - slot) <= max_snap_seconds:
            snapped.append(
                DrumEvent(
                    event.instrument,
                    max(0.0, slot),
                    event.velocity,
                    confidence=event.confidence,
                )
            )
        else:
            snapped.append(event)
    snapped.sort(key=lambda item: (item.timestamp, item.instrument))
    return snapped


@dataclass(frozen=True, slots=True)
class QuantizedDrumEvent:
    """A drum onset snapped to the 1/16 grid, with the original time retained."""

    instrument: str
    grid_index: int
    timestamp: float
    raw_timestamp: float
    velocity: int = DEFAULT_VELOCITY

    def __post_init__(self) -> None:
        if self.instrument not in DRUM_CLASSES:
            raise ValueError(
                f"Unknown instrument '{self.instrument}'. Allowed: {list(DRUM_CLASSES)}"
            )
        if self.grid_index < 0:
            raise ValueError(f"grid_index must be non-negative, got {self.grid_index}")
        if self.timestamp < 0 or self.raw_timestamp < 0:
            raise ValueError("timestamps must be non-negative")
        if not 1 <= self.velocity <= 127:
            raise ValueError(f"velocity must be in [1, 127], got {self.velocity}")

    def to_drum_event(self, *, use_quantized_time: bool = True) -> DrumEvent:
        """Convert back to an untyped onset, using quantized or raw time."""
        time = self.timestamp if use_quantized_time else self.raw_timestamp
        return DrumEvent(self.instrument, time, self.velocity)


def quantize_events(
    events: Sequence[DrumEvent],
    bpm: float,
    offset: GridOffset = 0.0,
    *,
    soft: bool = False,
    max_snap_fraction: float = 0.35,
) -> list[QuantizedDrumEvent]:
    """Quantize a sequence of onsets to the nearest 1/16-note.

    Simultaneous hits of *different* instruments are preserved as separate events
    that share the same ``grid_index``. Hits of the *same* instrument that land
    on the same slot are collapsed later when building a multi-hot matrix.

    ``offset`` is the time (seconds) of grid line 0, or a callable ``offset(t)``
    for a slowly drifting live grid; see ``quantize_timestamp``.

    Default is hard snap (product output is a 1/16 MIDI grid). With
    ``soft=True``, an onset snaps only when it lies within
    ``max_snap_fraction`` of a 1/16 step; farther onsets keep their raw time in
    ``timestamp`` so ambiguous detections are not forced onto the wrong cell.
    ``grid_index`` is always the nearest slot.
    """
    if not 0.0 < max_snap_fraction <= 1.0:
        raise ValueError(f"max_snap_fraction must be in (0, 1], got {max_snap_fraction}")
    step = seconds_per_sixteenth(bpm)
    max_snap = max_snap_fraction * step
    quantized: list[QuantizedDrumEvent] = []
    for event in events:
        index, slot = quantize_timestamp(event.timestamp, bpm, offset)
        if soft and abs(event.timestamp - slot) > max_snap:
            time = event.timestamp
        else:
            time = slot
        quantized.append(
            QuantizedDrumEvent(
                instrument=event.instrument,
                grid_index=index,
                timestamp=max(0.0, time),
                raw_timestamp=event.timestamp,
                velocity=event.velocity,
            )
        )
    return quantized


def collapse_slot_duplicates(
    events: Sequence[QuantizedDrumEvent],
) -> list[QuantizedDrumEvent]:
    """Keep at most one onset per ``(instrument, grid_index)``.

    Different instruments on the same slot are preserved (kick+hh stacks). When
    the same instrument lands twice on one slot, the earliest ``raw_timestamp``
    is kept — that is usually the true attack, and later detections are tails
    or refine collisions. Output is sorted by quantized time, then instrument.
    """
    best: dict[tuple[str, int], QuantizedDrumEvent] = {}
    for event in events:
        key = (event.instrument, event.grid_index)
        previous = best.get(key)
        if previous is None or event.raw_timestamp < previous.raw_timestamp:
            best[key] = event
    collapsed = list(best.values())
    collapsed.sort(key=lambda item: (item.timestamp, item.instrument, item.grid_index))
    return collapsed


def events_to_multihot(
    events: Sequence[DrumEvent | QuantizedDrumEvent],
    bpm: float,
    *,
    duration_seconds: float | None = None,
    class_names: Sequence[str] | None = None,
    offset: GridOffset = 0.0,
) -> np.ndarray:
    """Convert onsets to a binary multi-hot matrix of shape ``[n_steps, n_classes]``.

    Args:
        events: Raw or already quantized onsets.
        bpm: Tempo used for the 1/16 grid.
        duration_seconds: If given, the matrix covers ``[0, duration)`` (measured
            from the start of the file, so the grid covers ``[offset, duration)``).
            Events that quantize outside that interval are dropped. If omitted, the
            matrix grows to include the last event.
        class_names: Column order. Defaults to the full seven-class vocabulary.
            Instruments not in this list are ignored (so an MVP 3-class experiment
            can consume MIDI that also contains crash/ride).
        offset: Time (seconds) of grid line 0, or a callable ``offset(t)``.
            Defaults to the start of the file.

    Returns:
        ``float32`` array with values in ``{0.0, 1.0}``.
    """
    from drum_transcription.inference.quantization import resolve_grid_offset

    names = tuple(class_names) if class_names is not None else DRUM_CLASSES
    name_to_index = {name: index for index, name in enumerate(names)}
    raw_events = [_as_drum_event(event) for event in events]
    quantized = quantize_events(raw_events, bpm, offset)

    if duration_seconds is None:
        max_index = max((item.grid_index for item in quantized), default=-1)
        n_steps = max_index + 1
    else:
        phase0 = resolve_grid_offset(offset, 0.0)
        n_steps = n_sixteenth_steps(max(0.0, duration_seconds - phase0), bpm)

    target = np.zeros((n_steps, len(names)), dtype=np.float32)
    for item in quantized:
        column = name_to_index.get(item.instrument)
        if column is None:
            LOGGER.debug("Skipping instrument %s (not in class list)", item.instrument)
            continue
        if 0 <= item.grid_index < n_steps:
            target[item.grid_index, column] = 1.0
    return target


def multihot_to_events(
    target: np.ndarray,
    bpm: float,
    *,
    class_names: Sequence[str] | None = None,
    velocity: int = DEFAULT_VELOCITY,
    offset: float = 0.0,
) -> list[QuantizedDrumEvent]:
    """Inverse of ``events_to_multihot`` for a binary grid.

    Each 1 in the matrix becomes one quantized event. This is the representation
    used later when converting model predictions (after thresholding) to MIDI.
    ``offset`` is the time (seconds) of grid line 0.
    """
    if target.ndim != 2:
        raise ValueError(f"target must be 2-D [time, classes], got shape {target.shape}")
    names = tuple(class_names) if class_names is not None else DRUM_CLASSES
    if target.shape[1] != len(names):
        raise ValueError(f"target has {target.shape[1]} classes, but class_names has {len(names)}")

    step = seconds_per_sixteenth(bpm)
    events: list[QuantizedDrumEvent] = []
    n_steps, n_classes = target.shape
    for grid_index in range(n_steps):
        for class_index in range(n_classes):
            if target[grid_index, class_index] > 0:
                timestamp = offset + grid_index * step
                events.append(
                    QuantizedDrumEvent(
                        instrument=names[class_index],
                        grid_index=grid_index,
                        timestamp=timestamp,
                        raw_timestamp=timestamp,
                        velocity=velocity,
                    )
                )
    return events


def class_index(name: str, class_names: Sequence[str] | None = None) -> int:
    """Return the column index of ``name`` in the target matrix."""
    names = tuple(class_names) if class_names is not None else MVP_DRUM_CLASSES
    try:
        return names.index(name)
    except ValueError as exc:
        raise ValueError(f"Unknown class '{name}' in {list(names)}") from exc


def _as_drum_event(event: DrumEvent | QuantizedDrumEvent) -> DrumEvent:
    if isinstance(event, QuantizedDrumEvent):
        return event.to_drum_event(use_quantized_time=False)
    return event
