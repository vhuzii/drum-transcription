"""1/16-note rhythmic grid and timestamp quantization.

The first version of the system always snaps onsets to a strict sixteenth-note
grid derived from a user-provided BPM:

    seconds_per_sixteenth = 60.0 / bpm / 4.0
    grid_index = round(timestamp / seconds_per_sixteenth)
    quantized_time = grid_index * seconds_per_sixteenth
"""

from __future__ import annotations


def seconds_per_sixteenth(bpm: float) -> float:
    """Return the duration of one 1/16-note in seconds.

    A quarter note lasts ``60 / bpm`` seconds; a sixteenth is one quarter of that.

    Args:
        bpm: Tempo in beats per minute. Must be strictly positive.

    Returns:
        Length of one sixteenth-note in seconds.

    Raises:
        ValueError: If ``bpm`` is not strictly positive.
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    return 60.0 / bpm / 4.0


def grid_index_for_timestamp(timestamp: float, bpm: float) -> int:
    """Return the nearest 1/16-note index for ``timestamp``.

    Uses Python's ``round()`` (banker's rounding on exact halves) as specified
    by the project formula ``round(timestamp / seconds_per_sixteenth)``.

    Args:
        timestamp: Onset time in seconds from the start of the file. Must be >= 0.
        bpm: Tempo in beats per minute.

    Returns:
        Integer grid index, where 0 is the first sixteenth of the file.

    Raises:
        ValueError: If ``timestamp`` is negative or ``bpm`` is not positive.
    """
    if timestamp < 0:
        raise ValueError(f"timestamp must be non-negative, got {timestamp}")
    step = seconds_per_sixteenth(bpm)
    return round(timestamp / step)


def quantize_timestamp(timestamp: float, bpm: float) -> tuple[int, float]:
    """Snap a timestamp to the nearest 1/16-note.

    Args:
        timestamp: Onset time in seconds from the start of the file.
        bpm: Tempo in beats per minute.

    Returns:
        ``(grid_index, quantized_time)`` where
        ``quantized_time = grid_index * seconds_per_sixteenth(bpm)``.
    """
    index = grid_index_for_timestamp(timestamp, bpm)
    quantized_time = index * seconds_per_sixteenth(bpm)
    return index, quantized_time


def n_sixteenth_steps(duration_seconds: float, bpm: float) -> int:
    """Return the number of 1/16 slots covering the half-open interval ``[0, duration)``.

    An event whose quantized time equals ``duration_seconds`` belongs to the next
    bar and is outside this interval. For a 4/4 bar at 120 BPM this yields 16 steps.

    Args:
        duration_seconds: Clip length in seconds. Must be >= 0.
        bpm: Tempo in beats per minute.

    Returns:
        Number of grid cells. Zero for a zero-length clip.

    Raises:
        ValueError: If ``duration_seconds`` is negative.
    """
    if duration_seconds < 0:
        raise ValueError(f"duration_seconds must be non-negative, got {duration_seconds}")
    step = seconds_per_sixteenth(bpm)
    return round(duration_seconds / step)
