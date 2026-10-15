"""Shared constants for automatic drum transcription.

MIDI note numbers follow the General MIDI Level 1 Percussion Key Map.
Channel ``9`` is the 0-based percussion channel (displayed as channel 10 in DAWs).
"""

from __future__ import annotations

from typing import Final

DRUM_CLASSES: Final[tuple[str, ...]] = (
    "kick",
    "snare",
    "hihat_closed",
    "hihat_open",
    "tom",
    "crash",
    "ride",
)

MVP_DRUM_CLASSES: Final[tuple[str, ...]] = (
    "kick",
    "snare",
    "hihat_closed",
)

DRUM_MIDI_MAP: Final[dict[str, int]] = {
    "kick": 36,
    "snare": 38,
    "hihat_closed": 42,
    "hihat_open": 46,
    "tom": 45,
    "crash": 49,
    "ride": 51,
}

MIDI_PITCH_TO_DRUM: Final[dict[int, str]] = {pitch: name for name, pitch in DRUM_MIDI_MAP.items()}

DEFAULT_VELOCITY: Final[int] = 100
MIDI_DRUM_CHANNEL: Final[int] = 9
DEFAULT_NOTE_DURATION_SECONDS: Final[float] = 0.08
SIXTEENTH_SUBDIVISION: Final[int] = 16
DEFAULT_BPM: Final[float] = 120.0
DEFAULT_THRESHOLD: Final[float] = 0.5

DEFAULT_SAMPLE_RATE: Final[int] = 22050
DEFAULT_N_FFT: Final[int] = 1024
DEFAULT_HOP_LENGTH: Final[int] = 256
DEFAULT_N_MELS: Final[int] = 128
DEFAULT_F_MIN: Final[float] = 20.0
DEFAULT_F_MAX: Final[float] = 11025.0

TRAIN_SPLIT_RATIO: Final[float] = 0.70
VAL_SPLIT_RATIO: Final[float] = 0.15
TEST_SPLIT_RATIO: Final[float] = 0.15
