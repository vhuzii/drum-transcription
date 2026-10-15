#!/usr/bin/env python3
"""Wrapper: python scripts/transcribe.py --input audio/example.wav ..."""

from __future__ import annotations

import sys

from drum_transcription.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["transcribe", *sys.argv[1:]]))
