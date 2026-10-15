#!/usr/bin/env python3
"""Wrapper: python scripts/prepare_dataset.py → drum-transcription prepare-data."""

from __future__ import annotations

import sys

from drum_transcription.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare-data", *sys.argv[1:]]))
