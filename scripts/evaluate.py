#!/usr/bin/env python3
"""Wrapper: python scripts/evaluate.py --config configs/baseline_cnn.yaml."""

from __future__ import annotations

import sys

from drum_transcription.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
