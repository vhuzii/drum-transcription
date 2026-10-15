#!/usr/bin/env python3
"""Wrapper: python scripts/train.py --config configs/baseline_cnn.yaml."""

from __future__ import annotations

import sys

from drum_transcription.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
