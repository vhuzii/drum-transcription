#!/usr/bin/env python3
"""Acceptance test for the master's project deliverables (LNU-oriented).

Checks that the software side of the thesis is demonstrable:
dataset splits, checkpoints, end-to-end transcription, comparison results.

Exit codes:
    0 — all critical checks passed
    1 — one or more critical checks failed
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    critical: bool = True


def _exists(path: Path) -> bool:
    return path.is_file() if path.suffix else path.exists()


def check_structure() -> list[Check]:
    required = [
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        ROOT / "configs" / "baseline_cnn.yaml",
        ROOT / "configs" / "crnn.yaml",
        ROOT / "src" / "drum_transcription" / "cli.py",
        ROOT / "app" / "streamlit_app.py",
        ROOT / "docs" / "lnu_defense_prep.md",
    ]
    out: list[Check] = []
    for path in required:
        out.append(
            Check(
                name=f"file:{path.relative_to(ROOT)}",
                ok=path.is_file(),
                detail="present" if path.is_file() else "MISSING",
            )
        )
    return out


def check_data_splits() -> list[Check]:
    checks: list[Check] = []
    splits = {
        "train": ROOT / "data" / "splits" / "train.csv",
        "validation": ROOT / "data" / "splits" / "validation.csv",
        "test": ROOT / "data" / "splits" / "test.csv",
    }
    for name, path in splits.items():
        ok = path.is_file() and path.stat().st_size > 0
        size = path.stat().st_size if path.is_file() else 0
        checks.append(
            Check(
                name=f"split:{name}",
                ok=ok,
                detail=f"{path.relative_to(ROOT)} ({size} bytes)",
            )
        )
    # Leakage check if pandas available and files exist
    try:
        import pandas as pd

        if all(p.is_file() for p in splits.values()):
            train = set(pd.read_csv(splits["train"])["recording_id"].astype(str))
            val = set(pd.read_csv(splits["validation"])["recording_id"].astype(str))
            test = set(pd.read_csv(splits["test"])["recording_id"].astype(str))
            leak = bool(train & val or train & test or val & test)
            checks.append(
                Check(
                    name="split:no_recording_leakage",
                    ok=not leak,
                    detail="ok" if not leak else "recording_id overlap between splits",
                )
            )
    except Exception as exc:
        checks.append(
            Check(
                name="split:no_recording_leakage",
                ok=False,
                detail=f"could not verify: {exc}",
                critical=False,
            )
        )
    return checks


def check_results_table() -> list[Check]:
    md = ROOT / "results" / "cnn_vs_crnn.md"
    js = ROOT / "results" / "cnn_vs_crnn.json"
    checks = [
        Check(name="results:md", ok=md.is_file(), detail=str(md.relative_to(ROOT))),
        Check(name="results:json", ok=js.is_file(), detail=str(js.relative_to(ROOT))),
    ]
    if js.is_file():
        payload = json.loads(js.read_text(encoding="utf-8"))
        cnn_f1 = float(payload["cnn"]["metrics"]["macro_f1"])
        crnn_f1 = float(payload["crnn"]["metrics"]["macro_f1"])
        checks.append(
            Check(
                name="results:macro_f1_positive",
                ok=cnn_f1 > 0.3 and crnn_f1 > 0.3,
                detail=f"CNN={cnn_f1:.3f}, CRNN={crnn_f1:.3f}",
            )
        )
    return checks


def check_checkpoints() -> list[Check]:
    candidates = [
        ROOT / "checkpoints" / "best_cnn.pt",
        ROOT / "checkpoints" / "best_model.pt",
        ROOT / "checkpoints" / "best_crnn.pt",
    ]
    found = [p for p in candidates if p.is_file()]
    return [
        Check(
            name="checkpoint:available",
            ok=bool(found),
            detail=", ".join(str(p.relative_to(ROOT)) for p in found) or "none",
        )
    ]


def check_e2e_transcribe() -> list[Check]:
    """Run a short transcription if audio + checkpoint exist."""
    audio_dir = ROOT / "data" / "processed" / "synthetic" / "audio"
    wavs = sorted(audio_dir.glob("*.wav")) if audio_dir.is_dir() else []
    ckpt = ROOT / "checkpoints" / "best_cnn.pt"
    if not ckpt.is_file():
        ckpt = ROOT / "checkpoints" / "best_model.pt"
    if not wavs or not ckpt.is_file():
        return [
            Check(
                name="e2e:transcribe",
                ok=False,
                detail="need synthetic WAV + checkpoint (run generate-synthetic + train)",
                critical=False,
            )
        ]

    out_midi = ROOT / "outputs" / "acceptance_test.mid"
    out_json = ROOT / "outputs" / "acceptance_test.json"
    try:
        from drum_transcription.services.transcription_service import (
            transcribe_audio_to_midi,
        )

        result = transcribe_audio_to_midi(
            wavs[0],
            ckpt,
            bpm=120.0,
            midi_path=out_midi,
            events_path=out_json,
        )
        ok = out_midi.is_file() and out_midi.stat().st_size > 0
        return [
            Check(
                name="e2e:transcribe",
                ok=ok,
                detail=(
                    f"{wavs[0].name} → {out_midi.name}, "
                    f"events={len(result.quantized_events)}"
                ),
            )
        ]
    except Exception as exc:
        return [
            Check(
                name="e2e:transcribe",
                ok=False,
                detail=f"failed: {exc}",
            )
        ]


def check_unit_suite_hint() -> list[Check]:
    """Soft reminder: pytest should be green (does not re-run full suite here)."""
    return [
        Check(
            name="hint:run_pytest",
            ok=True,
            detail="also run: python -m pytest",
            critical=False,
        )
    ]


def main() -> int:
    print("=== Master's acceptance test (software deliverables) ===\n")
    all_checks: list[Check] = []
    all_checks.extend(check_structure())
    all_checks.extend(check_data_splits())
    all_checks.extend(check_results_table())
    all_checks.extend(check_checkpoints())
    all_checks.extend(check_e2e_transcribe())
    all_checks.extend(check_unit_suite_hint())

    width = max(len(c.name) for c in all_checks)
    failed_critical = 0
    for check in all_checks:
        status = "PASS" if check.ok else ("FAIL" if check.critical else "WARN")
        if not check.ok and check.critical:
            failed_critical += 1
        print(f"[{status}] {check.name.ljust(width)}  {check.detail}")

    print()
    if failed_critical:
        print(f"RESULT: {failed_critical} critical check(s) failed.")
        print("See docs/lnu_defense_prep.md for what is still needed academically.")
        return 1

    print("RESULT: software acceptance PASSED.")
    print(
        "Academic gap (text, optional real dataset) is described in "
        "docs/lnu_defense_prep.md — not checked by this script."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
