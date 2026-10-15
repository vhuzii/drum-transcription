# CNN vs CRNN — comparison (synthetic drums)

**Dataset:** 200 synthetic 2-bar phrases @ 120.0 BPM, classes kick / snare / hihat_closed.
**Split:** 70% / 15% / 15% by `recording_id` (no leakage).
**Test metrics** after training up to 25 epochs (early stopping patience=8).

## Summary

| Model | Macro F1 | Micro F1 | Exact-match | Simultaneous F1 | Train time (min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.740 | 0.734 | 0.975 | 0.911 | 0.6 |
| CRNN | 0.708 | 0.704 | 0.972 | 0.926 | 1.6 |

## Per-class F1 (test)

### CNN

| Class | Precision | Recall | F1 | Support (frames) |
| --- | ---: | ---: | ---: | ---: |
| kick | 0.647 | 0.846 | 0.733 | 266 |
| snare | 0.701 | 0.873 | 0.777 | 102 |
| hihat_closed | 0.627 | 0.815 | 0.709 | 157 |

### CRNN

| Class | Precision | Recall | F1 | Support (frames) |
| --- | ---: | ---: | ---: | ---: |
| kick | 0.576 | 0.880 | 0.696 | 266 |
| snare | 0.610 | 0.873 | 0.718 | 102 |
| hihat_closed | 0.598 | 0.873 | 0.710 | 157 |

## Runs

- CNN: `runs/baseline_cnn_2026-09-26_131033`
- CRNN: `runs/crnn_2026-09-26_131118`
- Machine-readable: `results/cnn_vs_crnn.json`

## Notes for the thesis

1. Frame accuracy is **not** the primary metric (empty frames dominate).
2. CRNN adds a bidirectional GRU over CNN features for temporal context.
3. These numbers are a **reproducible synthetic baseline**.
   Repeat on E-GMD / Groove MIDI after placing them in `data/raw/`.
4. Velocity is fixed at 100; BPM is given (no auto-tempo).

## Winner (by macro F1)

**CNN** (macro F1 0.740).
