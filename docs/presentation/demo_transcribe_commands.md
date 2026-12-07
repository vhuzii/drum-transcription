# Демо: транскрибування 4 holdout-записів

Записи **не входили** в навчання (`WavFiles/singles/`).  
Тут саме **hit-classifier** з презентації:

- одиночні → `classify-hits` + `hit_classifier_singles.pt` (**softmax**)
- спільні → `classify-mixed-hits` + `hit_classifier_mixed.pt` (**sigmoid**)

Не плутати з `transcribe` + `best_cnn.pt` (покадрова гілка) — на одиночних вона дає набагато гірший результат.

## Підготовка

```bash
cd /Users/volodimirguzij/Projects/Uni/Major
source .venv/bin/activate
mkdir -p outputs/holdout_parse
```

## Одиночні (90 BPM, softmax)

```bash
python -m drum_transcription.cli classify-hits \
  --input WavFiles/одиночні_90bpm.wav \
  --checkpoint checkpoints/hit_classifier_singles.pt \
  --bpm 90 \
  --output-midi outputs/holdout_parse/одиночні_90bpm_singles.mid

python -m drum_transcription.cli classify-hits \
  --input WavFiles/одиночні2_90bpm.wav \
  --checkpoint checkpoints/hit_classifier_singles.pt \
  --bpm 90 \
  --output-midi outputs/holdout_parse/одиночні2_90bpm_singles.mid
```

Очікувано приблизно:
- `одиночні_90bpm` → ~103 ноти
- `одиночні2_90bpm` → ~71 нота

## Спільні (mixed, sigmoid)

```bash
python -m drum_transcription.cli classify-mixed-hits \
  --input WavFiles/110bpm.wav \
  --checkpoint checkpoints/hit_classifier_mixed.pt \
  --bpm 110 \
  --output-midi outputs/holdout_parse/110bpm_mixed.mid

python -m drum_transcription.cli classify-mixed-hits \
  --input WavFiles/untitled.wav \
  --checkpoint checkpoints/hit_classifier_mixed.pt \
  --bpm 120 \
  --output-midi outputs/holdout_parse/untitled_mixed.mid
```

## Що відкрити в DAW

| WAV | MIDI | BPM |
|---|---|---:|
| `WavFiles/одиночні_90bpm.wav` | `outputs/holdout_parse/одиночні_90bpm_singles.mid` | 90 |
| `WavFiles/одиночні2_90bpm.wav` | `outputs/holdout_parse/одиночні2_90bpm_singles.mid` | 90 |
| `WavFiles/110bpm.wav` | `outputs/holdout_parse/110bpm_mixed.mid` | 110 |
| `WavFiles/untitled.wav` | `outputs/holdout_parse/untitled_mixed.mid` | 120 |

Швидко відкрити:

```bash
open "WavFiles/одиночні_90bpm.wav" ; open "outputs/holdout_parse/одиночні_90bpm_singles.mid"
open "WavFiles/одиночні2_90bpm.wav" ; open "outputs/holdout_parse/одиночні2_90bpm_singles.mid"
open "WavFiles/110bpm.wav" ; open "outputs/holdout_parse/110bpm_mixed.mid"
open "WavFiles/untitled.wav" ; open "outputs/holdout_parse/untitled_mixed.mid"
```

## Чому раніше було добре, а через md — ні

| Команда | Checkpoint | Для чого |
|---|---|---|
| `classify-hits` | `hit_classifier_singles.pt` | одиночні, softmax ✅ |
| `classify-mixed-hits` | `hit_classifier_mixed.pt` | спільні, sigmoid ✅ |
| `transcribe` | `best_cnn.pt` | покадрова гілка ❌ для цього демо |

На `одиночні_90bpm.wav`:
- hit-classifier → **~103** ноти
- `transcribe` + `best_cnn` → лише **~20** нот
