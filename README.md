# Automatic drum transcription

Магістерська робота: **Automatic drum transcription from audio to a quantized MIDI representation using neural networks**.

Система приймає WAV із барабанною партією та записує стандартний MIDI-файл, у якому удари прив’язані до **строгої сітки 1/16**. BPM (і фаза сітки) за замовчуванням визначаються автоматично, але їх можна задати вручну (`--bpm`). Velocity фіксована: **100**.

## Статус

Реалізовано Phase 1–8:

- квантизація 1/16 + MIDI export;
- синтетичні дані / manifests / splits;
- log-mel preprocessing;
- CNN + CRNN;
- training / evaluation / checkpoints;
- CLI `transcribe` (WAV → MIDI);
- Streamlit UI.

## Постановка задачі

**Вхід:** WAV (mono/stereo) + BPM.

**Вихід:** MIDI на сітці 1/16 + JSON з raw/quantized timestamps.

**MVP класи:** `kick`, `snare`, `hihat_closed`  
**Повний словник:** + `hihat_open`, `tom`, `crash`, `ride`

Це **multi-label** задача (`sigmoid` + `BCEWithLogitsLoss`), не softmax.

## Pipeline

```mermaid
flowchart LR
    A[Audio WAV] --> B[Resampling]
    B --> C[Log-mel spectrogram]
    C --> D[CNN / CRNN]
    D --> E[Multi-label probabilities]
    E --> F[Peak detection]
    F --> G[1/16 quantization]
    G --> H[MIDI]
```

## Встановлення

Python **3.11+** (перевірялось також на 3.13).

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,train,ui]"
```

## Швидкий старт

```bash
# 1) Синтетичний датасет + splits
python -m drum_transcription.cli generate-synthetic --n-phrases 60 --bpm 120

# 2) Навчання CNN
python -m drum_transcription.cli train --config configs/baseline_cnn.yaml

# 3) Навчання CRNN (після CNN)
python -m drum_transcription.cli train --config configs/crnn.yaml

# 4) Оцінка
python -m drum_transcription.cli evaluate \
  --config configs/baseline_cnn.yaml \
  --checkpoint runs/<run>/best_model.pt \
  --split test

# 5) Транскрибування (BPM і зсув сітки визначаються автоматично)
python -m drum_transcription.cli transcribe \
  --input path/to/drums.wav \
  --checkpoint runs/<run>/best_model.pt \
  --output-midi outputs/example.mid \
  --output-events outputs/example_events.json
# вручну: додайте --bpm 120 (за замовчуванням сітка тоді починається з 0 с;
# --grid-offset auto або --grid-offset 0.08 змінює це)

# Лише оцінка темпу (модель не потрібна)
python -m drum_transcription.cli estimate-tempo --input path/to/drums.wav

# 6) Streamlit UI
streamlit run app/streamlit_app.py
```

Повне порівняння CNN vs CRNN на 200 фразах:

```bash
python scripts/compare_cnn_crnn.py
# → results/cnn_vs_crnn.md
```

### Останні результати (synthetic, 200 phrases, test)

| Model | Macro F1 | Micro F1 | Simultaneous F1 |
| --- | ---: | ---: | ---: |
| CNN | **0.740** | 0.734 | 0.911 |
| CRNN | 0.708 | 0.704 | **0.926** |

Деталі: [results/cnn_vs_crnn.md](results/cnn_vs_crnn.md). Чекпоінти: `checkpoints/best_cnn.pt`, `checkpoints/best_crnn.pt`.

Скопіюйте `best_model.pt` у `checkpoints/best_model.pt`, якщо хочете шлях за замовчуванням у UI.

## MIDI mapping (General MIDI)

| Клас | Note |
| --- | --- |
| kick | 36 |
| snare | 38 |
| hihat_closed | 42 |
| hihat_open | 46 |
| tom | 45 |
| crash | 49 |
| ride | 51 |

Channel 9 (DAW: 10), velocity 100, note length 80 ms.

## Структура

```text
src/drum_transcription/
  audio/          loading, log-mel, augmentation
  data/           labels, dataset, manifests, splits, synthetic
  models/         cnn, crnn, registry
  training/       trainer, losses, metrics, checkpointing
  inference/      predictor, postprocessing, quantization
  midi/           exporter
  services/       transcription_service (CLI + UI)
  visualization/  plots
app/streamlit_app.py
configs/
```

## Дані

Див. [data/README.md](data/README.md).

**Калібрування під ваш kit (one-shots → автомікс → fine-tune):**

```text
data/raw/my_kit/kick/*.wav
data/raw/my_kit/snare/*.wav
data/raw/my_kit/hihat_closed/*.wav
```

Довжина WAV **не мусить** бути однаковою. Одночасні удари мікшуються автоматично.  
Тиша перед ударом і майже нечутний хвіст **обрізаються автоматично** (інакше мітки фраз зсуваються
відносно звуку на довжину тиші); вимкнути можна прапором `--no-trim`.  
Якщо `my_kit` порожній — `calibrate-kit` навчає на процедурних ударах (без ваших записів).

```bash
drum-transcription calibrate-kit --inspect-only
drum-transcription calibrate-kit --checkpoint runs/<run>/best_model.pt
# або без --checkpoint → train з нуля на згенерованих фразах
```

Інструкція запису: [data/raw/my_kit/README.md](data/raw/my_kit/README.md).

Службовий банк: `data/raw/one_shots/<class>/` (`generate-synthetic` додає процедурні, якщо порожньо).

Split **за `recording_id`**: 70% / 15% / 15%.

## Метрики

Per-class / macro / micro F1, exact-match, grid accuracy, onset F1 (tolerance), MAE timing, F1 для одночасних ударів.  
Frame accuracy **не** є головною метрикою.

Thresholds підбираються на **validation**, зберігаються в checkpoint.

## Відтворюваність

Кожен run:

```text
runs/<model>_<timestamp>/
  config.yaml
  environment.json
  metrics.json
  class_thresholds.json
  training_history.csv
  best_model.pt
  last_model.pt
  plots/
```

## Тести

```bash
python -m ruff check src tests scripts app
python -m ruff format --check src tests scripts app
python -m pytest
```

Приймальне тестування програмної частини магістерської (чеклист ЛНУ + e2e):

```bash
python scripts/thesis_acceptance_test.py
python -m pytest tests/test_thesis_acceptance.py -q
```

Підготовка до захисту (питання комісії, чи потрібні дані, документи ЛНУ):  
[docs/lnu_defense_prep.md](docs/lnu_defense_prep.md).

## Обмеження

- авто-BPM дає один сталий темп на файл і фазу сітки 1/16 (такт/«раз» не визначається); для дуже
  розріджених ритмів можливе подвоєння/половинення темпу (ноти за часом збігаються) — тоді задайте `--bpm`;
- velocity завжди 100;
- MVP за замовчуванням — 3 класи;
- калібрування на one-shots адаптує **тембр**, але не живий bleed/кімнату; для сильної оцінки додайте E-GMD / Groove MIDI або кілька живих фраз як слуховий тест.

## Ліцензії датасетів

- [E-GMD](https://magenta.tensorflow.org/datasets/e-gmd)
- [Groove MIDI](https://magenta.tensorflow.org/datasets/groove)
- [StemGMD](https://github.com/magenta/stemgmd)
