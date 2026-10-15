# Дані для automatic drum transcription

Цей каталог **не призначений для коміту аудіо**. Git ігнорує WAV/MP3/MIDI-корпуси.

## Куди класти файли

```text
data/
  raw/
    my_kit/                 # ← ВАШІ one-shots для калібрування
      kick/
      snare/
      hihat_closed/
      hihat_open/           # опційно
      tom/
      crash/
      ride/
      README.md             # детальна інструкція запису
    one_shots/              # службовий банк (процедурний / спільний)
      kick/
      snare/
      ...
    egmd/                   # E-GMD (після розпакування)
    groove_midi/            # Groove MIDI Dataset
    stemgmd/                # StemGMD
  processed/
    kit_calibrated/         # автозмішані фрази з my_kit (або procedural)
    synthetic/              # загальна синтетика
  manifests/
  splits/
    kit_calibrated/         # train/validation/test для calibrate-kit
```

## Особистий kit (`data/raw/my_kit/`) — основний шлях калібрування

Покладіть короткі WAV (**один удар = один файл**) у теку класу:

```text
data/raw/my_kit/kick/kick_soft.wav
data/raw/my_kit/kick/kick_hard.wav
data/raw/my_kit/snare/snare_01.wav
data/raw/my_kit/hihat_closed/hh_01.wav
```

| Правило | Деталі |
| --- | --- |
| Клас | з **назви теки**, не з імені файлу |
| Довжина | **може відрізнятися** між файлами — це очікувано |
| Канали / fs | mono або stereo, будь-яка частота (ресемпл у пайплайні) |
| Одночасні удари | **не обов’язково** записувати вручну — `calibrate-kit` мікшує kick+snare+hh сам |
| Порожній kit | навчання все одно йде на процедурних ударах (без запису в `my_kit/`) |

Рекомендація: 8–15 варіантів на MVP-клас. Детальніше: [raw/my_kit/README.md](raw/my_kit/README.md).

```bash
drum-transcription calibrate-kit --inspect-only
drum-transcription calibrate-kit --checkpoint runs/<run>/best_model.pt
# без --checkpoint → train з нуля на згенерованих фразах
```

## One-shot семпли (`data/raw/one_shots/`)

Спільний/процедурний банк для `generate-synthetic` і `prepare-data`. Якщо семплів немає, генеруються процедурні WAV (`*_proc_*.wav`).

```text
path,class,source,recording_id,license
```

## Повні барабанні фрази

Для датасетів із MIDI-анотаціями (E-GMD, Groove MIDI) маніфест фраз має колонки:

```text
audio_path,midi_path,bpm,duration,source,recording_id,split
```

Train / validation / test розділяються за `recording_id` (або drummer / kit / session), а не випадково за короткими фрагментами.

Очікуваний розподіл: **70% / 15% / 15%**.

## Відкриті датасети (ліцензії)

| Датасет | Призначення | Ліцензія (перевірити на джерелі) | Посилання |
| --- | --- | --- | --- |
| [E-GMD](https://magenta.tensorflow.org/datasets/e-gmd) | електронні барабани + MIDI | перевірити Magenta / Creative Commons | https://magenta.tensorflow.org/datasets/e-gmd |
| [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove) | акустичні/електронні груви + MIDI | перевірити Magenta | https://magenta.tensorflow.org/datasets/groove |
| [StemGMD](https://github.com/magenta/stemgmd) | стеми ударної установки | перевірити репозиторій | https://github.com/magenta/stemgmd |
| one-shot-hip-hop-drums та інші | лише за **відомою** відкритою ліцензією | не використовувати матеріал без ліцензії | — |

Завантажуйте датасети самостійно й розпаковуйте в `data/raw/<ім'я>/`. У README експерименту фіксуйте точну версію/дату завантаження.

## Processed features

Можна кешувати log-mel спектрограми в `data/processed/`. Це опційно: пайплайн уміє рахувати ознаки на льоту.
