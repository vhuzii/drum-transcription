"""Build the master's defense presentation (PPTX + Markdown) from one slide definition.

Run from the repository root:

    .venv/bin/python docs/presentation/build_presentation.py

Edit slide text in ``build_slides`` below, not in the generated files.
Target: 7–10 min talk (ЛНУ ФПМІ), covers method + how the software works.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRES = ROOT / "docs" / "presentation"
FIG = PRES / "figures"
OUT = ROOT / "outputs"

SINGLES_SCORES = OUT / "одиночні2_90bpm_scores.json"
MIXED_SCORES = OUT / "110bpm_mixed_scores.json"

CLASS_UA = {"kick": "kick", "snare": "snare", "hihat_closed": "hi-hat"}
CLASS_COLORS = {"kick": "#e07a3d", "snare": "#3d8be0", "hihat_closed": "#2a9d8f"}


def pretty_label(label: str) -> str:
    return " + ".join(CLASS_UA.get(part, part) for part in label.split("+"))


# --------------------------------------------------------------------------- data


def load_scores(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def class_summary(rows: list[dict], title: str) -> list[list[str]]:
    by: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by[row["pred"]].append(float(row["conf"]))
    table = [[title, "К-сть", "Середня, %", "Мінімум, %"]]
    for label, values in sorted(by.items(), key=lambda kv: -len(kv[1])):
        table.append(
            [
                pretty_label(label),
                str(len(values)),
                f"{np.mean(values):.1f}",
                f"{min(values):.1f}",
            ]
        )
    return table


# --------------------------------------------------------------------------- figures


def make_figures(singles: list[dict], mixed: list[dict]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _double_hit_figure(plt)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharey=True)
    ax = axes[0]
    for name, color in CLASS_COLORS.items():
        pts = [(r["t"], r["conf"]) for r in singles if r["pred"] == name]
        if pts:
            ax.scatter(*zip(*pts), s=28, color=color, label=CLASS_UA[name])
    ax.set_title("Одиночні удари, 90 BPM (крок 1, softmax)")
    ax.set_ylabel("Впевненість, %")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    combo_colors = {
        "kick": "#e07a3d",
        "snare": "#3d8be0",
        "hihat_closed": "#2a9d8f",
        "kick+hihat_closed": "#c0392b",
        "snare+hihat_closed": "#8e44ad",
    }
    for label in sorted({r["pred"] for r in mixed}):
        pts = [(r["t"], r["conf"]) for r in mixed if r["pred"] == label]
        ax.scatter(
            *zip(*pts),
            s=28,
            color=combo_colors.get(label, "#555555"),
            label=pretty_label(label),
        )
    ax.axhline(50, color="#999", lw=1, ls="--")
    ax.set_title("Спільні удари, 110 BPM (крок 2, sigmoid; пунктир — поріг 50%)")
    ax.set_xlabel("Час, с")
    ax.set_ylabel("Впевненість, %")
    ax.legend(loc="lower left", fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "scores_timeline.png", dpi=150)
    plt.close(fig)


def _double_hit_figure(plt) -> None:
    """Amplitude envelope of one snare hit with old vs new detector decisions."""
    from drum_transcription.audio.loading import load_audio, waveform_to_numpy
    from drum_transcription.training.single_hit import detect_hit_times

    path = ROOT / "WavFiles" / "not_corrected" / "untitled.wav"
    if not path.is_file():
        return
    waveform, sr = load_audio(path, normalize=True)
    mono = waveform_to_numpy(waveform)
    t0, t1 = 1.55, 2.45
    frame = int(0.02 * sr)
    seg = mono[int(t0 * sr) : int(t1 * sr)]
    env = np.array([np.abs(seg[i : i + frame]).max() for i in range(0, seg.size - frame, frame)])
    times = t0 + np.arange(env.size) * frame / sr

    old = detect_hit_times(mono, sr, min_gap_seconds=0.22, rise_ratio=0.0)
    new = detect_hit_times(mono, sr)
    old = [t for t in old if t0 <= t <= t1]
    new = [t for t in new if t0 <= t <= t1]

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(times, env, color="#3d8be0", lw=2, label="огинаюча гучності (snare)")
    for i, t in enumerate(old):
        ax.axvline(t, color="#c0392b", ls="--", lw=1.5, label="старий детектор" if i == 0 else None)
    for i, t in enumerate(new):
        ax.axvline(t, color="#27ae60", lw=3, alpha=0.6, label="новий детектор" if i == 0 else None)
    ax.set_xlabel("Час, с")
    ax.set_ylabel("Амплітуда")
    ax.set_title("Один удар snare → другий пік на затуханні (~240 мс)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "double_hit_envelope.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- slides


@dataclass
class Slide:
    title: str
    bullets: list[str] = field(default_factory=list)
    notes: str = ""
    subtitle: str = ""
    meta: list[str] = field(default_factory=list)  # title-slide lines under subtitle
    image: str | None = None  # file name in FIG
    image_caption: str = ""
    # Optional labeled thumbs under the main image, e.g. [("drum_kick.jpg", "Kick"), ...]
    side_images: list[tuple[str, str]] = field(default_factory=list)
    table: list[list[str]] | None = None
    second_table: list[list[str]] | None = None
    kind: str = "content"  # title | content | architecture | photos | program | end


def build_slides(singles: list[dict], mixed: list[dict]) -> list[Slide]:
    del singles, mixed  # scores used in make_figures; spare slides keep eval below

    eval_path = ROOT / "results" / "hit_classifier_eval.json"
    x1_acc = 0.823
    if eval_path.is_file():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        s1 = ev["step1"]
        x1_fixed = float(s1["accuracy"])
        x1_acc = float(s1.get("zero_pad_accuracy") or x1_fixed)

    return [
        Slide(
            kind="title",
            title="Автоматичне розпізнавання ударів барабанної установки в аудіозаписах за допомогою згорткових нейронних мереж",
            subtitle="Кваліфікаційна (магістерська) робота · спеціальність F3 «Комп’ютерні науки»",
            meta=[
                "Студент: Гузій В. В., група ПМіМ-23с",
                "Керівник: ______________________________",
                "ЛНУ імені Івана Франка · ФПМІ · 2026",
            ],
            notes=(
                "Доброго дня, шановні члени комісії. Тема роботи — автоматичне розпізнавання "
                "ударів барабанів за аудіозаписом. Система знаходить моменти ударів і визначає, "
                "які з трьох інструментів прозвучали — kick, snare чи закритий hi-hat, зокрема "
                "одночасно — і зберігає результат у MIDI для редагування в DAW."
            ),
        ),
        Slide(
            title="Мета, об’єкт, предмет і завдання",
            image="example_midi_pianoroll.png",
            image_caption="Приклад MIDI (piano roll) після транскрипції",
            side_images=[
                ("drum_kick.jpg", "Kick — бочка"),
                ("drum_snare.jpg", "Snare — малий барабан"),
                ("drum_hihat.jpg", "Hi-hat — закритий хай-хет"),
            ],
            bullets=[
                "Три інструменти: kick, snare, closed hi-hat "
                "(можуть звучати разом)",
                "Мета: WAV → знайти удари → класи → MIDI; "
                "оцінити якість на малих даних",
                "Об’єкт: перетворення аудіо барабанів на MIDI",
                "Предмет: детекція атак і CNN за log-mel",
                "Шлях: огляд галузі → власні записи → baseline (покадрова) → "
                "атаки + CNN → синтез сумішей → програма → перевірка",
            ],
            notes=(
                "Спочатку показати три інструменти на фото. Мета — WAV → MIDI і "
                "чесна оцінка на малих даних. Piano roll — приклад виходу."
            ),
        ),
        Slide(
            title="Актуальність, новизна і практичне значення",
            image="explain_sigmoid_vs_softmax.png",
            image_caption="Одні оцінки мережі: softmax → лише Kick; sigmoid+поріг 0.5 → Kick+Hi-hat",
            bullets=[
                "Актуальність: ручна розстановка нот довга; готові корпуси (E-GMD) "
                "звучать інакше, ніж власна акустична установка",
                "Підхід: двоетапна CNN — одиночні (softmax) і одночасні (sigmoid); "
                "суміші з вирівняних атак без ручної розмітки поліфонії",
                "Softmax: ділить 100% → один переможець",
                "Sigmoid: кожен клас окремо 0…1; ≥0.5 = «так», інакше «ні» "
                "(можна кілька «так»)",
                "Практичне значення: WAV → MIDI, CLI, відтворювані експерименти "
                "й автотести",
            ],
            notes=(
                "Одна CNN → три logits; дві постановки: softmax (одиночні) і "
                "sigmoid+0.5 (одночасні). Не дві архітектури, а різне читання виходу. "
                "На картинці ті самі числа: softmax → лише Kick; sigmoid → Kick+Hi-hat."
            ),
        ),
        Slide(
            title="Постановка задачі",
            bullets=[
                "Onset detection: шукаємо моменти атак у часі",
                "Multi-label: на один момент — одна або кілька міток "
                "(kick + hi-hat разом)",
                "Три класи MVP: kick (GM 36), snare (38), hi-hat closed (42)",
                "BPM: користувач може вказати (--bpm) або програма оцінює з атак "
                "(якщо оцінка слабка → fallback 120)",
                "Сітка 1/16 (покадрова гілка): Δt = 60 / BPM / 4 — "
                "прив’язка до метру для DAW; hit-classifier пише фактичний час атаки",
            ],
            notes=(
                "Onset — коли удар; multi-label — які інструменти. BPM для сітки: "
                "вручну або авто. Сітка 1/16 — щоб ноти лягали на музичний метр у DAW "
                "(покадрова гілка); класифікатор фрагментів квантизацію не вимагає."
            ),
        ),
        Slide(
            title="Дані та обладнання",
            bullets=[
                "Мікрофон Shure SM58, власна акустична установка",
                "Singles: 220 нарізаних ударів (kick 84, snare 85, hi-hat 51)",
                "Mixed: 800 синтезованих комбінацій + 220 одиночних = 1020",
                "Плюс: модель звикає до мого тембру; мінус: інша сесія складніша",
            ],
            notes=(
                "Усі основні дані записані самим: установка і один динамічний "
                "мікрофон Shure SM58. Спочатку серії одиночних ударів — 220 "
                "прикладів. Потім з них зібрані суміші для одночасних ударів: "
                "разом 1020 навчальних прикладів. Модель добре знає мій звук, "
                "але на іншому мікрофоні чи в іншій кімнаті якість може впасти."
            ),
        ),
        Slide(
            title="Що таке звук",
            bullets=[
                "Звук — механічна хвиля: коливання повітря поширюються в просторі",
                "Частота в герцах (Гц): скільки коливань за одну секунду",
                "Низький тон — менше Гц; високий тон — більше Гц",
                "Гучність пов’язана з амплітудою: сильніше коливання — гучніше",
                "Мікрофон ловить хвилю і перетворює її на електричний сигнал",
                "Комп’ютер зберігає цей сигнал як послідовність чисел у часі",
            ],
            notes=(
                "Коротке повторення фізики звуку: хвиля, частота, амплітуда, "
                "мікрофон як перетворювач. Це база для подальших слайдів про "
                "дискретизацію і log-mel."
            ),
        ),
        Slide(
            title="Сигнал у комп’ютері",
            image="explain_amplitude_only.png",
            image_caption="Амплітуда в часі після приведення до єдиного формату",
            bullets=[
                "Моно: один канал замість стерео",
                "Частота дискретизації 22 050 Гц: за секунду беремо 22 050 відліків амплітуди",
                "Нормалізація: вирівнюємо гучність записів",
                "Так усі файли мають однаковий формат перед мережею",
            ],
            notes=(
                "Після мікрофона звук стає електричним сигналом, а в комп’ютері — "
                "рядом чисел. Моно означає один канал. Частота дискретизації "
                "22 050 Гц — скільки разів за секунду ми вимірюємо амплітуду. "
                "Нормалізація вирівнює гучність, щоб тихі й гучні записи "
                "порівнювались чесніше."
            ),
        ),
        Slide(
            title="Подання звуку і музичний час",
            image="explain_logmel_kick_snare_hihat.png",
            image_caption="Реальні log-mel 0,28 с: яскравіше = гучніше в цій смузі",
            bullets=[
                "Хвиля в часі показує, як сигнал коливається",
                "Повільні коливання → низькі частоти, швидкі → високі",
                "Mel переводить ці коливання у зручну карту частот",
                "Знизу на картинці — низькі частоти, зверху — високі",
                "Яскравіше означає більше енергії в цій смузі",
            ],
            notes=(
                "Спочатку пояснити хвилю: повільні коливання дають низькі частоти, "
                "швидкі — високі. Далі показати, що log-mel — це теплова карта, де "
                "по вертикалі частота, по горизонталі час, а яскравість означає "
                "енергію в цій смузі."
            ),
        ),
        Slide(
            kind="architecture",
            title="Як працює система: конвеєр WAV → MIDI",
            bullets=[
                "Детектор: різке зростання гучності = удар",
                "Фрагмент ≈ 0,28 с → log-mel 128×32",
                "CNN: 4 блоки з фільтрами 3×3",
                "Фільтри шукають локальні плями на картинці",
                "Під час навчання підлаштовуються ваги фільтрів",
            ],
            notes=(
                "Тепер — як працює програма крок за кроком. Користувач дає файл WAV. "
                "Детектор атак дивиться на гучність: коли звук різко підскакує — "
                "майже напевно хтось ударив. Навколо цієї миті вирізається короткий "
                "фрагмент близько 0,28 с і будується log-mel картинка 128×32. Далі "
                "працює згорткова мережа. У ній чотири блоки. Кожен блок — це "
                "маленький фільтр 3×3, який шукає локальні плями на картинці. "
                "Під час навчання мережа підлаштовує свої ваги — фільтри, щоб "
                "краще впізнавати kick, snare і hi-hat."
            ),
        ),
        Slide(
            title="Одночасні удари (sigmoid + BCE)",
            image="logmel_mixed_class_means.png",
            image_caption="Пунктир — одиночні; суцільні — синтезовані комбінації",
            bullets=[
                "По горизонталі: mel-смуги (від низьких частот до високих)",
                "По вертикалі: середня log-енергія в цій смузі",
                "Пунктир — один барабан; суцільна — два разом",
                "Суміш майже як сума одиночних → тому sigmoid, не softmax",
            ],
            notes=(
                "На графіку по горизонталі mel-смуги від низьких частот до високих, "
                "по вертикалі — середня log-енергія. Пунктир — один барабан, "
                "суцільна лінія — коли два звучать разом. Видно, що суміш майже "
                "як сума одиночних спектрів. Softmax тут поганий, бо змушує "
                "обрати лише одного; sigmoid дає три незалежні відповіді «так/ні»."
            ),
        ),
        Slide(
            kind="program",
            title="Програмна реалізація",
            bullets=[
                "train — навчити модель на підготовлених даних",
                "transcribe — з WAV зробити MIDI",
            ],
            table=[
                ["Команда", "Простими словами"],
                ["train", "навчити модель"],
                ["transcribe", "з WAV зробити MIDI"],
            ],
            notes=(
                "Дві головні команди. train — навчити модель на підготовлених "
                "даних. transcribe — робочий сценарій: подаєш WAV і отримуєш MIDI."
            ),
        ),
        Slide(
            title="Експериментальні результати",
            image="scores_timeline.png",
            image_caption="Вгорі — одиночні удари; внизу — спільні (пунктир = поріг 50%)",
            bullets=[
                "Одиночні удари: модель впевнено впізнає, близько 100%",
                "Спільні удари: задача важча, впевненість нижча й розкиданіша",
                "Чому так: у суміші спектри накладаються, класи менше «чисті»",
                "Sigmoid має вирішити кілька «так/ні» разом, не одного переможця",
            ],
            notes=(
                "На графіках видно різницю. На одиночних ударах модель майже завжди "
                "дуже впевнена — близько ста відсотків. На спільних ударах уже "
                "важче: точки нижчі й більш розкидані. Це логічно, бо в суміші "
                "спектри накладаються, і мережа має одночасно сказати «так» або "
                "«ні» кільком барабанам, а не обрати одного переможця."
            ),
        ),
        Slide(
            title="Обмеження",
            bullets=[
                "Мін. інтервал 300 мс → швидкі 1/8 і 1/16 губляться "
                "(на 110 BPM 1/16 = 136 мс)",
                "Один мікрофон / одна кімната; velocity у MIDI фіксований (=100)",
                "Три класи MVP; open/pedal hi-hat, томи, тарілки не моделюються",
                "Покадрова гілка: один сталий BPM на файл (авто або вручну)",
                "Поріг «так/ні» для sigmoid = 50% і поки не підлаштований "
                "окремо під інший запис",
            ],
            notes=(
                "Система має межі. Інтервал 300 мс прибирає подвійні ноти, але "
                "через нього губляться швидкі удари. Дані — з одного мікрофона "
                "й однієї кімнати. У MIDI гучність ноти поки завжди однакова. "
                "Моделюються лише три інструменти. І правило «якщо ймовірність "
                "≥ 50% — ставимо так» я ще не підбирав окремо під іншу сесію "
                "запису: порог простий, але не ідеально налаштований."
            ),
        ),
        Slide(
            title="Висновки і рекомендації",
            bullets=[
                "Реалізовано працюючий конвеєр WAV → детектор → CNN → MIDI",
                "Двоетапне навчання (softmax → sigmoid) розв’язує одиночні й одночасні удари",
                "Головне вузьке місце на малих даних — узагальнення між сесіями, не архітектура",
                "Рекомендації: більше сесій / калібрування порогів; коротший refractory "
                "для швидких партій; E-GMD або Groove MIDI для порівняння",
                "Розширити класи ударних і оцінку onset F1 з допуском 50 мс",
            ],
            notes=(
                "Закрийте доповідь висновками і рекомендаціями — так вимагає структура "
                "магістерської. Далі — запитання."
            ),
        ),
        Slide(
            title="Додаток: технічні параметри",
            table=[
                ["Параметр", "Значення"],
                ["Частота дискретизації", "22 050 Гц, моно"],
                ["STFT", "вікно 1024 (≈ 46 мс), крок 256 (≈ 11.6 мс)"],
                ["Mel-смуги", "128, від 20 Гц до 11 025 Гц"],
                ["Фрагмент удару", "0.28 с (з 0.02 с до атаки) → 128 × 32"],
                ["Hit CNN", "4× Conv3×3+BN+ReLU+MaxPool (16-32-64-64)"],
                ["Крок 1 / 2", "Softmax+CE / Sigmoid+BCE"],
                ["Детектор атак", "огинаюча 20 мс, ×2, інтервал 300 мс"],
                ["GM map", "kick 36, snare 38, hi-hat 42"],
            ],
            notes="Запасний слайд для детальних технічних запитань.",
        ),
        Slide(
            kind="end",
            title="Дякую за увагу!",
            subtitle="Запитання?",
            notes=(
                "Ймовірні питання: чому multi-label; чому sigmoid, а не softmax; "
                "формула 1/16; чому CNN кращий за CRNN на синтетиці; що з іншим "
                "мікрофоном; як працює transcribe; що таке zero-padding і навіщо "
                "фіксована вирізка 0,28 с. Далі — запасні слайди з короткими відповідями."
            ),
        ),
        Slide(
            title="Запас · постановка і ML",
            bullets=[
                "Чому multi-label, а не multi-class? — кілька барабанів в один момент; "
                "мітки незалежні",
                "Чому sigmoid, а не softmax (крок 2)? — softmax ділить 100% → 1 переможець; "
                "sigmoid: кожен 0…1, потім ≥0.5 = «так» (можна кілька)",
                "Що таке onset? — момент атаки; у барабанів немає тривалості ноти, "
                "важливий лише початок",
                "Навіщо сітка 1/16 і що при помилці BPM? — Δt = 60/BPM/4; невірний BPM "
                "зсуває й розтягує ноти на сітці",
                "Чому frame accuracy — погана метрика? — майже всюди тиша; «завжди тиша» "
                "дає високий %, але нульову повноту → дивимось F1",
            ],
            notes=(
                "Запасний слайд. Коротко відповідає на базові ML-питання. Головне: "
                "multi-label через поліфонію; sigmoid для незалежних класів; onset — "
                "лише атака; frame accuracy оманлива через дисбаланс тиші."
            ),
        ),
        Slide(
            title="Запас · дані і валідність",
            bullets=[
                "Синтетика / E-GMD? — E-GMD електронні барабани з іншим тембром; "
                "я вчив на власній акустичній установці",
                "Що таке «інша сесія»? — та сама установка і мікрофон, але нові записи; "
                "перевіряє узагальнення, не запам’ятовування",
                "Як ділили train/val/test? — за recording_id, щоб удари одного запису "
                "не потрапляли у різні частини (без витоку)",
                "Поріг підбирали на тесті? — ні; 0,5 не калібрований, калібрувати лише "
                "на validation / розміченому записі",
                "Чому 100% на валідації — не ідеал? — ті самі сесії завищують оцінку; "
                f"на коротких one-shot з нулями було {100 * x1_acc:.1f}%; фікс — "
                "вирізка 0,28 с з довгого запису",
            ],
            notes=(
                "Запасний слайд про чесність оцінки. Ключове: розбиття за recording_id "
                "уникає витоку; поріг не торкався тесту; валідація тієї ж сесії завищена."
            ),
        ),
        Slide(
            title="Запас · моделі і результати",
            bullets=[
                "CRNN vs CNN? — CRNN додає двоспрямований GRU (довший часовий контекст); "
                "CNN — лише локальні згортки",
                "Чому CNN > CRNN на синтетиці? — мало даних і простий домен; GRU "
                "перенавчається і втричі довше вчиться",
                "Що таке Simultaneous F1? — F1 лише на моментах, де звучить ≥2 барабани "
                "(поліфонія)",
                "Класи MVP і розширення? — зараз 3 (kick / snare / hi-hat closed); "
                "далі — відкритий hi-hat, томи, тарілки = більше міток",
                "Головне вузьке місце? — не архітектура, а узагальнення між сесіями "
                "й обсяг ручної розмітки",
            ],
            notes=(
                "Запасний слайд про моделі. CRNN сильніший на одночасних (F1 0,926 vs "
                "0,911), але CNN має вищий macro F1 на малому синтетичному домені."
            ),
        ),
        Slide(
            title="Запас · інженерія і «підловити»",
            bullets=[
                "MIDI-мапінг? — канал 9 (перкусія GM); kick 36, snare 38, hi-hat 42",
                "Velocity? — фіксований 100; гучність поки не прогнозуємо (обмеження)",
                "Source separation? — ні; працюємо по міксу, мітимо удари, не ділимо "
                "доріжки",
                "Чи можна без нейромережі? — baseline onset + шаблон; цінність мережі — "
                "multi-label у суміші",
                "UI відокремлений від моделі? — CLI і Streamlit лише викликають "
                "бібліотеку, без ML-логіки",
                "Відтворюваність? — фіксоване зерно, збережені config/checkpoints, "
                "автотести pytest",
            ],
            notes=(
                "Запасний слайд про інженерію й типові «підловлюючі» питання: мапінг GM, "
                "відсутність velocity й source separation, baseline без NN, "
                "відтворюваність."
            ),
        ),
    ]


# --------------------------------------------------------------------------- PPTX


def write_pptx(slides: list[Slide], path: Path) -> None:
    from PIL import Image
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Emu, Inches, Pt

    navy = RGBColor(0x1F, 0x2A, 0x44)
    accent = RGBColor(0x2A, 0x9D, 0x8F)
    grey = RGBColor(0x55, 0x55, 0x55)
    white = RGBColor(0xFF, 0xFF, 0xFF)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    width, height = prs.slide_width, prs.slide_height

    def text_box(slide, left, top, w, h, text, size, *, bold=False, color=navy, align=None):
        box = slide.shapes.add_textbox(left, top, w, h)
        frame = box.text_frame
        frame.word_wrap = True
        para = frame.paragraphs[0]
        para.text = text
        para.font.size = Pt(size)
        para.font.bold = bold
        para.font.color.rgb = color
        if align is not None:
            para.alignment = align
        return box

    def header(slide, title, number):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, width, Inches(1.0))
        bar.fill.solid()
        bar.fill.fore_color.rgb = navy
        bar.line.fill.background()
        text_box(slide, Inches(0.5), Inches(0.18), Inches(12.0), Inches(0.7), title, 28,
                 bold=True, color=white)
        text_box(slide, width - Inches(1.0), height - Inches(0.5), Inches(0.7), Inches(0.35),
                 str(number), 12, color=grey, align=PP_ALIGN.RIGHT)

    def bullets(slide, items, left, top, w, h, size=18):
        box = slide.shapes.add_textbox(left, top, w, h)
        frame = box.text_frame
        frame.word_wrap = True
        for i, item in enumerate(items):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text = item if item[:2].rstrip(".").isdigit() else f"•  {item}"
            para.font.size = Pt(size)
            para.font.color.rgb = navy
            para.space_after = Pt(8)

    def picture(slide, name, left, top, max_w, max_h):
        img = FIG / name
        if not img.is_file():
            return
        with Image.open(img) as im:
            ratio = im.width / im.height
        max_w_i, max_h_i = int(max_w), int(max_h)
        w, h = max_w_i, int(max_w_i / ratio)
        if h > max_h_i:
            h, w = max_h_i, int(max_h_i * ratio)
        slide.shapes.add_picture(
            str(img), int(left) + (max_w_i - w) // 2, int(top), Emu(w), Emu(h)
        )
        return Emu(h)

    def table(slide, rows, left, top, w, row_h=Inches(0.36), size=12):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), left, top, w, row_h * len(rows))
        tbl = shape.table
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = tbl.cell(r, c)
                cell.text = value
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                para = cell.text_frame.paragraphs[0]
                para.font.size = Pt(size)
                para.font.bold = r == 0
                para.font.color.rgb = white if r == 0 else navy
                cell.fill.solid()
                cell.fill.fore_color.rgb = navy if r == 0 else (
                    RGBColor(0xEE, 0xF2, 0xF6) if r % 2 else white
                )

    def placeholder(slide, left, top, w, h, label):
        box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, w, h)
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF6)
        box.line.color.rgb = accent
        frame = box.text_frame
        frame.paragraphs[0].text = label
        frame.paragraphs[0].font.size = Pt(16)
        frame.paragraphs[0].font.color.rgb = grey
        frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    def flow_box(slide, left, top, w, h, text, fill):
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, w, h)
        box.fill.solid()
        box.fill.fore_color.rgb = fill
        box.line.fill.background()
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for i, line in enumerate(text.split("\n")):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text = line
            para.alignment = PP_ALIGN.CENTER
            para.font.size = Pt(15 if i == 0 else 12)
            para.font.bold = i == 0
            para.font.color.rgb = white

    def arrow(slide, left, top, w=Inches(0.45), h=Inches(0.4), shape=MSO_SHAPE.RIGHT_ARROW):
        a = slide.shapes.add_shape(shape, left, top, w, h)
        a.fill.solid()
        a.fill.fore_color.rgb = accent
        a.line.fill.background()

    for number, spec in enumerate(slides, start=1):
        slide = prs.slides.add_slide(blank)
        if spec.notes:
            slide.notes_slide.notes_text_frame.text = spec.notes

        if spec.kind in ("title", "end"):
            bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, width, height)
            bg.fill.solid()
            bg.fill.fore_color.rgb = navy
            bg.line.fill.background()
            stripe = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.55), Inches(2.0), Inches(0.08)
            )
            stripe.fill.solid()
            stripe.fill.fore_color.rgb = accent
            stripe.line.fill.background()
            title_size = 28 if spec.kind == "title" and len(spec.title) > 80 else (
                36 if spec.kind == "title" else 48
            )
            text_box(slide, Inches(0.8), Inches(1.35), Inches(11.5), Inches(2.2), spec.title,
                     title_size, bold=True, color=white)
            text_box(slide, Inches(0.8), Inches(3.7), Inches(11.5), Inches(0.7), spec.subtitle,
                     20, color=RGBColor(0xCF, 0xE8, 0xE4))
            if spec.kind == "title":
                meta_lines = spec.meta or ["Магістерська робота · 2026"]
                box = slide.shapes.add_textbox(Inches(0.8), Inches(4.6), Inches(11.5), Inches(2.2))
                frame = box.text_frame
                frame.word_wrap = True
                for i, line in enumerate(meta_lines):
                    para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
                    para.text = line
                    para.font.size = Pt(16)
                    para.font.color.rgb = RGBColor(0xCF, 0xE8, 0xE4)
                    para.space_after = Pt(6)
            continue

        header(slide, spec.title, number)
        top = Inches(1.3)

        if spec.kind == "program":
            bullets(slide, spec.bullets, Inches(0.5), top, Inches(7.0), Inches(5.5), size=17)
            if spec.table:
                table(slide, spec.table, Inches(7.8), top + Inches(0.3), Inches(5.0), size=14)
            continue

        if spec.kind == "architecture":
            steps = [
                ("WAV", "запис"),
                ("Детектор", "атака за\nгучністю"),
                ("Фрагмент", "0.28 с"),
                ("Log-mel", "128 × 32"),
                ("CNN", "4 блоки"),
            ]
            bw, bh, gap = Inches(1.95), Inches(1.15), Inches(0.55)
            x = Inches(0.45)
            y = Inches(1.35)
            for i, (head, sub) in enumerate(steps):
                flow_box(slide, x, y, bw, bh, f"{head}\n{sub}", navy)
                if i < len(steps) - 1:
                    arrow(slide, x + bw + Inches(0.05), y + Inches(0.38))
                x += bw + gap
            cnn_center = x - gap - bw // 2
            yb = y + bh + Inches(0.55)
            branch_y = y + bh + Inches(0.15)
            line_w = Inches(0.06)
            step1_center, step2_center = Inches(6.8), Inches(10.9)
            for left, top_, w, h in (
                (cnn_center - line_w // 2, y + bh, line_w, Inches(0.15)),
                (step1_center, branch_y, cnn_center - step1_center, line_w),
            ):
                line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top_, w, h)
                line.fill.solid()
                line.fill.fore_color.rgb = accent
                line.line.fill.background()
            for cx in (step1_center, step2_center):
                arrow(slide, cx - Inches(0.2), branch_y, Inches(0.4), yb - branch_y,
                      MSO_SHAPE.DOWN_ARROW)
            flow_box(slide, Inches(5.0), yb, Inches(3.6), Inches(1.2),
                     "Крок 1 · одиночні\nsoftmax → рівно 1 барабан\nhit_classifier_singles.pt",
                     accent)
            flow_box(slide, Inches(9.0), yb, Inches(3.8), Inches(1.2),
                     "Крок 2 · одночасні\nsigmoid → 1–3 барабани\nhit_classifier_mixed.pt",
                     RGBColor(0x8E, 0x44, 0xAD))
            arrow(slide, Inches(10.6), yb + Inches(1.3), Inches(0.4), Inches(0.35),
                  MSO_SHAPE.DOWN_ARROW)
            arrow(slide, Inches(6.6), yb + Inches(1.3), Inches(0.4), Inches(0.35),
                  MSO_SHAPE.DOWN_ARROW)
            flow_box(slide, Inches(5.0), yb + Inches(1.75), Inches(7.8), Inches(0.65),
                     "MIDI-ноти (General MIDI: kick 36, snare 38, hi-hat 42)", navy)
            cnn_bullets = spec.bullets or [
                "Детектор: різке зростання гучності = удар",
                "Фрагмент ≈ 0,28 с → log-mel 128×32",
                "CNN: 4 блоки з фільтрами 3×3",
                "Фільтри шукають локальні плями на картинці",
            ]
            bullets(slide, cnn_bullets, Inches(0.45), yb, Inches(4.4), Inches(3.0), size=15)
            continue

        if spec.kind == "photos":
            placeholder(slide, Inches(0.5), top, Inches(4.0), Inches(2.45), "Фото барабанної установки")
            placeholder(slide, Inches(4.8), top, Inches(3.0), Inches(2.45), "Фото Shure SM58")
            if spec.image:
                h = picture(slide, spec.image, Inches(0.5), top + Inches(2.65), Inches(7.3), Inches(2.55))
                if spec.image_caption and h:
                    text_box(slide, Inches(0.5), top + Inches(2.65) + h + Inches(0.03), Inches(7.3), Inches(0.34),
                             spec.image_caption, 11, color=grey, align=PP_ALIGN.CENTER)
            bullets(slide, spec.bullets, Inches(8.1), top, Inches(4.9), Inches(5.5), size=17)
            continue

        has_image = spec.image is not None
        has_table = spec.table is not None

        if has_image and spec.second_table is not None:
            picture(slide, spec.image, Inches(0.4), top, Inches(7.4), Inches(4.0))
            row_h = Inches(0.34)
            table(slide, spec.table, Inches(8.0), top, Inches(4.9), row_h=row_h, size=11)
            second_top = top + row_h * len(spec.table) + Inches(0.18)
            table(
                slide,
                spec.second_table,
                Inches(8.0),
                second_top,
                Inches(4.9),
                row_h=row_h,
                size=11,
            )
            bullets(slide, spec.bullets, Inches(0.5), Inches(5.55), Inches(12.4), Inches(1.7),
                    size=13)
        elif has_image and spec.bullets and spec.side_images:
            # Main figure on top-left; three labeled thumbs under it; bullets right.
            main_h = picture(slide, spec.image, Inches(0.4), top, Inches(7.6), Inches(3.2))
            y = top + (main_h or Inches(3.0)) + Inches(0.05)
            if spec.image_caption:
                text_box(slide, Inches(0.4), y, Inches(7.6), Inches(0.32),
                         spec.image_caption, 11, color=grey, align=PP_ALIGN.CENTER)
                y += Inches(0.34)
            n = len(spec.side_images)
            gap = Inches(0.15)
            thumb_w = (Inches(7.6) - gap * (n - 1)) / n
            thumb_h = Inches(1.55)
            for i, (fname, label) in enumerate(spec.side_images):
                x = Inches(0.4) + i * (thumb_w + gap)
                picture(slide, fname, x, y, thumb_w, thumb_h)
                text_box(slide, x, y + thumb_h + Inches(0.02), thumb_w, Inches(0.32),
                         label, 12, color=navy, align=PP_ALIGN.CENTER)
            bullets(slide, spec.bullets, Inches(8.2), top + Inches(0.1), Inches(4.8),
                    Inches(5.6), size=15)
        elif has_image and spec.bullets:
            h = picture(slide, spec.image, Inches(0.4), top, Inches(7.6), Inches(5.3))
            if spec.image_caption and h:
                text_box(slide, Inches(0.4), top + h + Inches(0.05), Inches(7.6), Inches(0.4),
                         spec.image_caption, 12, color=grey, align=PP_ALIGN.CENTER)
            bullets(slide, spec.bullets, Inches(8.2), top + Inches(0.2), Inches(4.8),
                    Inches(5.5), size=16)
        elif has_image:
            h = picture(slide, spec.image, Inches(1.2), top, Inches(10.8), Inches(5.5))
            if spec.image_caption and h:
                text_box(slide, Inches(1.2), top + h + Inches(0.08), Inches(10.8), Inches(0.4),
                         spec.image_caption, 14, color=grey, align=PP_ALIGN.CENTER)
        elif has_table and spec.bullets:
            bullets(slide, spec.bullets, Inches(0.5), top, Inches(5.6), Inches(5.5), size=17)
            table(slide, spec.table, Inches(6.4), top, Inches(6.5),
                  size=12 if len(spec.table) > 8 else 14)
        elif has_table:
            table(slide, spec.table, Inches(0.8), top + Inches(0.2), Inches(11.7), size=15,
                  row_h=Inches(0.48))
        else:
            plain_size = 22 if len(spec.bullets) <= 5 else (18 if len(spec.bullets) <= 7 else 16)
            bullets(slide, spec.bullets, Inches(0.8), top + Inches(0.2), Inches(11.7),
                    Inches(5.6), size=plain_size)

    # Widescreen 16:9 — python-pptx leaves type="screen4x3", which Keynote rejects.
    sld_sz = prs.element.find(
        "{http://schemas.openxmlformats.org/presentationml/2006/main}sldSz"
    )
    if sld_sz is not None:
        sld_sz.set("cx", str(int(prs.slide_width)))
        sld_sz.set("cy", str(int(prs.slide_height)))
        sld_sz.set("type", "screen16x9")

    prs.save(str(path))
    repair_pptx_for_keynote(path)


def repair_pptx_for_keynote(path: Path) -> None:
    """Patch OOXML so Apple Keynote can import the file.

    Keynote often rejects python-pptx output when:
    - ``sldSz/@type`` disagrees with the actual aspect ratio;
    - a notesMaster relationship exists without ``notesMasterIdLst``;
    - printerSettings binary part is present.
    """
    import io
    import re
    from zipfile import ZIP_DEFLATED, ZipFile

    buf = io.BytesIO(path.read_bytes())
    out = io.BytesIO()
    with ZipFile(buf, "r") as zin, ZipFile(out, "w", compression=ZIP_DEFLATED) as zout:
        notes_master_rid = None
        rels_name = "ppt/_rels/presentation.xml.rels"
        if rels_name in zin.namelist():
            rels = zin.read(rels_name).decode("utf-8")
            m = re.search(
                r'Id="(rId\d+)"[^>]*notesMaster"|Type="[^"]*notesMaster"[^>]*Id="(rId\d+)"',
                rels,
            )
            if m:
                notes_master_rid = m.group(1) or m.group(2)
            # Drop printerSettings relationship (not needed; confuses Keynote).
            rels = re.sub(
                r'<Relationship[^>]*printerSettings[^>]*/>',
                "",
                rels,
            )
        for item in zin.infolist():
            name = item.filename
            if name == "ppt/printerSettings/printerSettings1.bin":
                continue
            data = zin.read(name)
            if name == rels_name:
                data = rels.encode("utf-8")
            elif name == "ppt/presentation.xml":
                xml = data.decode("utf-8")
                xml = re.sub(
                    r'(<p:sldSz\b[^>]*\btype=")screen4x3(")',
                    r"\1screen16x9\2",
                    xml,
                )
                if notes_master_rid and "notesMasterIdLst" not in xml:
                    insert = (
                        f"<p:notesMasterIdLst>"
                        f'<p:notesMasterId r:id="{notes_master_rid}"/>'
                        f"</p:notesMasterIdLst>"
                    )
                    xml = xml.replace(
                        "</p:sldMasterIdLst>",
                        "</p:sldMasterIdLst>" + insert,
                        1,
                    )
                data = xml.encode("utf-8")
            elif name == "[Content_Types].xml":
                xml = data.decode("utf-8")
                xml = re.sub(
                    r'<Override[^>]*printerSettings[^>]*/>',
                    "",
                    xml,
                )
                xml = re.sub(
                    r'<Default Extension="bin"[^>]*/>',
                    "",
                    xml,
                )
                data = xml.encode("utf-8")
            zout.writestr(name, data)
    path.write_bytes(out.getvalue())


# --------------------------------------------------------------------------- Markdown


def md_table(rows: list[list[str]]) -> str:
    head = "| " + " | ".join(rows[0]) + " |"
    sep = "|" + "---|" * len(rows[0])
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([head, sep, *body])


def write_markdown(slides: list[Slide], path: Path) -> None:
    lines = [
        "# Презентація магістерської: автоматичне розпізнавання ударів барабанів",
        "",
        "Згенеровано скриптом `docs/presentation/build_presentation.py` разом із "
        "`coursework_presentation.pptx`. Цільова доповідь: **7–10 хв** (методичка ЛНУ ФПМІ). "
        "Щоб змінити текст, редагуйте скрипт і запустіть його знову.",
        "",
        "Покриває: мета–об’єкт–предмет; актуальність/новизна/практичне значення; "
        "multi-label постановку; конвеєр WAV→MIDI; CLI/Streamlit; softmax vs sigmoid+BCE; "
        "сітку 1/16; CNN vs CRNN; експеримент іншої сесії; обмеження; висновки й рекомендації.",
        "",
        "Після слайда «Дякую за увагу» йдуть **запасні слайди** з короткими відповідями "
        "на типові питання комісії (постановка/ML, дані/валідність, моделі/результати, "
        "інженерія). Їх не показують у доповіді — лише за запитом.",
        "",
    ]
    for number, spec in enumerate(slides, start=1):
        lines += ["---", "", f"## Слайд {number} — {spec.title}", ""]
        if spec.subtitle:
            lines += [f"*{spec.subtitle}*", ""]
        for line in spec.meta:
            lines.append(f"- {line}")
        if spec.meta:
            lines.append("")
        if spec.kind == "architecture":
            lines += [
                "```",
                "WAV → детектор атак → фрагмент 0.28 с → log-mel 128×32 → CNN",
                "                                                         ├─ Крок 1: softmax → 1 барабан  (hit_classifier_singles.pt)",
                "                                                         └─ Крок 2: sigmoid → 1–3 барабани (hit_classifier_mixed.pt)",
                "                                                               → MIDI (kick 36, snare 38, hi-hat 42)",
                "```",
                "",
                "Архітектура CNN:",
                "",
            ]
        if spec.kind == "photos":
            lines += ["*Місце для фото установки і мікрофона Shure SM58.*", ""]
            if spec.image:
                lines += [f"![{spec.title}](figures/{spec.image})", ""]
                if spec.image_caption:
                    lines += [f"*{spec.image_caption}*", ""]
        if spec.kind == "program":
            lines += [
                "```",
                "drum-transcription train | transcribe",
                "```",
                "",
            ]
        if spec.image and spec.kind != "photos":
            lines += [f"![{spec.title}](figures/{spec.image})", ""]
            if spec.image_caption:
                lines += [f"*{spec.image_caption}*", ""]
        for fname, label in spec.side_images:
            lines += [f"![{label}](figures/{fname})", "", f"*{label}*", ""]
        lines += [f"- {b}" for b in spec.bullets]
        if spec.bullets:
            lines.append("")
        for tbl in (spec.table, spec.second_table):
            if tbl:
                lines += [md_table(tbl), ""]
        if spec.notes:
            lines += ["**Текст доповідача:**", "", spec.notes, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.disable(logging.INFO)
    singles = load_scores(SINGLES_SCORES)
    mixed = load_scores(MIXED_SCORES)
    make_figures(singles, mixed)
    slides = build_slides(singles, mixed)
    write_pptx(slides, PRES / "coursework_presentation.pptx")
    write_markdown(slides, PRES / "coursework_presentation.md")
    print(f"Wrote {len(slides)} slides → {PRES / 'coursework_presentation.pptx'}")


if __name__ == "__main__":
    main()
