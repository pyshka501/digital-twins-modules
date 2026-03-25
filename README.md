# Digital Twins — Avatar Pipeline

Модульная система для создания цифровых аватаров из презентаций PowerPoint.

Пользователь загружает PPTX с заметками, референсное аудио (голос для клонирования) и опционально видео с человеком — на выходе получает PPTX и MP4 с озвучкой или видео-аватаром на каждом слайде.

---

## Режимы работы

| Режим | Что получается |
|-------|---------------|
| `voice` | PPTX с аудиодорожкой на каждом слайде (автозапуск) + итоговое MP4 |
| `video` | PPTX с lip-sync видео аватара в углу каждого слайда + итоговое MP4 |

---

## Архитектура

```
Входные данные:
  presentation.pptx   — слайды с заметками (или текстом на слайдах)
  reference_voice.wav — образец голоса для клонирования (3–30 сек)
  reference_person.mp4 — видео с человеком [только для режима video]

        │
        ▼
┌─────────────────────────────┐
│  Модуль 1: Notes Extractor  │  notes_extractor.py
│  Парсинг текста из PPTX     │
│  Заметки → текст слайда     │
└────────────────┬────────────┘
                 │  List[SlideText]
                 ▼
┌─────────────────────────────┐
│  Модуль 2: TTS Generator    │  tts_generator.py
│  Qwen3-TTS 1.7B             │
│  Клонирование голоса        │
│  N слайдов → N WAV файлов   │
└────────────────┬────────────┘
                 │  List[Path | None]
        ┌────────┴────────┐
        │                 │
        ▼                 ▼
  [mode=voice]      [mode=video]
        │                 │
┌───────┴──────┐  ┌───────┴──────────┐
│ voice_       │  │ wav2lip_runner.py │
│ embedder.py  │  │ Wav2Lip inference │
│ Вставка аудио│  │ Lip-sync видео    │
│ в PPTX       │  └───────┬──────────┘
└───────┬──────┘          │
        │          ┌───────┴──────────┐
        │          │ video_embedder.py│
        │          │ Вставка видео    │
        │          │ в угол слайда    │
        │          └───────┬──────────┘
        └────────┬─────────┘
                 │
        ┌────────┴────────┐
        │  video_builder  │  video_builder.py
        │  LibreOffice +  │
        │  ffmpeg         │
        └────────┬────────┘
                 │
        ┌────────┴────────┐
        │  output.pptx    │
        │  output.mp4     │
        └─────────────────┘
```

---

## Быстрый старт

### Установка зависимостей

```bash
pip install -r requirements.txt
```

Дополнительно:
- **LibreOffice** — для рендера слайдов в PNG (требуется для видео):
  ```bash
  apt-get install libreoffice   # Ubuntu/Debian
  ```
- **ffmpeg**:
  ```bash
  apt-get install ffmpeg
  ```
- **Wav2Lip** (только для режима `video`):
  ```bash
  git clone https://github.com/Rudrabha/Wav2Lip wav2lip
  # Скачать чекпоинт wav2lip.pth в checkpoints/
  ```

### Запуск полного пайплайна

**Голосовой режим:**
```bash
python pipeline.py \
    --pptx presentation.pptx \
    --ref-audio reference_voice.wav \
    --mode voice \
    --output-dir output/
```

**Режим с видео-аватаром:**
```bash
python pipeline.py \
    --pptx presentation.pptx \
    --ref-audio reference_voice.wav \
    --ref-video reference_person.mp4 \
    --mode video \
    --corner-position bottom_right \
    --output-dir output/
```

---

## Запуск отдельных модулей

### Модуль 1 — только парсинг (без GPU)

```bash
# С готовым PPTX:
python test_module1.py presentation.pptx

# Или с синтетическим тестовым PPTX:
python test_module1.py
```

Вывод: номер слайда, источник текста (`NOTES` / `BODY` / `EMPTY`), превью текста.

```bash
# Через pipeline (только модуль 1):
python pipeline.py --pptx deck.pptx --ref-audio voice.wav --only-module 1
```

### Модуль 2 — только TTS

```bash
python test_module2.py \
    --ref-audio reference_voice.wav \
    --output-dir /tmp/tts_clips
```

```bash
# Через pipeline (только модули 1+2):
python pipeline.py --pptx deck.pptx --ref-audio voice.wav --only-module 2
```

### Модуль 3a — вставка аудио + рендер видео

```bash
python test_module3a.py \
    --pptx presentation.pptx \
    --audio-dir /tmp/tts_clips

# Только PPTX, без рендера видео:
python test_module3a.py --pptx deck.pptx --audio-dir /tmp/tts_clips --skip-video
```

### Модуль 3b — Wav2Lip + вставка видео

```bash
python test_module3b.py \
    --pptx presentation.pptx \
    --ref-video person.mp4 \
    --audio-dir /tmp/tts_clips \
    --checkpoint checkpoints/wav2lip.pth
```

---

## Конфигурация

Все параметры задаются через `config.py` или CLI-флаги `pipeline.py`.

| Параметр | По умолчанию | Описание |
|----------|-------------|----------|
| `tts.temperature` | `0.2` | Низкое значение → стабильнее голос между слайдами |
| `tts.seed` | `42` | Базовый seed для воспроизводимости |
| `tts.target_rms_db` | `-20.0` | Целевая громкость после нормализации (дБФС) |
| `wav2lip.wav2lip_batch_size` | `128` | Размер батча (V100: 128 оптимально) |
| `wav2lip.face_det_batch_size` | `16` | Батч для детектора лиц |
| `corner.position` | `bottom_right` | Позиция видео на слайде |
| `corner.width_emu` | `2286000` | Ширина видео (~2.5 дюйма) |
| `render_width` | `1920` | Ширина итогового видео в пикселях |

---

## Структура файлов

```
digital-twins-modules/
├── config.py                  # Конфигурация пайплайна
├── pipeline.py                # Оркестратор + CLI
├── requirements.txt
│
├── modules/
│   ├── notes_extractor.py     # Модуль 1: парсинг PPTX
│   ├── tts_generator.py       # Модуль 2: TTS (Qwen3-TTS 1.7B)
│   ├── voice_embedder.py      # Модуль 3a: вставка аудио в PPTX
│   ├── video_embedder.py      # Модуль 3b: вставка видео в PPTX
│   ├── wav2lip_runner.py      # Модуль 3b: Wav2Lip инференс
│   └── video_builder.py       # Рендер видео (LibreOffice + ffmpeg)
│
├── test_module1.py            # Тест без GPU
├── test_module2.py            # Тест TTS
├── test_module3a.py           # Тест голосового режима
└── test_module3b.py           # Тест видео-режима
```

---

## Требования к окружению

- Python 3.10+
- CUDA GPU, рекомендован NVIDIA V100 32GB
- Linux (необходим для работы с PPTX через LibreOffice)
- LibreOffice ≥ 7.0, ffmpeg ≥ 4.4

### Требования к reference audio

- Формат: WAV, MP3, FLAC
- Длина: 5–30 секунд
- Качество: чистая речь без шума, один говорящий
- Частота: 16 kHz или выше

### Требования к reference video (режим `video`)

- Формат: MP4
- Длина: 5+ секунд (будет зациклено до длины аудио)
- Лицо чётко видно, фронтальный ракурс, равномерное освещение

---

## Консистентность голоса

Модуль 2 применяет три техники для единообразного звучания голоса на всех слайдах:

1. **Единый speaker embedding** — референсное аудио кодируется один раз, embedding переиспользуется для каждого слайда.
2. **Низкая стохастичность** — `temperature=0.2`, `top_p=0.85`, `top_k=20`.
3. **RMS нормализация** — каждый клип нормализуется до −20 дБФС после генерации.

---

## Интеграция в другие системы

Каждый модуль можно использовать независимо:

```python
# Только парсинг — никаких тяжёлых зависимостей
from modules.notes_extractor import extract_slide_texts
slides = extract_slide_texts("deck.pptx")

# Только TTS
from modules.tts_generator import TTSGenerator
from config import TTSConfig
gen = TTSGenerator(TTSConfig(), "reference.wav")
gen.load_model()
paths = gen.generate_all(slides, "output/audio")
gen.unload_model()

# Только вставка аудио в PPTX
from modules.voice_embedder import embed_audio_in_pptx
embed_audio_in_pptx("deck.pptx", paths, "output/result.pptx")
```
