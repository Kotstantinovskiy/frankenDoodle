# frankenDoodle

Конспект видео- и аудиолекций в Markdown, LaTeX и PDF: речь распознаётся локально через **Parakeet**, слайды извлекаются и рендерятся детерминированно в Python + `ffmpeg` + `tectonic`, а визуальная дедупликация слайдов, семантическое разбиение на главы и конспектирование выполняются скиллом `lecture-notes` в **Claude Code** или **Antigravity**.

## Установка

```bash
brew install ffmpeg tectonic
uv sync
```

- `ffmpeg` обязателен для извлечения звука и кадров.
- `tectonic` — лёгкий компилятор LaTeX (~30 МБ); без него PDF соберётся запасным движком ReportLab.
- На Apple Silicon `parakeet-mlx` ставится автоматически через `uv sync`.
- На Linux/Windows с NVIDIA GPU для Parakeet установите `uv sync --extra cuda`.

## Использование через Claude Code или Antigravity

Скилл `lecture-notes` лежит в `.agents/skills/lecture-notes/SKILL.md` и подключён симлинком в `.claude/skills/lecture-notes`, поэтому автоматически подхватывается и в Antigravity, и в Claude Code.

Достаточно написать в чате:

> Сделай конспект лекции `/путь/к/лекции.mp4` и сохрани PDF в `~/Desktop`

Агент проведёт пошаговый пайплайн с изоляцией контекста через субагентов:
1. `prepare` — `ffprobe`, извлечение звука, кэшированная расшифровка Parakeet и превью-сетка из 6 кадров.
2. Оценка компоновки кадра по одной превью-картинке (`slides`, `board`, `screencast`, `talking`, опциональная область обрезки).
3. `extract-slides` — детерминированная нарезка кандидатов и склейка контакт-листов 3×3.
4. Быстрый субагент просматривает контакт-листы и сохраняет `dedup_decisions.json`, заодно помечая плохо снятые слайды (`poor`).
5. `apply-dedup` — объединяет слайды, делает лёгкие JPEG-копии для субагентов (полные PNG остаются для PDF) и строит `plan_input.txt` с маркерами слайдов внутри речи.
6. Быстрый текстовый субагент читает `plan_input.txt` и составляет семантический `plan.json` (границы глав строго по смене тем, единые обозначения формул, фильтрация перерывов и оргвопросов).
7. `build-sections` — нарезает транскрипт и генерирует для каждой главы `context.md` с картой соседних глав и общими обозначениями.
8. Параллельные субагенты пишут разделы в `agent/sections/output/section_NNN.md`. Кадры доски в PDF не идут: формулы с них переписываются в текст, полезные рисунки перерисовываются в SVG (`agent/figures/`), а слишком сложный рисунок вставляется кадром.
9. `digest-input` — валидирует все разделы и собирает полный текст конспекта для финальной вычитки стыков и написания `digest.md` (название, аннотация, план, словарь).
10. `render` — собирает `.pdf`, `.md`, `.tex`, `_transcript.txt`, `document.json` и `run.json`.

## Пошаговый CLI

Все локальные этапы доступны напрямую через `uv run frankenDoodle` (или `uv run frankenDoodle-skill`):

```bash
uv run frankenDoodle prepare lecture.mp4 --language ru
uv run frankenDoodle extract-slides <work_dir> --mode slides
# или для составного кадра (презентация справа + доска слева):
uv run frankenDoodle extract-slides <work_dir> --pane slides:478,0,1000,1000 --pane board:0,0,475,1000
uv run frankenDoodle apply-dedup <work_dir> --decisions <work_dir>/agent/dedup_decisions.json
uv run frankenDoodle build-sections <work_dir> --plan <work_dir>/agent/plan.json
uv run frankenDoodle digest-input <work_dir>
uv run frankenDoodle render <work_dir> --doc-language ru --detail detailed --out ~/Desktop
```

## Разработка и тесты

```bash
uv run pytest -q
uv run python -m compileall -q frankendoodle scripts tests
```

Структура проекта:

```text
frankendoodle/
  core/           конфигурация, модели данных, языки, кэш прогонов и утилиты
  ai/             Parakeet ASR, склейка и слияние дублей слайдов, разбиение и парсинг конспекта
  video/          ffmpeg, превью-сетки и детерминированная детекция слайдов
  render/         Markdown, LaTeX (tectonic) и ReportLab PDF-рендереры
  pipeline.py     разрешение рабочей папки и рендер итоговых файлов
  skill_cli.py    пошаговый CLI для скилла Claude Code и Antigravity
.agents/skills/   скилл `lecture-notes` (симлинк для Claude Code в `.claude/skills/`)
scripts/          бенчмарк Parakeet и загрузка курсов
tests/            модульные и интеграционные тесты
```
