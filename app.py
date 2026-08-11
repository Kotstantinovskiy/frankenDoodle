"""Streamlit-интерфейс к lecture2pdf.

    uv run streamlit run app.py
"""

from __future__ import annotations

import base64
import datetime as dt
import logging
import shutil
import time
from pathlib import Path

import streamlit as st

from lecture2pdf import hfcache, languages, library
from lecture2pdf.config import (
    DEFAULT_MLX_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_WHISPER_MLX,
    Settings,
    default_whisper_backend,
)
from lecture2pdf.llm import LLMError, OllamaClient
from lecture2pdf.support import is_supported_llm, support_lines
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException
from lecture2pdf.pipeline import STAGES, run_pipeline, work_dir_for
from lecture2pdf.transcribe import parakeet_runtime as asr_runtime
from lecture2pdf.render import latex_out
from lecture2pdf.utils import fmt_duration, fmt_ts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

st.set_page_config(page_title="lecture2pdf", page_icon="🎓", layout="wide")

# доля общего прогресса на каждый этап — иначе бар прыгает
STAGE_WEIGHTS = {
    "probe": 0.01,
    "audio": 0.03,
    "asr": 0.33,
    "slides": 0.18,
    "dedup": 0.09,
    "summary": 0.31,
    "digest": 0.03,
    "render": 0.02,
}
STAGE_TITLES = dict(STAGES)

ASR_LABELS = {"parakeet": "Parakeet", "whisper": "Whisper"}
# Замеры на реальной лекции, один и тот же кусок на M4 Pro
ASR_CAPTIONS = {
    "parakeet": (
        "NVIDIA Parakeet TDT 0.6B v3. Вдвое быстрее Whisper (RTFx 75 против 39) и "
        "лучше держит пунктуацию на длинных кусках. Знает 25 европейских языков, "
        "включая русский; язык определяет сам, подсказку с терминами не принимает."
    ),
    "whisper": (
        "OpenAI Whisper large-v3-turbo. Медленнее, зато 99 языков, явное указание "
        "языка и подсказка с терминами. Берите для языков за пределами Европы или "
        "если в лекции много специфического жаргона."
    ),
}

CAPTURE_LABELS = {
    "auto": "определить",
    "slides": "слайды",
    "board": "доска",
    "screencast": "экран",
}
CAPTURE_CAPTIONS = {
    "auto": (
        "Модель один раз посмотрит на сетку кадров и решит сама. Один вызов, "
        "результат кэшируется."
    ),
    "slides": (
        "Колода слайдов: ищем дискретные смены, склеиваем постепенное появление "
        "пунктов, отбрасываем кадры без текста."
    ),
    "board": (
        "Доска или флипчарт: смен нет, содержимое накапливается. Снимаем регулярно "
        "плюс кадр перед стиранием, лектора убираем медианой по времени."
    ),
    "screencast": (
        "Экран с кодом, терминалом, notebook: тоже снимаем регулярно, но без "
        "медианы — загораживать нечему."
    ),
}

INPAINT_LABELS = {"none": "оставить как есть", "qwen": "дорисовать"}
BACKEND_LABELS = {"ollama": "Ollama", "mlx": "MLX", "cuda": "CUDA"}
BACKEND_HELP = (
    "На чём считать конспект. Ollama работает и на Apple Silicon, и на NVIDIA; "
    "MLX — только Apple Silicon; CUDA — только NVIDIA, зато любые веса с Hugging Face."
)
# Что кому подходит и на каких размерах — иначе выбор угадывается вслепую
BACKEND_CAPTIONS = {
    "ollama": (
        "Универсальный вариант, работает везде и умеет картинки из коробки. "
        "Модель ставится одной командой `ollama pull`. Для 30–70B в 4 битах "
        "быстрее всего стартует и меньше всего возни."
    ),
    "mlx": (
        "Только Apple Silicon. На MoE-моделях 30–70B в 4 битах даёт прирост к "
        "Ollama; на моделях до 8B разница почти незаметна. Картинки требуют "
        "`uv sync --extra mlx-vision`, иначе слайды пойдут только текстом."
    ),
    "cuda": (
        "Только NVIDIA. Нужен, когда весов нет в реестре Ollama, требуется своя "
        "квантизация или конкретная ревизия репозитория. Ориентир по VRAM для 35B: "
        "bf16 ≈ 70 ГБ, 8 бит ≈ 35 ГБ, 4 бита ≈ 20 ГБ. До 8B хватает 8–16 ГБ."
    ),
}


# --------------------------------------------------------------------------- #
# Сайдбар
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=60, show_spinner=False)
def cuda_devices() -> list[tuple[str, str]]:
    """[(значение, подпись)] — «auto» плюс каждая видеокарта отдельно."""
    options = [("auto", "auto — распределить самому")]
    try:
        import torch

        if not torch.cuda.is_available():
            return options + [("cpu", "cpu — без видеокарты, очень долго")]
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            options.append(
                (f"cuda:{i}", f"cuda:{i} — {props.name}, {props.total_memory / 1e9:.0f} ГБ")
            )
    except ImportError:
        return options
    return options


def device_picker(label: str, key: str, help: str) -> str:
    devices = cuda_devices()
    values = [value for value, _ in devices]
    captions = dict(devices)
    return st.selectbox(
        label, values, format_func=captions.get, help=help, key=key
    )


@st.cache_data(ttl=20, show_spinner=False)
def ollama_models(host: str) -> list[str]:
    try:
        return OllamaClient(Settings(ollama_host=host)).list_models()
    except LLMError:
        return []


def sidebar() -> Settings:
    cfg = Settings()
    st.sidebar.title("🎓 lecture2pdf")

    with st.sidebar.expander("Модель конспекта", expanded=True):
        st.info("\n".join(support_lines()))
        cfg.llm_backend = st.radio(
            "Ускорение",
            ["ollama", "mlx", "cuda"],
            horizontal=True,
            format_func=BACKEND_LABELS.get,
            help=BACKEND_HELP,
            key="llm_backend",
        )
        st.caption(BACKEND_CAPTIONS[cfg.llm_backend])

        if cfg.llm_backend == "ollama":
            cfg.ollama_host = st.text_input("Хост Ollama", cfg.ollama_host)
            installed_all = ollama_models(cfg.ollama_host)
            installed = [model for model in installed_all if is_supported_llm(model)]
            unsupported = [model for model in installed_all if not is_supported_llm(model)]
            # выбранную модель держим в списке всегда: если Ollama на секунду
            # отвалится, список опустеет и Streamlit упадёт на чужом значении
            chosen = st.session_state.get("ollama_model")
            chosen_supported = {chosen} if chosen and is_supported_llm(chosen) else set()
            options = sorted({DEFAULT_OLLAMA_MODEL, *installed} | chosen_supported)
            index = options.index(DEFAULT_OLLAMA_MODEL) if DEFAULT_OLLAMA_MODEL in options else 0
            cfg.ollama_model = st.selectbox("Модель", options, index=index, key="ollama_model")
            if not installed:
                st.warning("Ollama не отвечает. Запустите приложение Ollama.")
            elif cfg.ollama_model not in installed:
                st.warning(f"Модель не скачана:\n\n`ollama pull {cfg.ollama_model}`")
            if unsupported:
                st.caption("Не поддерживаются и скрыты: " + ", ".join(unsupported))

        elif cfg.llm_backend == "mlx":
            cfg.mlx_model = st.text_input("Модель MLX", DEFAULT_MLX_MODEL, key="mlx_model")
            if not is_supported_llm(cfg.mlx_model):
                st.error("Эта LLM не поддерживается. Выберите Gemma 4 или Qwen 3.6.")

        else:
            cached = hfcache.list_cached_models()
            supported = [model for model in cached if model.supported]
            unsupported = [model for model in cached if not model.supported]
            if supported:
                options = [m.repo_id for m in supported]
                sizes = {m.repo_id: m for m in supported}
                cfg.hf_model = st.selectbox(
                    "Модель из кэша Hugging Face",
                    options,
                    format_func=lambda repo: f"{repo} · {sizes[repo].size_gb:.0f} ГБ",
                    key="hf_model",
                )
                # проверяем сами веса, а не галочку ниже: она ещё не отрисована
                if not sizes[cfg.hf_model].multimodal:
                    st.warning(
                        "У этих весов нет процессора изображений — слайды пойдут "
                        "текстом (OCR), даже если галочка ниже включена."
                    )
            else:
                st.warning(
                    "В кэше Hugging Face нет поддерживаемых моделей. "
                    "Скачайте и обновите страницу:\n\n"
                    "`uv run hf download Qwen/Qwen3.6-35B-A3B`"
                )
            if unsupported:
                st.caption(
                    "Не поддерживаются и недоступны для выбора: "
                    + ", ".join(model.repo_id for model in unsupported)
                )
            cfg.hf_device = device_picker(
                "Видеокарта",
                "hf_device",
                "auto раскладывает модель по всем видимым картам. Конкретная карта "
                "нужна, когда хочется гонять несколько видео параллельно — по процессу "
                "на карту.",
            )
            cfg.hf_load_4bit = st.checkbox(
                "Грузить в 4 бита", value=True,
                help="35B в bf16 требует ~70 ГБ VRAM, в 4 битах — около 20. "
                     "Нужен bitsandbytes; без него веса пойдут в bf16.",
            )
            st.caption(f"Кэш: `{hfcache.cache_root()}`")

        cfg.use_vision = st.checkbox(
            "Показывать модели слайды картинкой", value=True,
            help="Gemma 4 и Qwen 3.6 мультимодальны: по картинке они читают формулы и графики "
                 "заметно лучше, чем по OCR.",
        )
        cfg.thinking = st.checkbox(
            "Режим рассуждений", value=False,
            help="Качество чуть выше, время — в 2–4 раза больше. На трёхчасовой лекции это часы.",
        )
        cfg.detail = st.select_slider(
            "Подробность", options=["brief", "standard", "detailed"], value="standard",
            format_func={"brief": "кратко", "standard": "обычно", "detailed": "подробно"}.get,
            help="Сколько текста модель пишет по одному разделу: замеры на реальной "
                 "лекции — 208 / 320 / 548 слов. Покрытие материала при этом не "
                 "меняется, для него есть «Размер раздела» ниже.",
            key="detail",
        )
        cfg.target_section_chars = st.select_slider(
            "Размер раздела",
            options=[2000, 3000, 4000, 5500, 8000, 12000],
            value=5500,
            # ~845 знаков в минуту — замерено на живой лекции; для прикидки хватает
            format_func=lambda n: f"≈ {n / 845:.0f} мин речи",
            help="Сколько речи попадает в один раздел. Меньше — разделов больше, "
                 "конспект подробнее по материалу, но и вызовов модели больше "
                 "(время растёт примерно во столько же раз).",
            key="section_chars",
        )
        # огрызок в 700 знаков нормален для раздела на 5500 и явно лишний для 12000
        cfg.min_section_chars = max(300, cfg.target_section_chars // 8)
        cfg.num_ctx = st.select_slider(
            "Контекст модели", options=[8192, 16384, 32768, 65536], value=32768
        )
        cfg.temperature = st.slider(
            "Температура", 0.0, 1.0, 0.1, 0.05,
            help="Конспект — пересказ чужого материала, выдумывать тут нечего. "
                 "Выше 0.3 модель начинает добавлять формулировки от себя.",
        )

    with st.sidebar.expander("Распознавание речи", expanded=False):
        asr_family = st.radio(
            "Модель",
            ["parakeet", "whisper"],
            horizontal=True,
            format_func=ASR_LABELS.get,
            key="asr_family",
        )
        cfg.asr_backend = (
            "parakeet" if asr_family == "parakeet" else default_whisper_backend()
        )
        st.caption(ASR_CAPTIONS[asr_family])

        if asr_family == "whisper" and cfg.asr_backend == "mlx":
            cfg.whisper_model = st.selectbox(
                "Веса Whisper",
                [
                    DEFAULT_WHISPER_MLX,
                    "mlx-community/whisper-large-v3-mlx",
                    "mlx-community/whisper-medium-mlx",
                    "mlx-community/whisper-small-mlx",
                ],
                index=0,
                help="turbo — лучший компромисс: три часа лекции примерно за 8–15 минут.",
                key="whisper_model",
            )
        elif asr_family == "whisper":
            cfg.faster_whisper_model = st.selectbox(
                "Веса Whisper",
                ["large-v3", "large-v3-turbo", "medium", "small"],
                index=0,
                help="На Linux/NVIDIA Whisper запускается через faster-whisper.",
                key="faster_whisper_model",
            )

        if asr_runtime() != "mlx":
            cfg.asr_device = device_picker(
                "Видеокарта для распознавания",
                "asr_device",
                "На Apple Silicon этот выбор не нужен — там MLX. На Linux с NVIDIA "
                "распознавание можно увести на отдельную карту от модели конспекта.",
            )

        speech_codes = [None] + [lang.code for lang in languages.SPEECH_LANGUAGES]
        cfg.language = st.selectbox(
            "Язык лекции",
            speech_codes,
            index=speech_codes.index("ru"),
            format_func=lambda code: "определить автоматически"
            if code is None
            else f"{languages.native_name(code)} ({code})",
            help="То, на чём говорит лектор. Указанный язык распознаётся точнее, "
                 "чем автоопределение, особенно на первых секундах записи.",
            key="speech_language",
        )
        if asr_family == "parakeet":
            if cfg.language and cfg.language not in languages.PARAKEET_CODES:
                st.warning(
                    f"Parakeet не знает «{languages.native_name(cfg.language)}» — "
                    f"расшифровка пойдёт через Whisper."
                )
            else:
                st.caption(
                    "Parakeet определяет язык сам; выбор выше на него не влияет, "
                    "но решает, не нужно ли откатиться на Whisper."
                )

        cfg.asr_prompt = st.text_area(
            "Термины и тема (подсказка Whisper)", "", height=68,
            placeholder="матанализ, ряд Тейлора, гомоморфизм, Фурье",
            help="Пара строк со специфическими терминами заметно снижает число ошибок "
                 "распознавания. Работает только с Whisper — Parakeet подсказку не принимает.",
            disabled=asr_family == "parakeet",
        )

        doc_codes = [lang.code for lang in languages.DOCUMENT_LANGUAGES]
        cfg.doc_language = st.selectbox(
            "Язык конспекта",
            doc_codes,
            index=doc_codes.index("ru"),
            format_func=lambda code: f"{languages.native_name(code)} ({code})",
            help="На каком языке писать сам конспект. Может отличаться от языка "
                 "лекции: английскую лекцию можно законспектировать по-русски.",
            key="doc_language",
        )
        if cfg.doc_language not in languages.NATIVE_PROMPT_CODES:
            st.caption(
                f"Промпт для «{languages.native_name(cfg.doc_language)}» — английский "
                f"шаблон с указанием языка ответа. Родной промпт добавляется папкой "
                f"`lecture2pdf/prompts/{cfg.doc_language}/`."
            )

    with st.sidebar.expander("Слайды", expanded=False):
        cfg.capture_mode = st.radio(
            "Что на экране",
            ["auto", "slides", "board", "screencast"],
            horizontal=True,
            format_func=CAPTURE_LABELS.get,
            help="Колода слайдов, доска и экран с кодом устроены по-разному: у первой "
                 "есть дискретные смены, у остальных содержимое растёт непрерывно.",
            key="capture_mode",
        )
        st.caption(CAPTURE_CAPTIONS[cfg.capture_mode])

        if cfg.capture_mode == "board":
            cfg.board_interval = st.slider(
                "Снимать доску каждые, с", 10.0, 90.0, 20.0, 5.0,
                help="Между стираниями кадры всё равно схлопнутся в один — самый полный.",
            )
            cfg.person_removal = st.checkbox(
                "Убирать лектора с кадра", value=True,
                help="Медиана по соседним кадрам: человек движется, доска за ним — нет.",
            )
        elif cfg.capture_mode == "screencast":
            cfg.screencast_interval = st.slider(
                "Снимать экран каждые, с", 10.0, 120.0, 30.0, 5.0
            )

        cfg.sample_fps = st.select_slider(
            "Частота выборки кадров, к/с", options=[0.25, 0.5, 1.0, 2.0], value=0.5,
            help="0.5 = кадр раз в две секунды. Больше — точнее границы слайдов, но дольше разбор.",
        )
        cfg.min_slide_seconds = st.slider(
            "Минимальная длительность слайда, с", 2.0, 30.0, 6.0, 1.0,
            help="Всё, что мелькнуло короче, считается перелистыванием или анимацией.",
        )
        cfg.change_diff = st.slider(
            "Порог смены слайда", 0.002, 0.050, 0.006, 0.001, format="%.3f",
            help="Доля кадра, которая должна измениться. Меньше — чувствительнее "
                 "(поймает смену одной строки, но и бегущий по слайду курсор).",
        )
        cfg.dup_diff = st.slider(
            "Порог дедупликации", 0.001, 0.020, 0.005, 0.001, format="%.3f",
            help="Больше — агрессивнее считает похожие кадры одним слайдом.",
        )
        cfg.mask_live_video = st.checkbox(
            "Игнорировать врезку с камерой", value=True,
            help="Плашка с лектором шевелится в каждом кадре и одна перебивает порог "
                 "смены слайда, разваливая один слайд на несколько. Такие области "
                 "находятся автоматически по частоте изменений и исключаются из сравнения.",
        )
        cfg.llm_dedup = st.checkbox(
            "Сверять слайды моделью", value=True,
            help="Дополнительный проход: кадры показываются модели с вопросом, что "
                 "из этого одно и то же. Ловит хвост, который не берут пиксельные "
                 "метрики. Добавляет несколько минут.",
        )
        if cfg.llm_dedup:
            cfg.llm_dedup_window = st.slider(
                "Кадров в окне", 2, 9, 4,
                help="Модель видит окно кадров сразу, сама делит их на группы и "
                     "называет самый полный. Больше кадров — меньше вызовов и шире "
                     "контекст, но каждый кадр в сетке мельче и мелкий текст на нём "
                     "читается хуже.",
                key="llm_dedup_window",
            )
            cfg.llm_dedup_cols = 1 if cfg.llm_dedup_window <= 2 else 2

        st.divider()
        cfg.clean_slides = st.checkbox(
            "Чистить кадры", value=False,
            help="Обрезать кадр до доски или экрана и убрать с него лектора. "
                 "Заметно помогает на съёмке аудитории, где полкадра — стены и парты. "
                 "Стоит одного вызова модели на кадр плюс работа с видео.",
        )
        if cfg.clean_slides:
            cfg.clean_crop = st.checkbox(
                "Обрезать до доски", value=True,
                help="Модель называет прямоугольник доски, обрезка обычная — "
                     "ни один пиксель не дорисовывается.",
            )
            cfg.clean_person = st.checkbox(
                "Убирать лектора", value=True,
                help="Человек движется, поэтому в соседних кадрах закрытый им кусок "
                     "доски открыт: туда подставляются настоящие пиксели из записи.",
            )
            cfg.inpaint_backend = st.radio(
                "Если лектор не сдвинулся",
                ["none", "qwen"],
                horizontal=True,
                format_func=INPAINT_LABELS.get,
                help="Когда лектор простоял на месте всё окно, брать настоящие пиксели "
                     "неоткуда. Дорисовка — единственное место, где пиксели "
                     "придумываются; за пределами лектора кадр не меняется.",
                key="inpaint_backend",
            )
            if cfg.inpaint_backend == "qwen":
                st.caption(
                    "Qwen-Image-Edit, 20B: есть сборки под MLX и 4-битные кванты, "
                    "то есть на этом маке запустится."
                )
                st.warning(
                    "Модель перерисовывает кадр целиком и умеет продолжить оборванный "
                    "штрих — а значит, может дописать штрих, которого не было. "
                    "Для формул это худший вид ошибки."
                )
        cfg.max_slides_per_section = st.slider("Слайдов на раздел", 1, 6, 3)
        cfg.max_slides = st.number_input("Максимум слайдов", 10, 800, 250, 10)
        cfg.use_ocr = st.checkbox("OCR слайдов", value=True)
        cfg.drop_textless_slides = st.checkbox(
            "Отбрасывать кадры без текста", value=True,
            help="Убирает говорящую голову и заставки. Если презентация — сплошные схемы, снимите.",
        )

    with st.sidebar.expander("PDF", expanded=False):
        has_latex = latex_out.available()
        cfg.pdf_engine = st.radio(
            "Движок",
            ["auto", "latex", "reportlab"],
            horizontal=True,
            help=("LaTeX (tectonic) даёт настоящую вёрстку формул. "
                  + ("Найден." if has_latex else "Не найден: brew install tectonic")),
        )
        cfg.include_slides_in_pdf = st.checkbox("Вставлять слайды в PDF", value=True)
        cfg.include_timecodes = st.checkbox(
            "Показывать таймкоды", value=True,
            help="Интервал записи под заголовком раздела. Под самими слайдами "
                 "таймкодов нет — у раздела уже есть свой.",
        )

    return cfg


# --------------------------------------------------------------------------- #
# Основная страница
# --------------------------------------------------------------------------- #
def confirm_delete(record: library.RunRecord, cfg: Settings) -> None:
    """Подтверждение удаления: что именно исчезнет и сколько это байт.

    Удаление необратимо и стирает всю работу модели по видео, поэтому один
    случайный клик по корзине ничего снести не должен.
    """
    upload = library.uploaded_source(record, cfg.work_root)
    freed = record.size_bytes + (upload.stat().st_size if upload else 0)

    what = "расшифровку, слайды, конспекты разделов и готовый PDF"
    if upload:
        what += f", а также загруженный файл `{upload.name}`"
    st.warning(
        f"Удалить **{record.title}**? Это сотрёт {what} — "
        f"{freed / 1e6:.0f} МБ. Видео придётся считать заново."
    )
    yes, no, _ = st.columns([2, 2, 6])
    if yes.button("Удалить", key=f"yes_{record.work_dir.name}", type="primary", width="stretch"):
        try:
            library.delete_run(record, cfg.work_root)
        except (OSError, ValueError) as exc:
            st.error(f"Не удалось удалить: {exc}")
            return
        result = st.session_state.get("result")
        if result is not None and result.work_dir == record.work_dir:
            st.session_state.pop("result")
        st.session_state.pop("confirm_delete", None)
        st.rerun()
    if no.button("Отмена", key=f"no_{record.work_dir.name}", width="stretch"):
        st.session_state.pop("confirm_delete", None)
        st.rerun()


def show_library(cfg: Settings) -> None:
    """Список уже обработанных видео.

    Состояние сессии Streamlit живёт до перезагрузки страницы, а результаты
    лежат на диске — без этого списка после перезапуска до готового конспекта
    было не добраться.
    """
    runs = library.list_runs(cfg.work_root)
    if not runs:
        return

    total = sum(r.size_bytes for r in runs)
    # свёрнутый список спрятал бы подтверждение удаления вместе с собой
    pending = st.session_state.get("confirm_delete")
    if pending and pending not in {r.work_dir.name for r in runs}:
        st.session_state.pop("confirm_delete", None)  # папку убрали мимо интерфейса
        pending = None
    with st.expander(
        f"Уже обработанные видео ({len(runs)}) · {total / 1e6:.0f} МБ на диске",
        expanded=bool(pending) or not st.session_state.get("result"),
    ):
        for record in runs:
            key = record.work_dir.name
            left, middle, right, bin_col = st.columns([5, 3, 2, 0.7])
            with left:
                st.markdown(f"**{record.title}**")
                st.caption(f"`{record.source_name}`")
            with middle:
                finished = dt.datetime.fromtimestamp(record.finished_at)
                st.caption(
                    f"{finished:%d.%m.%Y %H:%M} · {fmt_duration(record.duration)}  \n"
                    f"разделов {record.sections} · слайдов {record.slides} · "
                    f"{record.size_bytes / 1e6:.0f} МБ"
                )
            with right:
                if record.has_output:
                    if st.button("Открыть", key=f"open_{key}", width="stretch"):
                        st.session_state["result"] = library.load_result(record, cfg)
                        st.rerun()
                else:
                    st.caption("файлы не найдены")
            with bin_col:
                if st.button(
                    "🗑", key=f"del_{key}", width="stretch",
                    help="Удалить весь кеш прогона: после этого видео посчитается заново",
                ):
                    st.session_state["confirm_delete"] = key
                    st.rerun()

            if st.session_state.get("confirm_delete") == key:
                confirm_delete(record, cfg)
            st.divider()
        st.caption(
            "Кнопки скачивания появятся ниже, когда конспект открыт. "
            f"Файлы лежат в `{cfg.work_root}`."
        )


def pick_video(cfg: Settings) -> Path | None:
    st.subheader("Видео лекции")
    tab_path, tab_upload = st.tabs(["Путь к файлу", "Загрузить"])

    with tab_path:
        raw = st.text_input(
            "Файл на диске",
            placeholder="/Users/me/Movies/lecture.mp4",
            help="Для трёхчасовых записей это правильный путь: файл не копируется.",
        )
        if raw.strip():
            path = Path(raw.strip().strip("'\"")).expanduser()
            if path.exists():
                return path
            st.error("Файл не найден")

    with tab_upload:
        uploaded = st.file_uploader(
            "Перетащите файл", type=["mp4", "mkv", "mov", "avi", "webm", "m4v", "mp3", "m4a", "wav"]
        )
        if uploaded is not None:
            target = Path(cfg.work_root) / "uploads" / uploaded.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != uploaded.size:
                with st.spinner("Сохраняю файл…"):
                    with target.open("wb") as fh:
                        shutil.copyfileobj(uploaded, fh)
            return target
    return None


class StageBoard:
    """Чеклист этапов: что уже позади, что идёт сейчас, что впереди.

    Одного общего прогресс-бара мало: у этапов совершенно разная длительность,
    и без списка непонятно, где именно застряло.
    """

    def __init__(self, container) -> None:
        self.total_bar = container.progress(0.0)
        self.total_line = container.empty()
        self.slots: dict[str, dict] = {}
        for stage, title in STAGES:
            row = container.container()
            self.slots[stage] = {
                "title": title,
                "label": row.empty(),
                "bar_slot": row.empty(),
                "bar": None,
                "started": None,
            }
            self._paint_pending(stage)

        self.offsets: dict[str, float] = {}
        acc = 0.0
        for stage, _ in STAGES:
            self.offsets[stage] = acc
            acc += STAGE_WEIGHTS.get(stage, 0.0)

        self.current: str | None = None
        self.t0 = time.time()

    # ---- отрисовка строк ----
    def _paint_pending(self, stage: str) -> None:
        slot = self.slots[stage]
        slot["label"].markdown(
            f"<span style='opacity:.45'>⚪ {slot['title']}</span>", unsafe_allow_html=True
        )

    def _paint_done(self, stage: str) -> None:
        slot = self.slots[stage]
        spent = fmt_duration(time.time() - slot["started"]) if slot["started"] else ""
        slot["bar_slot"].empty()
        slot["bar"] = None
        slot["label"].markdown(
            f"✅ {slot['title']} <span style='opacity:.6'>· {spent}</span>",
            unsafe_allow_html=True,
        )

    # ---- обновление ----
    def update(self, stage: str, fraction: float, message: str) -> None:
        slot = self.slots.get(stage)
        if slot is None:
            return
        if self.current != stage:
            if self.current:
                self._paint_done(self.current)
            self.current = stage
            slot["started"] = time.time()
            slot["bar"] = slot["bar_slot"].progress(0.0)

        fraction = min(1.0, max(0.0, fraction))
        if slot["bar"] is not None:
            slot["bar"].progress(fraction)
        spent = fmt_duration(time.time() - slot["started"])
        slot["label"].markdown(
            f"🔵 **{slot['title']}** — {message}  \n"
            f"<span style='opacity:.6'>идёт {spent}</span>",
            unsafe_allow_html=True,
        )

        total = self.offsets.get(stage, 0.0) + STAGE_WEIGHTS.get(stage, 0.0) * fraction
        self.total_bar.progress(min(1.0, total))
        self.total_line.markdown(
            f"<span style='opacity:.6'>Всего {min(1.0, total):.0%} · "
            f"прошло {fmt_duration(time.time() - self.t0)}</span>",
            unsafe_allow_html=True,
        )

    def finish(self) -> None:
        if self.current:
            self._paint_done(self.current)
            self.current = None
        self.total_bar.progress(1.0)


def request_stop() -> None:
    """Колбэк кнопки «Остановить».

    Выполняется уже в следующем прогоне скрипта — сам прогон прерывает
    Streamlit: клик по кнопке во время работы скрипта отменяет его на ближайшем
    обращении к интерфейсу, а такие обращения идут из показа прогресса
    непрерывно.
    """
    st.session_state["stopped"] = True


def run(video: Path, cfg: Settings) -> None:
    st.session_state.pop("stopped", None)
    header = st.empty()
    top = st.container()
    board = StageBoard(st.container())
    sections_box = st.expander("Разделы по мере готовности", expanded=True)
    section_area = sections_box.empty()

    # кнопку рисуем до начала работы: пока скрипт занят, в браузере остаётся
    # именно она, и нажатие на неё и есть способ его прервать
    stop_col, _ = top.columns([1, 4])
    stop_col.button(
        "⏹ Остановить", on_click=request_stop, width="stretch",
        help="Посчитанное останется в кэше: следующий запуск продолжит с этого места.",
    )

    state = {"titles": [], "t0": time.time()}

    def progress_fn(stage: str, fraction: float, message: str) -> None:
        board.update(stage, fraction, message)

    def on_section(section) -> None:
        state["titles"].append(
            f"**{section.index}. {section.title}**  \n"
            f"<span style='opacity:.6'>{fmt_ts(section.start, True)} – {fmt_ts(section.end, True)}</span>"
        )
        section_area.markdown(
            "\n\n".join(state["titles"][-12:]), unsafe_allow_html=True
        )

    header.info(f"Обрабатываю `{video.name}`. Окно можно не закрывать — прогресс сохраняется.")
    try:
        result = run_pipeline(video, cfg, progress_fn=progress_fn, on_section=on_section)
    except (RerunException, StopException):
        # так Streamlit прерывает скрипт по кнопке «Остановить» — это не ошибка,
        # и глушить её нельзя: без неё прогон не остановится
        raise
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"Не получилось на этапе «{STAGE_TITLES.get(board.current, board.current or '—')}»: {exc}"
        )
        # трассировка нужна редко — сообщение выше обычно уже говорит, что делать
        with st.expander("Подробности ошибки"):
            st.exception(exc)
        return

    board.finish()
    header.success(
        f"Готово за {fmt_duration(time.time() - state['t0'])} · "
        f"разделов: {len(result.doc.sections)} · слайдов: {len(result.doc.slides)} · "
        f"движок PDF: {result.engine}"
    )
    st.session_state["result"] = result
    st.session_state["cfg"] = cfg


def show_result() -> None:
    result = st.session_state.get("result")
    if not result:
        return
    doc = result.doc

    for warning in result.warnings:
        st.warning(warning)

    st.header(doc.title)
    left, right = st.columns([3, 1])
    with right:
        for path, label, mime in (
            (result.pdf_path, "⬇️ PDF", "application/pdf"),
            (result.md_path, "⬇️ Markdown", "text/markdown"),
            (result.tex_path, "⬇️ LaTeX", "text/x-tex"),
            (result.transcript_path, "⬇️ Расшифровка", "text/plain"),
        ):
            if path and Path(path).exists():
                st.download_button(
                    label,
                    Path(path).read_bytes(),
                    file_name=Path(path).name,
                    mime=mime,
                    width="stretch",
                )
        st.caption(f"Рабочая папка:\n`{result.work_dir}`")

    with left:
        if doc.abstract:
            st.markdown(doc.abstract)

    tabs = st.tabs(["📄 PDF", "🖼 Слайды", "📚 Конспект", "🗣 Расшифровка"])

    with tabs[0]:
        pdf_path = Path(result.pdf_path) if result.pdf_path else None
        if pdf_path and pdf_path.exists():
            size_mb = pdf_path.stat().st_size / 1e6
            st.caption(f"{pdf_path.name} · {size_mb:.1f} МБ")
            if size_mb < 25:
                data = base64.b64encode(pdf_path.read_bytes()).decode()
                st.markdown(
                    f'<iframe src="data:application/pdf;base64,{data}" '
                    f'width="100%" height="820" style="border:1px solid #ddd;border-radius:6px"></iframe>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("PDF крупный — откройте его кнопкой скачивания.")

    with tabs[1]:
        if not doc.slides:
            st.info("Слайды не найдены.")
        else:
            st.caption(f"Уникальных слайдов: {len(doc.slides)}")
            columns = st.columns(3)
            for i, slide in enumerate(doc.slides):
                with columns[i % 3]:
                    if Path(slide.image).exists():
                        st.image(slide.image, width="stretch")
                    times = ", ".join(fmt_ts(s, True) for s, _ in slide.occurrences[:4])
                    st.caption(f"Слайд {slide.index} · {times}")

    with tabs[2]:
        if doc.outline:
            st.markdown("#### План")
            st.markdown("\n".join(f"{i}. {item}" for i, item in enumerate(doc.outline, 1)))
        for section in doc.sections:
            with st.expander(
                f"{section.index}. {section.title}  ·  "
                f"{fmt_ts(section.start, True)}–{fmt_ts(section.end, True)}"
            ):
                st.markdown(section.body_md)
        if doc.glossary:
            st.markdown("#### Словарь терминов")
            for term, definition in doc.glossary:
                st.markdown(f"- **{term}** — {definition}")

    with tabs[3]:
        text = "\n".join(
            f"[{fmt_ts(s.start, True)}] {s.text}" for s in result.transcript.segments
        )
        st.text_area("Расшифровка", text, height=600, label_visibility="collapsed")


# --------------------------------------------------------------------------- #
def main() -> None:
    cfg = sidebar()

    st.title("Конспект видеолекции в PDF")
    st.caption(
        "Речь распознаётся локальным Parakeet, слайды снимаются с экрана и дедуплицируются, "
        "конспект пишет Gemma 4 или Qwen 3.6. Формулы попадают в PDF в LaTeX."
    )

    show_library(cfg)

    video = pick_video(cfg)
    if video:
        work = work_dir_for(video, cfg)
        cached = (work / f"transcript_{cfg.asr_key()}.json").exists()
        if st.session_state.get("stopped"):
            st.warning(
                "Остановлено. Всё, что успело посчитаться, лежит в кэше — "
                "«Собрать конспект» продолжит с того же места, а не с начала."
            )
        columns = st.columns([1, 2])
        with columns[0]:
            start = st.button("Собрать конспект", type="primary", width="stretch")
        with columns[1]:
            if cached:
                st.caption("Расшифровка для этого файла уже есть — этап пропустится.")
            else:
                st.caption(
                    "Ориентир для трёх часов записи: 10–20 мин расшифровка, "
                    "5–10 мин слайды, 15–40 мин конспект."
                )
        if start:
            run(video, cfg)

    show_result()


main()
