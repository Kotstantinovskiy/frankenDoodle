"""Настройки пайплайна. Один dataclass — он же то, что показывает Streamlit в сайдбаре."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_OLLAMA_MODEL = "qwen3.6:35b-a3b"
DEFAULT_MLX_MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
DEFAULT_HF_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_WHISPER_MLX = "mlx-community/whisper-large-v3-turbo"
DEFAULT_PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_PARAKEET_HF = "nvidia/parakeet-tdt-0.6b-v3"  # те же веса для transformers


def default_whisper_backend() -> str:
    """Whisper implementation appropriate for the current platform."""
    return "mlx" if sys.platform == "darwin" else "faster-whisper"


@dataclass
class Settings:
    # ---------- LLM ----------
    llm_backend: str = "ollama"  # ollama | mlx | cuda
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_host: str = "http://127.0.0.1:11434"
    mlx_model: str = DEFAULT_MLX_MODEL
    hf_model: str = ""  # репозиторий из кэша Hugging Face, для бэкенда cuda
    hf_load_4bit: bool = True  # без этого 35B требует ~70 ГБ VRAM вместо ~20
    hf_device: str = "auto"
    num_ctx: int = 32768
    temperature: float = 0.1
    max_tokens: int = 1600
    thinking: bool = False  # reasoning-режим Qwen: заметно медленнее на 60+ вызовах
    use_vision: bool = True  # отдавать модели картинку слайда, а не только OCR
    vision_max_width: int = 1100  # больше — читаемее формулы, но дороже prefill
    llm_timeout: float = 900.0

    # ---------- ASR ----------
    # parakeet вдвое быстрее whisper и лучше держит пунктуацию на длинных
    # кусках, но знает только 25 европейских языков и не принимает подсказку
    asr_backend: str = "parakeet"  # public families: parakeet | whisper
    parakeet_model: str = DEFAULT_PARAKEET
    asr_device: str = "auto"  # auto | cpu | cuda:0 | cuda:1 …
    whisper_model: str = DEFAULT_WHISPER_MLX
    faster_whisper_model: str = "large-v3"
    language: str | None = "ru"  # None => автоопределение
    asr_prompt: str = ""  # тема/термины лекции — заметно чинит распознавание жаргона

    # ---------- Слайды ----------
    sample_fps: float = 0.5  # как часто дёргаем кадры для детекции смены слайда
    hash_size: int = 16  # dHash NxN => N*N бит
    # Основной критерий смены слайда — доля заметно изменившихся участков кадра.
    # Средняя разница яркости и dHash здесь бесполезны: слайды одной презентации
    # сделаны по общему шаблону и отличаются тонкими строками текста (замеры:
    # разные слайды дают 0.018–0.029, один и тот же слайд — 0.000).
    change_diff: float = 0.006
    change_hash: float = 0.14  # грубая подстраховка на резкую смену сцены
    dup_diff: float = 0.005  # глобальная дедупликация (слайд показали повторно)
    dup_hash: float = 0.05
    build_hash: float = 0.20  # «слайд с постепенным появлением пунктов»
    # Врезка с камерой лектора шевелится в каждом кадре и одна перебивает
    # порог смены слайда, разваливая один слайд на пять «разных».
    mask_live_video: bool = True
    live_ratio: float = 0.30  # доля кадров, в которых участок должен меняться
    # Финальная проверка мультимодальной моделью: «это один слайд или разные?»
    llm_dedup: bool = True
    llm_dedup_window: int = 4  # кадров в одном окне (перекрытие — один кадр)
    llm_dedup_cols: int = 2  # колонок в сетке: 4 кадра => 2×2

    # ---------- Чистка кадров ----------
    # Кадр с доской почти всегда содержит лишнее: стены, окна, стол, самого
    # лектора перед написанным. Обрезка по рамке доски и удаление лектора
    # делают слайд читаемым и заметно дешевле по токенам.
    clean_slides: bool = False
    clean_crop: bool = True  # обрезать до доски/слайда
    clean_person: bool = True  # убирать лектора
    # Чем закрашивать место, где лектор простоял всё окно и медиана не помогла.
    # Qwen-Image-Edit правит кадр по инструкции и потому может дописать штрих,
    # которого не было, — поэтому её вывод берётся только внутри маски лектора.
    inpaint_backend: str = "none"  # none | qwen
    qwen_image_model: str = "Qwen/Qwen-Image-Edit-2509"
    inpaint_device: str = "auto"
    # 20B в bf16 — около 40 ГБ; без поблочной выгрузки модель не поместится
    # почти никуда. Медленнее, но хотя бы запускается.
    inpaint_offload: bool = True
    # Предохранитель: если «следом лектора» оказалась половина рамки, значит
    # посчиталось не то. Стереть доску хуже, чем оставить человека, поэтому
    # дорисовка в таком случае просто не делается.
    person_mask_limit: float = 0.5
    person_mask_frame: float = 0.10  # и не больше доли всего кадра
    clean_min_area: float = 0.25  # рамка меньше четверти кадра — скорее ошибка
    # Окно, из которого берутся настоящие пиксели вместо лектора. Замеры на
    # лекции у доски: посторонних пикселей в рамке 24.8% до чистки, 5.8% при
    # окне 90 с, 3.4% при 150 с; дальше (240 с, 360 с) не улучшается.
    clean_window: float = 150.0
    clean_samples: int = 15
    # Колода слайдов, доска и экран с кодом устроены по-разному: у первой есть
    # дискретные смены, у остальных — непрерывно растущий холст.
    capture_mode: str = "auto"  # auto | slides | board | screencast
    board_interval: float = 20.0  # как часто снимать доску, секунды
    screencast_interval: float = 30.0
    person_removal: bool = True  # медиана по времени убирает лектора с доски
    stabilise_camera: bool = True  # снимать только там, где камера стоит
    board_target_frames: int = 70  # к скольким снимкам доски стремимся
    camera_tolerance: int = 6  # допустимый дрожащий сдвиг, пикселей
    median_window: float = 40.0  # ширина окна медианы: лектор должен успеть уйти
    min_slide_seconds: float = 6.0
    max_slides: int = 250
    slide_max_width: int = 1600
    # запись экрана почти всегда приезжает в чёрной рамке — она съедает
    # место в PDF и токены при отправке слайда модели
    crop_borders: bool = True
    drop_textless_slides: bool = True  # выкидывать «говорящую голову» без текста
    min_slide_chars: int = 12
    use_ocr: bool = True

    # ---------- Разбиение на разделы ----------
    target_section_chars: int = 5500
    min_section_chars: int = 700
    max_slides_per_section: int = 3

    # ---------- Документ ----------
    doc_language: str = "ru"
    detail: str = "standard"  # brief | standard | detailed
    pdf_engine: str = "auto"  # auto | latex | reportlab
    include_slides_in_pdf: bool = True
    include_timecodes: bool = True

    # ---------- Инфраструктура ----------
    work_root: Path = field(default=Path.home() / ".cache" / "lecture2pdf")

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["work_root"] = str(self.work_root)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        d = dict(d)
        if "work_root" in d:
            d["work_root"] = Path(d["work_root"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @property
    def llm_model_id(self) -> str:
        if self.llm_backend == "mlx":
            return self.mlx_model
        if self.llm_backend == "cuda":
            return self.hf_model
        return self.ollama_model

    # Ключи кэша: меняем только то, что реально влияет на конкретный этап,
    # чтобы правка температуры не заставляла заново транскрибировать 3 часа.
    def effective_asr_backend(self) -> str:
        """Реально используемый бэкенд.

        Parakeet знает только европейские языки; если выбран японский или
        арабский, молча считать его на нём нельзя — откатываемся на Whisper.
        """
        from . import languages

        if (
            self.asr_backend == "parakeet"
            and self.language
            and self.language not in languages.PARAKEET_CODES
        ):
            return default_whisper_backend()
        return self.asr_backend

    @property
    def asr_model_id(self) -> str:
        backend = self.effective_asr_backend()
        if backend == "parakeet":
            return self.parakeet_model
        if backend == "faster-whisper":
            return self.faster_whisper_model
        return self.whisper_model

    def asr_key(self) -> str:
        return _key(
            [
                self.effective_asr_backend(),
                self.parakeet_model,
                self.whisper_model,
                self.faster_whisper_model,
                self.language,
                self.asr_prompt,
                self.asr_device,  # int8 на CPU и float16 на GPU дают разный текст
            ]
        )

    def slides_key(self) -> str:
        return _key(
            [
                self.sample_fps,
                self.hash_size,
                self.change_diff,
                self.change_hash,
                self.dup_diff,
                self.dup_hash,
                self.build_hash,
                self.mask_live_video,
                self.live_ratio,
                self.capture_mode,
                self.board_interval,
                self.screencast_interval,
                self.person_removal,
                self.stabilise_camera,
                self.board_target_frames,
                self.camera_tolerance,
                self.median_window,
                self.min_slide_seconds,
                self.max_slides,
                self.slide_max_width,
                self.crop_borders,
                self.drop_textless_slides,
                self.min_slide_chars,
                self.use_ocr,
            ]
        )

    def dedup_key(self) -> str:
        """Отдельно от llm_key: смена режима сверки не должна стирать конспекты."""
        return _key(
            [self.llm_dedup_window, self.llm_dedup_cols]
        )

    def clean_key(self) -> str:
        """Ключ чистки кадров: обрезка и удаление лектора меняют сами картинки."""
        return _key(
            [
                self.clean_slides,
                self.clean_crop,
                self.clean_person,
                self.inpaint_backend,
                self.qwen_image_model if self.inpaint_backend == "qwen" else "",
                self.clean_min_area,
                self.person_mask_limit,
                self.person_mask_frame,
            ]
        )

    def llm_key(self) -> str:
        return _key(
            [
                self.llm_backend,
                self.llm_model_id,
                self.temperature,
                self.max_tokens,
                self.thinking,
                self.use_vision,
                self.hf_load_4bit,
                self.doc_language,
                self.detail,
            ]
        )


def _key(parts: list) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, default=str).encode()).hexdigest()[:12]
