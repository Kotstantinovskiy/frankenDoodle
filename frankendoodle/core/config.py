"""Настройки пайплайна. Один dataclass — он же то, что показывает Streamlit в сайдбаре."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_OLLAMA_MODEL = "qwen3.6:35b-a3b"
DEFAULT_MLX_MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
DEFAULT_HF_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_PARAKEET_HF = "nvidia/parakeet-tdt-0.6b-v3"  # те же веса для transformers
DEFAULT_SAM2 = "facebook/sam2.1-hiera-tiny"


@dataclass
class Settings:
    # ---------- LLM ----------
    llm_backend: str = "ollama"  # ollama | mlx | cuda | vllm
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_host: str = "http://127.0.0.1:11434"
    mlx_model: str = DEFAULT_MLX_MODEL
    hf_model: str = ""  # репозиторий из кэша Hugging Face, для cuda/vllm
    hf_load_4bit: bool = True  # без этого 35B требует ~70 ГБ VRAM вместо ~20
    hf_load_8bit: bool = False  # LLM.int8: точнее 4 бит и заметно компактнее bf16
    hf_device: str = "auto"
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_api_key: str = "EMPTY"
    llm_concurrency: int = 1  # vLLM: сколько разделов отправлять одновременно
    num_ctx: int = 32768
    temperature: float = 0.1
    max_tokens: int = 1600
    thinking: bool = False  # reasoning-режим Qwen: заметно медленнее на 60+ вызовах
    vision_max_width: int = 1100  # больше — читаемее формулы, но дороже prefill
    llm_timeout: float = 900.0

    # ---------- ASR ----------
    # Единственный поддерживаемый ASR — Parakeet (25 европейских языков).
    parakeet_model: str = DEFAULT_PARAKEET
    asr_device: str = "auto"  # auto | cpu | cuda:0 | cuda:1 …
    language: str | None = "ru"  # None => автоопределение
    asr_batch_size: int = 1  # Parakeet/Transformers: кусков на один GPU-вызов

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
    # Предохранитель против склейки всей лекции в один слайд. Модель видит
    # только окно из нескольких кадров, окна перекрываются на один, и на доске,
    # которую дописывают непрерывно, каждая соседняя пара честно выглядит
    # «одним и тем же». Замер на 20 минутах у доски: 37 кадров -> 2. Поэтому
    # группа режется там, где кадр ушёл от её начала дальше этого порога.
    dedup_drift: float = 0.02
    llm_dedup_window: int = 4  # кадров в одном окне (перекрытие — один кадр)
    llm_dedup_cols: int = 2  # колонок в сетке: 4 кадра => 2×2

    # ---------- Чистка кадров ----------
    # Кадр с доской почти всегда содержит лишнее: стены, окна, стол, самого
    # лектора перед написанным. После удаления лектора SAM уточняет грубую
    # VLM-рамку доски; тесная обрезка делает кадр читаемее и дешевле по токенам.
    clean_slides: bool = False
    clean_crop: bool = True  # обрезать до доски/слайда
    clean_person: bool = True  # убирать лектора
    clean_min_area: float = 0.25  # рамка меньше четверти кадра — скорее ошибка
    # Окно, из которого берутся настоящие пиксели вместо лектора. Замеры на
    # лекции у доски: посторонних пикселей в рамке 24.8% до чистки, 5.8% при
    # окне 90 с, 3.4% при 150 с; дальше (240 с, 360 с) не улучшается.
    clean_window: float = 150.0
    clean_samples: int = 15
    # Рамку лектора на опорном кадре называет VLM, а SAM 2 превращает её в
    # точную маску и ведёт по соседним кадрам. Эти пиксели не входят в медиану.
    sam_model: str = DEFAULT_SAM2
    sam_device: str = "auto"  # auto | cpu | cuda:0 | cuda:1 …
    sam_mask_dilation: int = 9  # небольшой запас вокруг волос и краёв одежды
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
    # Составной кадр (камера с лектором рядом со слайдами): при автоопределении
    # режима модель показывает панель с материалом, остальное вырезается
    split_layout: bool = True

    # ---------- Разбиение на разделы ----------
    target_section_chars: int = 5500
    # огрызок в ~700 знаков нормален для раздела на 5500 и явно лишний для 12000,
    # поэтому минимум считается от цели: см. `apply_section_chars`
    min_section_chars: int = max(300, 5500 // 8)
    max_slides_per_section: int = 3

    # ---------- Документ ----------
    doc_language: str = "ru"
    detail: str = "standard"  # brief | standard | detailed
    pdf_engine: str = "auto"  # auto | latex | reportlab
    include_slides_in_pdf: bool = True
    include_timecodes: bool = True

    # ---------- Инфраструктура ----------
    work_root: Path = field(default=Path.home() / ".cache" / "frankenDoodle")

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
        if self.llm_backend in {"cuda", "vllm"}:
            return self.hf_model
        return self.ollama_model

    @property
    def hf_quantization(self) -> str:
        """Фактическая точность весов CUDA-бэкенда.

        INT8 имеет приоритет, чтобы старые конфиги, где ``hf_load_4bit`` не
        задавался и получил значение по умолчанию, можно было явно перевести
        на 8 бит одним новым флагом.
        """
        if self.hf_load_8bit:
            return "int8"
        if self.hf_load_4bit:
            return "int4"
        return "bf16"

    def apply_section_chars(self, target: int) -> None:
        """Размер раздела и согласованный с ним минимальный «огрызок»."""
        self.target_section_chars = int(target)
        self.min_section_chars = max(300, int(target) // 8)

    def set_hf_precision(self, precision: str) -> None:
        """Точность весов CUDA-бэкенда: 4bit | 8bit | bf16."""
        self.hf_load_4bit = precision == "4bit"
        self.hf_load_8bit = precision == "8bit"

    # Ключи кэша: меняем только то, что реально влияет на конкретный этап,
    # чтобы правка температуры не заставляла заново транскрибировать 3 часа.
    @property
    def asr_model_id(self) -> str:
        return self.parakeet_model

    def asr_key(self) -> str:
        # Язык Parakeet как подсказку не получает, а видеокарта решает только,
        # где считать, а не что получится — их в ключе нет.
        return _key(["parakeet", self.parakeet_model])

    def slides_key(self) -> str:
        return _key(
            [
                "single-clean-v2",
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
            ]
        )

    def dedup_key(self) -> str:
        """Отдельно от llm_key: смена режима сверки не должна стирать конспекты."""
        return _key(
            ["visual-review-v2", self.llm_dedup, self.llm_dedup_window, self.llm_dedup_cols]
        )

    def clean_key(self) -> str:
        """Ключ чистки кадров: обрезка и удаление лектора меняют сами картинки."""
        return _key(
            [
                "person-mask-patch-v2",
                self.clean_slides,
                self.clean_crop,
                self.clean_person,
                self.clean_min_area,
                self.clean_window,
                self.clean_samples,
                self.sam_model,
                self.sam_device,
                self.sam_mask_dilation,
            ]
        )

    def vision_key(self) -> str:
        """Ключ визуальных вызовов (сверка слайдов, вид записи).

        От `llm_key` отличается тем, что не зависит от подробности конспекта:
        переключение «Подробность» не должно заставлять заново сверять слайды.
        """
        return _key(
            [
                self.llm_backend,
                self.llm_model_id,
                self.temperature,
                self.max_tokens,
                self.thinking,
                self.vision_max_width,
                self.hf_quantization,
                self.doc_language,
            ]
        )

    def llm_key(self) -> str:
        return _key([self.vision_key(), self.detail])


def _key(parts: list) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, default=str).encode()).hexdigest()[:12]
