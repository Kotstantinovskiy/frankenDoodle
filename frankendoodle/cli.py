"""Консольный запуск — то же самое, что в Streamlit, но без браузера.

    uv run frankenDoodle lecture.mp4 --detail detailed --out ~/Desktop
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from .ai import prompting
from .core import languages
from .core.config import DEFAULT_HF_MODEL, Settings
from .core.support import require_supported_llm, support_lines
from .core.utils import fmt_duration
from .pipeline import STAGES, run_pipeline


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="frankenDoodle",
        description="Конспект видеолекции локально (Gemma 4/Qwen 3.6 + Parakeet)",
    )
    p.add_argument("video", type=Path, nargs="?", help="путь к видеофайлу")
    p.add_argument("--out", type=Path, default=None, help="куда положить результат")
    p.add_argument("--backend", choices=["ollama", "mlx", "cuda", "vllm"], default="ollama")
    p.add_argument("--model", default=None, help="переопределить модель LLM")
    p.add_argument(
        "--precision",
        choices=["4bit", "8bit", "bf16"],
        default="4bit",
        help="cuda: точность весов (4bit — bitsandbytes NF4, 8bit — LLM.int8, bf16 — как есть)",
    )
    p.add_argument("--fp16", action="store_true", help=argparse.SUPPRESS)  # старое имя --precision bf16
    p.add_argument(
        "--device",
        default=None,
        help="видеокарта для всех моделей: auto | cpu | cuda:0 | cuda:1 …",
    )
    p.add_argument("--asr-device", default=None, help="видеокарта только для распознавания")
    p.add_argument("--sam-device", default=None, help="видеокарта только для SAM 2")
    p.add_argument(
        "--vllm-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-совместимый endpoint vLLM",
    )
    p.add_argument(
        "--llm-concurrency",
        type=int,
        default=1,
        help="одновременных запросов к модели (разделы для vLLM, потоки чистки кадров)",
    )
    p.add_argument(
        "--asr-batch-size", type=int, default=1, help="кусков Parakeet в одном GPU-батче"
    )
    p.add_argument(
        "--language",
        default="ru",
        choices=[lang.code for lang in languages.PARAKEET_LANGUAGES] + [""],
        help="язык лекции ('' — автоопределение)",
    )
    p.add_argument(
        "--doc-language",
        default="ru",
        choices=[lang.code for lang in languages.DOCUMENT_LANGUAGES],
        help="язык конспекта",
    )
    p.add_argument(
        "--languages", action="store_true", help="показать список языков и выйти"
    )
    p.add_argument(
        "--supported-models",
        action="store_true",
        help="показать поддерживаемые семейства LLM/ASR и выйти",
    )
    p.add_argument("--detail", choices=["brief", "standard", "detailed"], default="standard")
    p.add_argument(
        "--section-chars",
        type=int,
        default=5500,
        help="сколько речи в одном разделе, знаков (~845 знаков ≈ минута речи)",
    )
    p.add_argument("--pdf-engine", choices=["auto", "latex", "reportlab"], default="auto")
    p.add_argument(
        "--keep-camera-pane",
        action="store_true",
        help="составной кадр (камера рядом со слайдами) не резать: оставлять кадр целиком",
    )
    p.add_argument(
        "--capture-mode",
        choices=["auto", "slides", "board", "screencast"],
        default="auto",
        help="что на экране: колода слайдов, доска или экран с кодом (auto — спросить модель)",
    )
    p.add_argument(
        "--no-llm-dedup", action="store_true", help="не сверять похожие слайды моделью"
    )
    p.add_argument(
        "--clean-slides",
        action="store_true",
        help="обрезать кадры до доски/экрана и убирать с них лектора",
    )
    p.add_argument(
        "--no-live-mask",
        action="store_true",
        help="не исключать врезку с камерой из сравнения кадров",
    )
    p.add_argument("--thinking", action="store_true", help="включить reasoning-режим (медленно)")
    p.add_argument("--no-slides-in-pdf", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _done(state: dict, titles: dict, animate: bool) -> None:
    """Отметить завершённый этап и показать, сколько он занял."""
    line = (
        f"  ✔ {titles.get(state['stage'], state['stage'])} — "
        f"{fmt_duration(time.time() - state['stage_t0'])}"
    )
    print(f"\r{line:<96}" if animate else line, flush=True)


def _print_languages() -> None:
    native = set(prompting.available_languages())
    print("Язык конспекта (--doc-language):")
    for lang in languages.DOCUMENT_LANGUAGES:
        mark = "промпт на этом языке" if lang.code in native else "английский промпт"
        print(f"  {lang.code:<4} {lang.native:<12} — {mark}")
    print("\nЯзык лекции (--language), плюс '' для автоопределения:")
    # ровно тот список, что принимает --language: остальные языки Parakeet не знает
    codes = "  ".join(f"{l.code} {l.native}" for l in languages.PARAKEET_LANGUAGES)
    print("  " + codes)


def _print_supported_models() -> None:
    print("Поддерживаемые модели:")
    for line in support_lines():
        print(f"  {line}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.languages:
        _print_languages()
        return 0
    if args.supported_models:
        _print_supported_models()
        return 0
    if args.video is None:
        _parser().error("не указан видеофайл")
    # без -v логи молчат: иначе они перебивают бегущий прогресс-бар
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = Settings(
        llm_backend=args.backend,
        language=args.language or None,
        doc_language=args.doc_language,
        detail=args.detail,
        pdf_engine=args.pdf_engine,
        capture_mode=args.capture_mode,
        split_layout=not args.keep_camera_pane,
        llm_dedup=not args.no_llm_dedup,
        clean_slides=args.clean_slides,
        mask_live_video=not args.no_live_mask,
        thinking=args.thinking,
        include_slides_in_pdf=not args.no_slides_in_pdf,
        vllm_base_url=args.vllm_url,
        llm_concurrency=max(1, args.llm_concurrency),
        asr_batch_size=max(1, args.asr_batch_size),
    )
    cfg.apply_section_chars(args.section_chars)
    if args.backend == "cuda":
        cfg.set_hf_precision("bf16" if args.fp16 else args.precision)
    else:
        cfg.set_hf_precision("bf16")  # квантизация есть только у локальной CUDA-загрузки
    if args.device:
        cfg.hf_device = cfg.asr_device = cfg.sam_device = args.device
    if args.asr_device:
        cfg.asr_device = args.asr_device
    if args.sam_device:
        cfg.sam_device = args.sam_device
    if args.model:
        if args.backend == "ollama":
            cfg.ollama_model = args.model
        elif args.backend == "mlx":
            cfg.mlx_model = args.model
        else:
            cfg.hf_model = args.model
    if args.backend in ("cuda", "vllm") and not cfg.hf_model:
        _parser().error(
            f"для --backend {args.backend} нужна модель: --model <репозиторий>, "
            f"например --model {DEFAULT_HF_MODEL} (см. `uv run hf download`)"
        )
    try:
        require_supported_llm(cfg.llm_model_id)
    except ValueError as exc:
        _parser().error(str(exc))

    titles = dict(STAGES)
    order = [s for s, _ in STAGES]
    state = {"stage": "", "t0": time.time(), "stage_t0": time.time()}
    # бегущий бар имеет смысл только в терминале: в файле и в пайпе от \r
    # остаётся каша, а под -v он всё равно перемешается с логами
    animate = sys.stdout.isatty() and not args.verbose

    def report(stage: str, fraction: float, message: str) -> None:
        if stage != state["stage"]:
            if state["stage"]:
                _done(state, titles, animate)
            state["stage"] = stage
            state["stage_t0"] = time.time()
            step = order.index(stage) + 1 if stage in order else 0
            print(f"\n▶ [{step}/{len(order)}] {titles.get(stage, stage)}", flush=True)
        if not animate:
            print(f"    {fraction:5.0%}  {message}", flush=True)
            return
        filled = int(fraction * 24)
        bar = "█" * filled + "·" * (24 - filled)
        print(f"\r  [{bar}] {fraction:5.0%}  {message[:66]:<66}", end="", flush=True)

    try:
        result = run_pipeline(args.video, cfg, progress_fn=report)
    except Exception as exc:  # noqa: BLE001
        stage = titles.get(state["stage"], state["stage"]) or "—"
        print(f"\n\nОшибка на этапе «{stage}»: {exc}", file=sys.stderr)
        return 1

    if state["stage"]:
        _done(state, titles, animate)
    elapsed = time.time() - state["t0"]
    print(f"\nГотово за {fmt_duration(elapsed)} · движок PDF: {result.engine}")
    for warning in result.warnings:
        print(f"  ! {warning}")

    paths = [p for p in (result.pdf_path, result.md_path, result.tex_path, result.transcript_path) if p]
    if args.out:
        out_dir = args.out.expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            shutil.copy2(path, out_dir / path.name)
        print(f"Файлы скопированы в {out_dir}")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
