"""Консольный запуск — то же самое, что в Streamlit, но без браузера.

    uv run lecture2pdf lecture.mp4 --detail detailed --out ~/Desktop
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from . import languages, prompting
from .config import Settings, default_whisper_backend
from .pipeline import STAGES, run_pipeline
from .support import require_supported_llm, support_lines
from .utils import fmt_duration


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lecture2pdf",
        description="Конспект видеолекции локально (Gemma 4/Qwen 3.6 + Whisper/Parakeet)",
    )
    p.add_argument("video", type=Path, nargs="?", help="путь к видеофайлу")
    p.add_argument("--out", type=Path, default=None, help="куда положить результат")
    p.add_argument("--backend", choices=["ollama", "mlx", "cuda"], default="ollama")
    p.add_argument("--model", default=None, help="переопределить модель LLM")
    p.add_argument("--fp16", action="store_true", help="cuda: грузить веса в bf16, а не в 4 бита")
    p.add_argument(
        "--asr",
        choices=["parakeet", "whisper"],
        default="parakeet",
        help="поддерживаемый ASR: parakeet или whisper",
    )
    p.add_argument("--whisper", default=None, help="веса whisper")
    p.add_argument(
        "--device",
        default=None,
        help="видеокарта для всех моделей: auto | cpu | cuda:0 | cuda:1 …",
    )
    p.add_argument("--asr-device", default=None, help="видеокарта только для распознавания")
    p.add_argument(
        "--language",
        default="ru",
        choices=[lang.code for lang in languages.SPEECH_LANGUAGES] + [""],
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
    p.add_argument("--no-vision", action="store_true", help="не отдавать модели картинки слайдов")
    p.add_argument(
        "--no-llm-dedup", action="store_true", help="не сверять похожие слайды моделью"
    )
    p.add_argument(
        "--clean-slides",
        action="store_true",
        help="обрезать кадры до доски/экрана и убирать с них лектора",
    )
    p.add_argument(
        "--inpaint",
        choices=["none", "qwen"],
        default="none",
        help="дорисовывать ли доску там, где лектор простоял всё окно "
             "(Qwen-Image-Edit)",
    )
    p.add_argument(
        "--no-live-mask",
        action="store_true",
        help="не исключать врезку с камерой из сравнения кадров",
    )
    p.add_argument("--thinking", action="store_true", help="включить reasoning-режим (медленно)")
    p.add_argument("--no-slides-in-pdf", action="store_true")
    p.add_argument("--asr-prompt", default="", help="тема/термины лекции для whisper")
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
    codes = "  ".join(f"{l.code} {l.native}" for l in languages.SPEECH_LANGUAGES)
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
        asr_backend="parakeet" if args.asr == "parakeet" else default_whisper_backend(),
        language=args.language or None,
        doc_language=args.doc_language,
        detail=args.detail,
        target_section_chars=args.section_chars,
        min_section_chars=max(300, args.section_chars // 8),
        pdf_engine=args.pdf_engine,
        use_vision=not args.no_vision,
        llm_dedup=not args.no_llm_dedup,
        clean_slides=args.clean_slides,
        inpaint_backend=args.inpaint,
        mask_live_video=not args.no_live_mask,
        thinking=args.thinking,
        include_slides_in_pdf=not args.no_slides_in_pdf,
        asr_prompt=args.asr_prompt,
    )
    cfg.hf_load_4bit = not args.fp16
    if args.device:
        cfg.hf_device = cfg.asr_device = args.device
    if args.asr_device:
        cfg.asr_device = args.asr_device
    if args.model:
        if args.backend == "ollama":
            cfg.ollama_model = args.model
        elif args.backend == "mlx":
            cfg.mlx_model = args.model
        else:
            cfg.hf_model = args.model
    if args.whisper:
        if cfg.asr_backend == "mlx":
            cfg.whisper_model = args.whisper
        else:
            cfg.faster_whisper_model = args.whisper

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
