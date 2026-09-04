"""Оркестрация: видео -> звук -> расшифровка -> слайды -> разделы -> PDF.

Каждый тяжёлый этап кэшируется в рабочей папке, привязанной к отпечатку файла.
Трёхчасовую лекцию не хочется пересчитывать из-за того, что упал рендер PDF
или захотелось поменять уровень детализации.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .ai import dedup_llm, summarize as summarize_mod, transcribe as asr
from .ai.llm import LLMClient, make_client, supports_vision
from .core.config import Settings
from .core.models import LectureDoc, MediaInfo, Section, Slide, Transcript
from .core.utils import (
    Progress,
    ProgressFn,
    ensure_dir,
    file_fingerprint,
    fmt_duration,
    read_json,
    text_key,
    write_json,
)
from .render import latex_out, markdown_out, pdf_reportlab
from .video import cleanup as cleanup_mod
from .video import content as content_mod
from .video import media, slides as slides_mod

log = logging.getLogger("frankenDoodle.pipeline")


@dataclass
class PipelineResult:
    doc: LectureDoc
    transcript: Transcript
    info: MediaInfo
    work_dir: Path
    pdf_path: Path | None = None
    md_path: Path | None = None
    tex_path: Path | None = None
    transcript_path: Path | None = None
    engine: str = ""
    warnings: list[str] = field(default_factory=list)


STAGES = [
    ("probe", "Разбор файла"),
    ("audio", "Извлечение звука"),
    ("asr", "Расшифровка речи"),
    ("slides", "Поиск и дедупликация слайдов"),
    ("clean", "Чистка кадров"),
    ("dedup", "Фильтрация и сверка слайдов моделью"),
    ("summary", "Конспектирование разделов"),
    ("digest", "Аннотация, план, словарь"),
    ("render", "Сборка PDF"),
]


def work_dir_for(video: Path, cfg: Settings) -> Path:
    """Рабочая папка прогона: `<имя>_<отпечаток содержимого>`.

    Если папка с таким отпечатком уже есть (видео переименовали), берём её —
    иначе трёхчасовая расшифровка считалась бы заново. Папку здесь не создаём:
    это делает сам пайплайн, а не тот, кто просто спросил путь.
    """
    root = Path(cfg.work_root)
    fingerprint = file_fingerprint(video)
    if root.is_dir():
        existing = sorted(p for p in root.glob(f"*_{fingerprint}") if p.is_dir())
        if existing:
            return existing[0]
    name = "_".join(video.stem.split())[:40] or "lecture"
    return root / f"{name}_{fingerprint}"


# --------------------------------------------------------------------------- #
def run_pipeline(
    video: Path,
    cfg: Settings,
    progress_fn: ProgressFn | None = None,
    on_section: Callable[[Section], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    client: LLMClient | None = None,
) -> PipelineResult:
    video = Path(video).expanduser().resolve()
    if not video.exists():
        raise FileNotFoundError(f"Нет такого файла: {video}")

    progress = Progress(progress_fn)
    work = ensure_dir(work_dir_for(video, cfg))
    warnings: list[str] = []
    log.info("рабочая папка: %s", work)

    # ---------- 1. метаданные ----------
    progress.stage_start("probe", "чтение метаданных")
    info = media.probe(video)
    if not info.has_audio:
        raise RuntimeError("В файле нет звуковой дорожки — расшифровывать нечего")
    # Модель проверяем здесь, а не перед конспектированием: узнать, что её
    # забыли скачать, после сорока минут расшифровки — худший из возможных
    # моментов.
    client = client or make_client(cfg)
    note = client.check()
    if not note.startswith("OK"):
        warnings.append(note)
    log.info("LLM: %s", note)
    if info.has_video and not supports_vision(cfg):
        raise RuntimeError(
            "Для обработки видеоряда нужна мультимодальная LLM и её vision-runtime; "
            "текстового резервного пути больше нет"
        )

    progress(
        1.0,
        f"{fmt_duration(info.duration)}, {info.width}×{info.height}"
        + ("" if info.has_video else ", без видеоряда"),
    )

    # ---------- 2. звук ----------
    progress.stage_start("audio", "извлечение звука")
    wav = work / "audio.wav"
    if wav.exists() and wav.stat().st_size > 1000:
        progress(1.0, "звук уже извлечён (из кэша)")
    else:
        media.extract_audio(video, wav, info.duration, progress)

    # ---------- 3. расшифровка ----------
    transcript_cache = work / f"transcript_{cfg.asr_key()}.json"
    cached = read_json(transcript_cache)
    if cached:
        progress.stage_start("asr", "расшифровка из кэша")
        transcript = Transcript.from_dict(cached)
        progress(1.0, f"из кэша: {len(transcript.segments)} реплик")
    else:
        transcript = asr.transcribe(wav, info.duration, cfg, work / "asr", progress)
        write_json(transcript_cache, transcript.to_dict())
    if not transcript.segments:
        raise RuntimeError("Parakeet не распознал ни одной реплики — проверьте звук в файле")

    # ---------- 4. слайды ----------
    slides: list[Slide] = []
    mode = cfg.capture_mode
    region = None
    if info.has_video:
        if mode == "auto":
            layout = content_mod.detect_layout(video, info, cfg, client, work / "kind")
            mode, region = layout.mode, layout.region
            log.info("режим съёмки: %s, панель: %s", mode, region or "весь кадр")
        # панель с материалом меняет сами кадры — у неё свой кэш
        layout_tag = mode + (f"_r{text_key(region)[:8]}" if region else "")
        slides_cache = work / f"slides_{cfg.slides_key()}_{layout_tag}.json"
        cached = read_json(slides_cache)
        if cached:
            progress.stage_start("slides", "слайды из кэша")
            slides = [Slide.from_dict(s) for s in cached]
            if not all(Path(s.image).exists() for s in slides):
                # часть кадров удалена руками — берём не огрызок, а пересчитываем
                log.info("кэш слайдов неполный, пересчитываю")
                slides = []
            else:
                progress(1.0, f"из кэша: {len(slides)} слайдов")
        if not slides:
            slides = slides_mod.extract_slides(
                video,
                info,
                cfg,
                work / f"slides_{cfg.slides_key()}_{layout_tag}",
                progress,
                mode,
                region,
            )
            write_json(slides_cache, [s.to_dict() for s in slides])
        if not slides:
            warnings.append(
                f"Кадры не найдены (режим «{mode}») — конспект собран только по "
                "звуку. Если материал на экране был, попробуйте выбрать режим "
                "съёмки вручную."
            )
    else:
        progress.stage_start("slides", "видеоряда нет, пропускаю")
        progress(1.0, "видеоряда нет")
        layout_tag = mode

    # ---------- 5. чистка кадров ----------
    # До сверки моделью: обрезанный кадр без лектора и сверяется честнее —
    # два снимка одной доски перестают различаться позой человека на них.
    progress.stage_start("clean", "чистка кадров")
    occluded: set[int] = set()
    board_cleanup = mode == "board" and (cfg.person_removal or cfg.crop_borders)
    should_clean = bool(slides) and (cfg.clean_slides or board_cleanup)
    remove_person = cfg.clean_person if cfg.clean_slides else cfg.person_removal
    crop_material = cfg.clean_crop if cfg.clean_slides else cfg.crop_borders
    if should_clean:
        clean_variant = (
            f"{cfg.slides_key()}_{layout_tag}_{cfg.clean_key()}_"
            f"p{int(remove_person)}c{int(crop_material)}"
        )
        clean_cache = work / f"clean_{clean_variant}.json"
        cached = read_json(clean_cache)
        if cached and all(Path(s["image"]).exists() for s in cached["slides"]):
            slides = [Slide.from_dict(s) for s in cached["slides"]]
            warnings.extend(cached.get("warnings", []))
            occluded = set(cached.get("occluded", []))
            progress(1.0, "кадры уже почищены (из кэша)")
        else:
            cleanup_mod.stage_copies(slides, work / f"clean_{clean_variant}")
            notes, occluded = cleanup_mod.clean_slides(
                slides,
                video,
                client,
                cfg,
                work / f"clean_meta_{clean_variant}",
                progress,
                remove_person=remove_person,
                crop_material=crop_material,
            )
            warnings.extend(notes)
            write_json(
                clean_cache,
                {
                    "slides": [s.to_dict() for s in slides],
                    "warnings": notes,
                    "occluded": sorted(occluded),
                },
            )
    else:
        progress(1.0, "выключено" if slides else "слайдов нет")

    # ---------- 6. сверка слайдов моделью ----------
    progress.stage_start("dedup", "сверка слайдов")
    if slides:
        dedup_cache = (
            work / f"dedup_{cfg.slides_key()}_{layout_tag}_{cfg.clean_key()}_{cfg.dedup_key()}"
            f"_{cfg.vision_key()}.json"
        )
        cached = read_json(dedup_cache)
        loaded = False
        if cached is not None:
            raw_kept = cached.get("slides", []) if isinstance(cached, dict) else cached
            kept = [Slide.from_dict(s) for s in raw_kept]
            if all(Path(s.image).exists() for s in kept):
                slides = kept
                loaded = True
                progress(1.0, f"из кэша: {len(slides)} слайдов")
        if not loaded:
            before = len(slides)
            slides = dedup_llm.deduplicate_with_llm(
                slides, client, cfg, work / "dedup", progress, occluded
            )
            write_json(dedup_cache, {"slides": [s.to_dict() for s in slides]})
            if len(slides) < before:
                log.info("модель схлопнула %d дублей", before - len(slides))
    else:
        progress(1.0, "слайдов нет")

    # ---------- 7. разделы ----------
    sections = summarize_mod.build_sections(transcript, slides, cfg)
    if not sections:
        raise RuntimeError("Не удалось разбить лекцию на разделы")

    progress.stage_start("summary", f"разделов: {len(sections)}")
    sections = summarize_mod.summarize_sections(
        sections,
        slides,
        client,
        cfg,
        work / "sections",
        progress,
        on_section=on_section,
        on_token=on_token,
    )

    # ---------- 8. шапка ----------
    progress.stage_start("digest", "аннотация и план")
    digest = summarize_mod.reduce_document(
        sections,
        client,
        cfg,
        video.name,
        info.duration,
        work / "sections",
        progress,
        on_token=on_token,
    )
    progress(1.0, digest.get("title") or "готово")

    doc = summarize_mod.assemble_document(sections, slides, digest, video.name, info.duration)

    # ---------- 9. рендер ----------
    progress.stage_start("render", "сборка документа")
    out_dir = ensure_dir(work / "out")
    result = PipelineResult(
        doc=doc, transcript=transcript, info=info, work_dir=work, warnings=warnings
    )

    md_path = out_dir / f"{_slug(doc.title)}.md"
    md_path.write_text(markdown_out.to_markdown(doc, cfg), "utf-8")
    result.md_path = md_path

    transcript_path = out_dir / f"{_slug(doc.title)}_transcript.txt"
    transcript_path.write_text(
        markdown_out.to_transcript_text(transcript.segments), "utf-8"
    )
    result.transcript_path = transcript_path

    pdf_path = out_dir / f"{_slug(doc.title)}.pdf"
    engine = cfg.pdf_engine
    if engine == "auto":
        engine = "latex" if latex_out.available() else "reportlab"

    if engine == "latex":
        progress(0.3, "компиляция LaTeX")
        try:
            _, tex_path = latex_out.render_pdf(doc, cfg, pdf_path, out_dir / "latex")
            result.tex_path = tex_path
            result.engine = "latex"
        except Exception as exc:  # noqa: BLE001
            log.exception("LaTeX не собрался")
            warnings.append(f"LaTeX не собрался ({exc}). Собрал PDF через ReportLab.")
            engine = "reportlab"

    if engine == "reportlab":
        progress(0.6, "сборка PDF (ReportLab)")
        pdf_reportlab.render_pdf(doc, cfg, pdf_path, work / "math")
        result.engine = "reportlab"
        # .tex всё равно кладём рядом: пригодится, если поставят tectonic
        try:
            tex_dir = ensure_dir(out_dir / "latex")
            images = latex_out.stage_images(doc, tex_dir)
            tex_path = tex_dir / "document.tex"
            tex_path.write_text(latex_out.LatexRenderer(doc, cfg, images).build_tex(), "utf-8")
            result.tex_path = tex_path
        except Exception:  # noqa: BLE001
            log.debug("не удалось сохранить .tex", exc_info=True)

    result.pdf_path = pdf_path
    write_json(work / "document.json", doc.to_dict())
    # паспорт прогона: по нему список обработанных видео собирается без
    # разбора самого документа
    write_json(
        work / "run.json",
        {
            "source": video.name,
            "source_path": str(video),
            "engine": result.engine,
            "doc_language": cfg.doc_language,
            "detail": cfg.detail,
            "llm": cfg.llm_model_id,
            "asr": cfg.asr_model_id,
            "sections": len(doc.sections),
            "slides": len(doc.slides),
            "duration": info.duration,
        },
    )
    progress(1.0, f"готово: {pdf_path.name}")
    return result


def _slug(text: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in " -_" else " " for ch in text)
    slug = "_".join(keep.split())[:60].strip("_")
    return slug or "lecture"
