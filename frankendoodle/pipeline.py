"""Work-directory resolution and Markdown/LaTeX/PDF rendering."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .core.config import Settings
from .core.models import LectureDoc, MediaInfo, Transcript
from .core.utils import Progress, ensure_dir, file_fingerprint, write_json
from .render import latex_out, markdown_out, pdf_reportlab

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


def work_dir_for(video: Path, cfg: Settings) -> Path:
    """Return the fingerprint-keyed cache directory for `video` without creating it."""
    root = Path(cfg.work_root)
    fingerprint = file_fingerprint(video)
    if root.is_dir():
        existing = sorted(path for path in root.glob(f"*_{fingerprint}") if path.is_dir())
        if existing:
            return existing[0]
    name = "_".join(video.stem.split())[:40] or "lecture"
    return root / f"{name}_{fingerprint}"


def render_document(
    doc: LectureDoc,
    transcript: Transcript,
    info: MediaInfo,
    video: Path,
    cfg: Settings,
    work: Path,
    progress: Progress | None = None,
    warnings: list[str] | None = None,
) -> PipelineResult:
    """Render Markdown, transcript, LaTeX/PDF, and run metadata into `work`."""
    if progress:
        progress.stage_start("render", "сборка документа")
    out_dir = ensure_dir(work / "out")
    notes = list(warnings or [])
    result = PipelineResult(
        doc=doc, transcript=transcript, info=info, work_dir=work, warnings=notes
    )

    slug = _slug(doc.title)
    md_path = out_dir / f"{slug}.md"
    md_path.write_text(markdown_out.to_markdown(doc, cfg), "utf-8")
    result.md_path = md_path

    transcript_path = out_dir / f"{slug}_transcript.txt"
    transcript_path.write_text(
        markdown_out.to_transcript_text(transcript.segments), "utf-8"
    )
    result.transcript_path = transcript_path

    pdf_path = out_dir / f"{slug}.pdf"
    engine = cfg.pdf_engine
    if engine == "auto":
        engine = "latex" if latex_out.available() else "reportlab"

    if engine == "latex":
        if progress:
            progress(0.3, "компиляция LaTeX")
        try:
            _, tex_path = latex_out.render_pdf(doc, cfg, pdf_path, out_dir / "latex")
            result.tex_path = tex_path
            result.engine = "latex"
        except Exception as exc:  # noqa: BLE001
            log.exception("LaTeX не собрался")
            notes.append(f"LaTeX не собрался ({exc}). Собрал PDF через ReportLab.")
            engine = "reportlab"

    if engine == "reportlab":
        if progress:
            progress(0.6, "сборка PDF (ReportLab)")
        pdf_reportlab.render_pdf(doc, cfg, pdf_path, work / "math")
        result.engine = "reportlab"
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
    if progress:
        progress(1.0, f"готово: {pdf_path.name}")
    return result


def _slug(text: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in " -_" else " " for ch in text)
    slug = "_".join(keep.split())[:60].strip("_")
    return slug or "lecture"
