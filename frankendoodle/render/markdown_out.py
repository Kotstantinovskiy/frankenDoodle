"""Экспорт документа в Markdown — удобно править руками и скармливать pandoc."""

from __future__ import annotations

from pathlib import Path

from ..core import languages
from ..core.config import Settings
from ..core.models import LectureDoc
from ..core.utils import fmt_ts
from .slide_placement import normalize_slide_markers, parse_figure_marker, parse_slide_marker


def to_markdown(doc: LectureDoc, cfg: Settings, image_base: Path | None = None) -> str:
    def t(key: str) -> str:
        return languages.label(cfg.doc_language, key)

    out: list[str] = [
        f"# {doc.title}",
        "",
        f"> {t('notes')} · `{doc.source_name}` · "
        f"{t('duration')} {languages.format_duration(doc.duration, cfg.doc_language)}",
        f"> ASR: `{cfg.asr_model_id}` · LLM: `{cfg.llm_model_id}`",
        "",
    ]

    if doc.abstract:
        out += [f"## {t('abstract')}", "", doc.abstract, ""]

    if doc.outline:
        out += [f"## {t('outline')}", ""]
        out += [f"{i}. {item}" for i, item in enumerate(doc.outline, 1)]
        out.append("")

    used_slides: set[int] = set()
    for section in doc.sections:
        out.append(f"## {section.title}")
        if cfg.include_timecodes:
            out.append("")
            out.append(f"`{fmt_ts(section.start, True)} – {fmt_ts(section.end, True)}`")
        out.append("")
        section_slides = [
            slide
            for index in section.slide_indices
            if index not in used_slides and (slide := doc.slide_by_index(index))
        ]
        used_slides.update(slide.index for slide in section_slides)
        body = normalize_slide_markers(section.body_md, section_slides, section.title)
        if not cfg.include_slides_in_pdf:
            body = normalize_slide_markers(body, [], section.title)
        body = _render_markers(body, doc, image_base=image_base)
        out += [body.strip(), ""]

    if doc.glossary:
        out += [f"## {t('glossary')}", ""]
        out += [f"- **{term}** — {definition}" for term, definition in doc.glossary]
        out.append("")

    return "\n".join(out).rstrip() + "\n"


def _image_lines(path: Path, caption: str, image_base: Path | None) -> list[str]:
    if image_base and path.is_relative_to(image_base):
        path = path.relative_to(image_base)
    return [f"![{caption}]({path.as_posix()})", f"*{caption}*"]


def _render_markers(body: str, doc: LectureDoc, *, image_base: Path | None) -> str:
    """Replace slide and figure markers with Markdown images."""
    rendered: list[str] = []
    for line in body.splitlines():
        figure = parse_figure_marker(line)
        if figure:
            name, caption = figure
            svg_path = doc.figure_path(name)
            if svg_path:
                rendered += _image_lines(svg_path, caption, image_base)
            continue

        slide_hit = parse_slide_marker(line)
        if not slide_hit:
            rendered.append(line)
            continue
        index, caption = slide_hit
        slide = doc.slide_by_index(index)
        if slide:
            rendered += _image_lines(Path(slide.image), caption, image_base)
    return "\n".join(rendered)


def to_transcript_text(doc_segments, with_timecodes: bool = True) -> str:
    lines = []
    for seg in doc_segments:
        prefix = f"[{fmt_ts(seg.start, True)}] " if with_timecodes else ""
        lines.append(prefix + seg.text.strip())
    return "\n".join(lines) + "\n"
