"""Экспорт документа в Markdown — удобно править руками и скармливать pandoc."""

from __future__ import annotations

from pathlib import Path

from .. import languages
from ..config import Settings
from ..models import LectureDoc
from ..utils import fmt_ts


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

    for section in doc.sections:
        out.append(f"## {section.title}")
        if cfg.include_timecodes:
            out.append("")
            out.append(f"`{fmt_ts(section.start, True)} – {fmt_ts(section.end, True)}`")
        out.append("")
        if cfg.include_slides_in_pdf:
            for index in section.slide_indices:
                slide = doc.slide_by_index(index)
                if not slide:
                    continue
                path = Path(slide.image)
                if image_base:
                    try:
                        path = Path(path).relative_to(image_base)
                    except ValueError:
                        pass
                out += [f"![{t('slide')} {slide.index}]({path.as_posix()})", ""]
        out += [section.body_md.strip(), ""]

    if doc.glossary:
        out += [f"## {t('glossary')}", ""]
        out += [f"- **{term}** — {definition}" for term, definition in doc.glossary]
        out.append("")

    if doc.key_formulas:
        out += [f"## {t('formulas')}", ""]
        for latex in doc.key_formulas:
            out += ["$$", latex, "$$", ""]

    return "\n".join(out).rstrip() + "\n"


def to_transcript_text(doc_segments, with_timecodes: bool = True) -> str:
    lines = []
    for seg in doc_segments:
        prefix = f"[{fmt_ts(seg.start, True)}] " if with_timecodes else ""
        lines.append(prefix + seg.text.strip())
    return "\n".join(lines) + "\n"
