"""Маркеры, которыми LLM размещает слайды внутри конспекта раздела."""

from __future__ import annotations

import re

from .models import Slide

SLIDE_MARKER_RE = re.compile(
    r"^[ \t]*`{0,3}\[\[[ \t]*SLIDE[ \t]*:[ \t]*(\d+)[ \t]*\|[ \t]*(.+?)[ \t]*\]\]`{0,3}[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_slide_marker(line: str) -> tuple[int, str] | None:
    match = SLIDE_MARKER_RE.fullmatch(line)
    if not match:
        return None
    return int(match.group(1)), clean_caption(match.group(2))


def clean_caption(text: str, max_words: int = 8) -> str:
    """Подпись — одна короткая строка без Markdown и служебных разделителей."""
    text = re.sub(r"[*_`#<>\[\]|]", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip(" .,:;—–-\t")
    return " ".join(text.split()[:max_words])


def fallback_caption(slide: Slide, section_title: str = "") -> str:
    """Описание для редкого случая, когда модель забыла или испортила подпись."""
    for candidate in (slide.ocr_text, section_title):
        caption = clean_caption(candidate)
        if len(caption.split()) >= 2:
            return caption
    return clean_caption(section_title) or "Lecture material illustration"


def slide_marker(index: int, caption: str) -> str:
    return f"[[SLIDE:{index}|{clean_caption(caption)}]]"


def remove_slide_markers(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", SLIDE_MARKER_RE.sub("", text or "")).strip()


def normalize_slide_markers(
    body: str,
    slides: list[Slide],
    section_title: str = "",
) -> str:
    """Оставляет каждый разрешённый слайд ровно один раз.

    Валидные позиции и подписи LLM сохраняются. Пропущенные слайды равномерно
    добавляются между Markdown-блоками, чтобы старые кеши тоже рендерились новым
    макетом, а не складывали все изображения перед текстом.
    """
    ordered = list(dict.fromkeys(slide.index for slide in slides))
    allowed = {slide.index: slide for slide in slides}
    seen: set[int] = set()

    def canonical(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if index not in allowed or index in seen:
            return ""
        seen.add(index)
        caption = clean_caption(match.group(2))
        if len(caption.split()) < 2:
            caption = fallback_caption(allowed[index], section_title)
        return slide_marker(index, caption)

    normalized = SLIDE_MARKER_RE.sub(canonical, body or "").strip()
    missing = [index for index in ordered if index not in seen]
    if not missing:
        return re.sub(r"\n{3,}", "\n\n", normalized)

    blocks = [block.strip() for block in re.split(r"\n{2,}", normalized) if block.strip()]
    if not blocks:
        return "\n\n".join(
            slide_marker(index, fallback_caption(allowed[index], section_title))
            for index in missing
        )

    insert_after: dict[int, list[str]] = {}
    for number, index in enumerate(missing, 1):
        position = min(len(blocks) - 1, max(0, round(number * len(blocks) / (len(missing) + 1)) - 1))
        insert_after.setdefault(position, []).append(
            slide_marker(index, fallback_caption(allowed[index], section_title))
        )

    out: list[str] = []
    for position, block in enumerate(blocks):
        out.append(block)
        out.extend(insert_after.get(position, []))
    return "\n\n".join(out)
