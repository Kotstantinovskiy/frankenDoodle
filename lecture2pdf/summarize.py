"""Map-reduce по лекции: разделы -> конспекты разделов -> шапка документа."""

from __future__ import annotations

import bisect
import logging
import re
from pathlib import Path
from typing import Callable

from .config import Settings
from .llm import LLMClient, supports_vision
from .models import LectureDoc, Section, Slide, Transcript
from .prompting import Prompts, prompt_version
from .slide_placement import normalize_slide_markers, remove_slide_markers
from .utils import Progress, ensure_dir, fmt_duration, fmt_ts, read_json, text_key, write_json

log = logging.getLogger("lecture2pdf.summarize")

TITLE_RE = re.compile(r"^\s*(?:TITLE|ЗАГОЛОВОК)\s*[:：]\s*(.+)$", re.IGNORECASE | re.MULTILINE)
MAX_DIGEST_CHARS = 30_000


# --------------------------------------------------------------------------- #
# Разбиение на разделы
# --------------------------------------------------------------------------- #
def build_sections(transcript: Transcript, slides: list[Slide], cfg: Settings) -> list[Section]:
    """Разделы = слайды, вокруг которых собрана относящаяся к ним речь.

    Если слайдов нет вовсе (аудио-лекция, запись без демонстрации экрана),
    падаем на честную нарезку по времени.
    """
    if not slides:
        return _sections_from_time(transcript, cfg)

    # хронологическая шкала показов; повторный показ слайда даёт ещё одну запись
    timeline = sorted(
        (start, end, slide.index)
        for slide in slides
        for start, end in slide.occurrences
    )
    starts = [t[0] for t in timeline]
    buckets: list[list[str]] = [[] for _ in timeline]

    for seg in transcript.segments:
        if not seg.text.strip():
            continue
        mid = (seg.start + seg.end) / 2
        i = bisect.bisect_right(starts, mid) - 1
        buckets[max(0, i)].append(seg.text.strip())

    by_index = {s.index: s for s in slides}
    sections: list[Section] = []

    cur_slides: list[int] = []
    cur_text: list[str] = []
    cur_start = timeline[0][0] if timeline else 0.0
    cur_end = cur_start

    def flush(end: float) -> None:
        nonlocal cur_slides, cur_text, cur_start
        text = " ".join(t for t in cur_text if t).strip()
        if not text and not cur_slides:
            return
        ordered = list(dict.fromkeys(cur_slides))
        for part in _split_long(text, cfg.target_section_chars):
            sections.append(
                Section(
                    index=len(sections) + 1,
                    start=cur_start,
                    end=end,
                    slide_indices=ordered,
                    transcript_text=part,
                    slide_texts=[by_index[i].ocr_text for i in ordered if i in by_index],
                )
            )
        cur_slides, cur_text = [], []
        cur_start = end

    for (start, end, slide_index), texts in zip(timeline, buckets):
        cur_slides.append(slide_index)
        cur_text.extend(texts)
        cur_end = max(cur_end, end)
        long_enough = sum(len(t) for t in cur_text) >= cfg.target_section_chars
        too_many_slides = len(dict.fromkeys(cur_slides)) >= cfg.max_slides_per_section
        if long_enough or too_many_slides:
            flush(cur_end)

    if cur_slides or cur_text:
        flush(max(cur_end, transcript.segments[-1].end if transcript.segments else cur_end))

    sections = _merge_tiny(sections, cfg)
    log.info("разделов: %d", len(sections))
    return sections


def _sections_from_time(transcript: Transcript, cfg: Settings) -> list[Section]:
    sections: list[Section] = []
    buf: list[str] = []
    start = transcript.segments[0].start if transcript.segments else 0.0
    end = start
    for seg in transcript.segments:
        buf.append(seg.text.strip())
        end = seg.end
        if sum(len(t) for t in buf) >= cfg.target_section_chars:
            sections.append(
                Section(
                    index=len(sections) + 1,
                    start=start,
                    end=end,
                    slide_indices=[],
                    transcript_text=" ".join(buf).strip(),
                )
            )
            buf, start = [], end
    if buf:
        sections.append(
            Section(
                index=len(sections) + 1,
                start=start,
                end=end,
                slide_indices=[],
                transcript_text=" ".join(buf).strip(),
            )
        )
    return sections


def _split_long(text: str, limit: int) -> list[str]:
    """Слишком длинный кусок режем по границам предложений."""
    if len(text) <= limit * 1.4:
        return [text]
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    parts, buf = [], []
    for sentence in sentences:
        buf.append(sentence)
        if sum(len(s) + 1 for s in buf) >= limit:
            parts.append(" ".join(buf))
            buf = []
    if buf:
        if parts and sum(len(s) for s in buf) < limit * 0.3:
            parts[-1] += " " + " ".join(buf)
        else:
            parts.append(" ".join(buf))
    return parts


def _merge_tiny(sections: list[Section], cfg: Settings) -> list[Section]:
    """Склеиваем огрызки: слайд, на котором лектор молчал две минуты."""
    out: list[Section] = []
    for sec in sections:
        if (
            out
            and len(sec.transcript_text) < cfg.min_section_chars
            and len(out[-1].slide_indices) + len(sec.slide_indices) <= cfg.max_slides_per_section + 1
        ):
            prev = out[-1]
            prev.end = sec.end
            prev.transcript_text = (prev.transcript_text + " " + sec.transcript_text).strip()
            prev.slide_indices = list(dict.fromkeys(prev.slide_indices + sec.slide_indices))
            prev.slide_texts = list(dict.fromkeys(prev.slide_texts + sec.slide_texts))
            continue
        out.append(sec)
    for i, sec in enumerate(out, 1):
        sec.index = i
    return out


# --------------------------------------------------------------------------- #
# Проход по разделам
# --------------------------------------------------------------------------- #
def summarize_sections(
    sections: list[Section],
    slides: list[Slide],
    client: LLMClient,
    cfg: Settings,
    cache_dir: Path,
    progress: Progress | None = None,
    on_section: Callable[[Section], None] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> list[Section]:
    ensure_dir(cache_dir)
    by_index = {s.index: s for s in slides}
    vision = supports_vision(cfg)
    prompts = Prompts(cfg.doc_language)
    system = prompts.render("section.system", detail=cfg.detail)
    total = len(sections)

    def summarize_one(sec: Section) -> Section:
        key = text_key(
            prompt_version(),
            cfg.llm_key(),
            sec.transcript_text,
            sec.slide_texts,
            [by_index[j].phash for j in sec.slide_indices if j in by_index],
        )
        cache_path = cache_dir / f"section_{sec.index:03d}_{key}.json"
        cached = read_json(cache_path)
        if cached:
            sec.title = cached.get("title", "")
            sec.body_md = cached.get("body_md", "")
        else:
            images = (
                [Path(by_index[j].image) for j in sec.slide_indices if j in by_index]
                if vision
                else []
            )
            user = prompts.render(
                "section.user",
                index=sec.index,
                total=total,
                start=fmt_ts(sec.start, True),
                end=fmt_ts(sec.end, True),
                slide_kind="vision" if images else ("ocr" if any(sec.slide_texts) else "none"),
                slide_refs=[
                    {
                        "index": slide.index,
                        "image_number": number,
                        "ocr_text": slide.ocr_text.strip(),
                    }
                    for number, slide in enumerate(
                        (by_index[j] for j in sec.slide_indices if j in by_index), 1
                    )
                ],
                ocr_text="\n\n".join(t.strip() for t in sec.slide_texts if t.strip()),
                transcript=sec.transcript_text,
            )
            raw = client.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                images=images or None,
                # Потоки нескольких разделов нельзя смешивать в одном UI-буфере.
                on_token=on_token if cfg.llm_concurrency <= 1 else None,
            )
            sec.title, sec.body_md = parse_section_answer(raw, sec)

        section_slides = [by_index[j] for j in sec.slide_indices if j in by_index]
        sec.body_md = normalize_slide_markers(sec.body_md, section_slides, sec.title)
        if not cached:
            write_json(cache_path, {"title": sec.title, "body_md": sec.body_md})

        return sec

    workers = max(1, min(int(cfg.llm_concurrency), total))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        log.info("суммаризация %d разделов в %d параллельных запросах", total, workers)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llm-section") as pool:
            completed = pool.map(summarize_one, sections)
            for i, sec in enumerate(completed):
                if on_section:
                    on_section(sec)
                if progress:
                    progress((i + 1) / total, f"раздел {i + 1}/{total}: {sec.title or '…'}")
    else:
        for i, sec in enumerate(sections):
            summarize_one(sec)

            if on_section:
                on_section(sec)
            if progress:
                progress((i + 1) / total, f"раздел {i + 1}/{total}: {sec.title or '…'}")

    return sections


def parse_section_answer(raw: str, sec: Section) -> tuple[str, str]:
    raw = (raw or "").strip()
    match = TITLE_RE.search(raw)
    if match:
        title = match.group(1).strip().strip("*#").strip()
        body = raw[: match.start()] + raw[match.end() :]
    else:
        title, body = "", raw
    body = body.strip()
    if not title:
        first = next((l.strip(" #*") for l in body.splitlines() if l.strip()), "")
        title = (first[:70] + "…") if len(first) > 70 else first
    if not title:
        # без языковой привязки: заголовок из таймкода читается в любом языке
        title = f"{fmt_ts(sec.start, True)} – {fmt_ts(sec.end, True)}"
    # модель иногда всё-таки ставит H1/H2 — понижаем, чтобы не ломать структуру
    body = re.sub(r"^(#{1,3})\s+", "#### ", body, flags=re.MULTILINE)
    return title.rstrip(".").strip(), body


# --------------------------------------------------------------------------- #
# Шапка документа
# --------------------------------------------------------------------------- #
def build_digest(sections: list[Section], limit_per_section: int = 700) -> str:
    parts = []
    for sec in sections:
        body = re.sub(r"\n{2,}", "\n", remove_slide_markers(sec.body_md)).strip()
        if len(body) > limit_per_section:
            body = body[:limit_per_section].rsplit(" ", 1)[0] + "…"
        parts.append(
            f"[{sec.index}] {fmt_ts(sec.start, True)}–{fmt_ts(sec.end, True)} "
            f"{sec.title}\n{body}"
        )
    return "\n\n".join(parts)


def reduce_document(
    sections: list[Section],
    client: LLMClient,
    cfg: Settings,
    source_name: str,
    duration: float,
    cache_dir: Path,
    progress: Progress | None = None,
    on_token: Callable[[str], None] | None = None,
) -> dict:
    prompts = Prompts(cfg.doc_language)
    system = prompts.render("reduce.system")
    digest = build_digest(sections)

    key = text_key(prompt_version(), cfg.llm_key(), digest[:4000], len(digest))
    cache_path = cache_dir / f"digest_{key}.json"
    cached = read_json(cache_path)
    if cached:
        return cached

    if len(digest) <= MAX_DIGEST_CHARS:
        raw = client.chat(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": prompts.render(
                        "reduce.user",
                        source=source_name,
                        duration=fmt_duration(duration),
                        digest=digest,
                    ),
                },
            ],
            max_tokens=1800,
            on_token=on_token,
        )
    else:
        # длинная лекция: сначала сводим группами, потом сводим сводки
        groups = _chunk_sections(sections, MAX_DIGEST_CHARS)
        partials = []
        for i, group in enumerate(groups):
            if progress:
                progress(i / (len(groups) + 1), f"сводка части {i + 1}/{len(groups)}")
            partials.append(
                client.chat(
                    [
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": prompts.render(
                                "reduce.user",
                                source=source_name,
                                duration=fmt_duration(duration),
                                digest=build_digest(group, 450),
                            ),
                        },
                    ],
                    max_tokens=1400,
                )
            )
        raw = client.chat(
            [
                {"role": "system", "content": prompts.render("merge.system")},
                {"role": "user", "content": "\n\n---\n\n".join(partials)},
            ],
            max_tokens=1800,
            on_token=on_token,
        )

    parsed = parse_digest(raw)
    write_json(cache_path, parsed)
    return parsed


def _chunk_sections(sections: list[Section], limit: int) -> list[list[Section]]:
    groups, buf, size = [], [], 0
    for sec in sections:
        piece = min(len(sec.body_md), 700) + 80
        if buf and size + piece > limit:
            groups.append(buf)
            buf, size = [], 0
        buf.append(sec)
        size += piece
    if buf:
        groups.append(buf)
    return groups


MARKERS = {
    "TITLE": ("TITLE", "НАЗВАНИЕ", "ЗАГОЛОВОК"),
    "ABSTRACT": ("ABSTRACT", "АННОТАЦИЯ"),
    "OUTLINE": ("OUTLINE", "ПЛАН"),
    "GLOSSARY": ("GLOSSARY", "СЛОВАРЬ", "ТЕРМИНЫ", "СЛОВАРЬ ТЕРМИНОВ"),
}
_MARKER_LOOKUP = {alias: key for key, aliases in MARKERS.items() for alias in aliases}
# маркер пишется капсом, поэтому строку с настоящим названием мы за него не примем
_MARKER_RE = re.compile(r"^\s*(?:#{1,4}\s*)?\**\s*([A-ZА-ЯЁ][A-ZА-ЯЁ \-]{1,30})\**\s*:?\s*(.*)$")
_HEADING_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")


def _marker(line: str) -> tuple[str | None, str]:
    """(имя блока, остаток строки) — понимает «### TITLE», «**ПЛАН**», «TITLE: ...»."""
    match = _MARKER_RE.match(line)
    if not match:
        return None, ""
    raw_name, rest = match.group(1), match.group(2)
    name = _MARKER_LOOKUP.get(raw_name.strip().upper())
    if not name:
        return None, ""
    stripped = line.strip()
    # иначе абзац, начинающийся со слова «ПЛАН», станет заголовком блока
    header_like = (
        stripped.startswith(("#", "*"))
        or not rest.strip()
        or ":" in stripped[: len(raw_name) + 4]
    )
    return (name, rest) if header_like else (None, "")


def parse_digest(raw: str) -> dict:
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    # модель часто подставляет само название вместо строки «### TITLE» —
    # тогда заголовком считаем то, что стоит до первого маркера
    stray_title = ""

    for line in (raw or "").splitlines():
        name, rest = _marker(line)
        if name:
            current = name
            blocks.setdefault(name, [])
            if rest.strip():
                blocks[name].append(rest.strip())
            continue
        if current is None:
            if not stray_title and line.strip():
                heading = _HEADING_RE.match(line)
                stray_title = (heading.group(1) if heading else line).strip()
            continue
        blocks[current].append(line)

    def joined(name: str) -> str:
        return "\n".join(blocks.get(name, [])).strip()

    title = joined("TITLE").splitlines() or ([stray_title] if stray_title else [])
    outline = [
        re.sub(r"^\s*[-*•]\s*", "", l).strip()
        for l in blocks.get("OUTLINE", [])
        if l.strip().startswith(("-", "*", "•"))
    ]
    glossary: list[tuple[str, str]] = []
    for line in blocks.get("GLOSSARY", []):
        line = re.sub(r"^\s*[-*•]\s*", "", line).strip()
        if not line:
            continue
        # дефис — только отбитый пробелами: иначе «$\\epsilon$-жадный подход»
        # разрезается пополам по дефису внутри самого термина
        match = re.match(r"^\**(.+?)\**\s+[—–−-]\s+(.+)$", line)
        if match:
            # «**Термин** $формула$» оставляет звёздочки внутри — убираем их
            # отовсюду, а формулу разберёт рендер
            term = match.group(1).replace("**", "").replace("__", "").strip(" *_")
            glossary.append((term, match.group(2).strip()))

    return {
        "title": (title[0].strip(" *#\"«»:").strip()[:120] if title else ""),
        "abstract": joined("ABSTRACT"),
        "outline": outline,
        "glossary": glossary,
    }


def assemble_document(
    sections: list[Section],
    slides: list[Slide],
    digest: dict,
    source_name: str,
    duration: float,
) -> LectureDoc:
    title = digest.get("title") or Path(source_name).stem
    return LectureDoc(
        title=title,
        source_name=source_name,
        duration=duration,
        abstract=digest.get("abstract", ""),
        outline=digest.get("outline", []),
        glossary=[tuple(g) for g in digest.get("glossary", [])],
        sections=sections,
        slides=slides,
    )
