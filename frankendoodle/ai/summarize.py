"""Section splitting, semantic plan slicing, answer parsing, and document assembly."""

from __future__ import annotations

import bisect
import logging
import re
from pathlib import Path

from ..core.config import Settings
from ..core.models import LectureDoc, Section, Slide, Transcript
from ..core.utils import fmt_ts
from ..render.slide_placement import remove_markers

log = logging.getLogger("frankenDoodle.summarize")

TITLE_RE = re.compile(r"^\s*(?:TITLE|ЗАГОЛОВОК)\s*[:：]\s*(.+)$", re.IGNORECASE | re.MULTILINE)
DEFAULT_FULL_DIGEST_MAX_CHARS = 180_000


def _parse_timestamp_seconds(value: object) -> float:
    """Accept float/int seconds or `MM:SS` / `H:MM:SS` strings."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if ":" in stripped:
            parts = [float(part) for part in stripped.split(":")]
            if len(parts) == 2:
                return parts[0] * 60.0 + parts[1]
            if len(parts) == 3:
                return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        return float(stripped)
    raise ValueError(f"Invalid timestamp value: {value!r}")


# --------------------------------------------------------------------------- #
# Semantic planning helpers (full transcript + slide timeline)
# --------------------------------------------------------------------------- #
def _slide_label(slide: Slide) -> str:
    """`SLIDE 3`, or `SLIDE 3 (board)` when the pane the frame came from is known."""
    if slide.pane:
        return f"SLIDE {slide.index} ({slide.pane})"
    return f"SLIDE {slide.index}"


def build_plan_transcript(
    transcript: Transcript,
    slides: list[Slide],
    *,
    timestamp_step: float = 30.0,
) -> str:
    """Format the full lecture transcript with inline slide markers and periodic timestamps."""
    lines: list[str] = []
    if slides:
        lines.append("=== SLIDES TIMELINE ===")
        for slide in slides:
            spans = ", ".join(
                f"{fmt_ts(start, True)}-{fmt_ts(end, True)}" for start, end in slide.occurrences
            )
            lines.append(
                f"{_slide_label(slide)}: {spans} ({round(slide.start)}s-{round(slide.end)}s)"
            )
        lines.append("")

    events: list[tuple[float, int, str]] = []
    for slide in slides:
        label = _slide_label(slide)
        for start, _end in slide.occurrences:
            events.append((start, 0, f"[{label} @ {fmt_ts(start, True)} ({round(start)}s)]"))
    for segment in transcript.segments:
        text = segment.text.strip()
        if text:
            events.append((segment.start, 1, text))
    events.sort(key=lambda item: (item[0], item[1]))

    lines.append("=== TRANSCRIPT ===")
    last_stamp = -timestamp_step
    for moment, kind, content in events:
        if kind == 0:
            lines.append(f"\n{content}")
            last_stamp = moment
            continue
        if moment - last_stamp >= timestamp_step:
            lines.append(f"\n[{fmt_ts(moment, True)} ({round(moment)}s)] {content}")
            last_stamp = moment
        else:
            lines.append(content)

    return "\n".join(lines).strip() + "\n"


def _is_left_out(plan_entry: dict) -> bool:
    """Breaks (`skip`) and course logistics (`kind: admin`) never become note sections."""
    is_logistics = str(plan_entry.get("kind") or "").strip().lower() == "admin"
    return bool(plan_entry.get("skip")) or is_logistics


def build_sections_from_plan(
    transcript: Transcript,
    slides: list[Slide],
    plan: dict,
) -> tuple[list[Section], list[dict]]:
    """Slice transcript segments and slides into semantic sections defined by `plan`."""
    raw_entries = plan.get("sections") if isinstance(plan, dict) else None
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("plan JSON must contain a non-empty `sections` list")

    active_entries: list[dict] = []
    for raw in raw_entries:
        if not isinstance(raw, dict) or _is_left_out(raw):
            continue
        start = _parse_timestamp_seconds(raw["start"])
        end = _parse_timestamp_seconds(raw["end"])
        if end < start:
            start, end = end, start
        active_entries.append(
            {
                "start": start,
                "end": end,
                "title": str(raw.get("title") or "").strip(),
                "summary": str(raw.get("summary") or "").strip(),
                "slide_indices": [
                    int(idx) for idx in (raw.get("slide_indices") or []) if isinstance(idx, int)
                ],
            }
        )

    if not active_entries:
        raise ValueError("plan JSON has no non-skipped sections")

    active_entries.sort(key=lambda entry: entry["start"])
    valid_slide_ids = {slide.index for slide in slides}
    assigned_slides: set[int] = set()
    for entry in active_entries:
        unique_ids: list[int] = []
        for idx in entry["slide_indices"]:
            if idx in valid_slide_ids and idx not in assigned_slides:
                assigned_slides.add(idx)
                unique_ids.append(idx)
        entry["slide_indices"] = unique_ids

    buckets: list[list[str]] = [[] for _ in active_entries]
    for segment in transcript.segments:
        text = segment.text.strip()
        if not text:
            continue
        midpoint = (segment.start + segment.end) / 2.0
        for i, entry in enumerate(active_entries):
            is_last = i == len(active_entries) - 1
            in_span = entry["start"] <= midpoint < entry["end"]
            if in_span or (is_last and entry["start"] <= midpoint <= entry["end"] + 1.0):
                buckets[i].append(text)
                break

    sections: list[Section] = []
    metadata: list[dict] = []
    for entry, texts in zip(active_entries, buckets):
        body_transcript = " ".join(texts).strip()
        if not body_transcript and not entry["slide_indices"]:
            continue
        new_index = len(sections) + 1
        sections.append(
            Section(
                index=new_index,
                start=entry["start"],
                end=entry["end"],
                slide_indices=entry["slide_indices"],
                transcript_text=body_transcript,
            )
        )
        metadata.append(
            {
                "index": new_index,
                "planned_title": entry["title"],
                "summary": entry["summary"],
            }
        )

    if not sections:
        raise RuntimeError("Plan intervals matched zero transcript segments and zero slides")
    return sections, metadata


# --------------------------------------------------------------------------- #
# Mechanical fallback section splitting
# --------------------------------------------------------------------------- #
def build_sections(transcript: Transcript, slides: list[Slide], cfg: Settings) -> list[Section]:
    """Split a lecture mechanically by slide timeline and target character length."""
    if not slides:
        return _sections_from_time(transcript, cfg)

    timeline = sorted(
        (start, end, slide.index) for slide in slides for start, end in slide.occurrences
    )
    starts = [item[0] for item in timeline]
    buckets: list[list[str]] = [[] for _ in timeline]

    for seg in transcript.segments:
        if not seg.text.strip():
            continue
        mid = (seg.start + seg.end) / 2
        i = bisect.bisect_right(starts, mid) - 1
        buckets[max(0, i)].append(seg.text.strip())

    sections: list[Section] = []
    cur_slides: list[int] = []
    cur_text: list[str] = []
    cur_start = timeline[0][0] if timeline else 0.0
    cur_end = cur_start

    def flush(end: float) -> None:
        nonlocal cur_slides, cur_text, cur_start
        text = " ".join(part for part in cur_text if part).strip()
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
                )
            )
        cur_slides, cur_text = [], []
        cur_start = end

    for (_start, end, slide_index), texts in zip(timeline, buckets):
        cur_slides.append(slide_index)
        cur_text.extend(texts)
        cur_end = max(cur_end, end)
        long_enough = sum(len(part) for part in cur_text) >= cfg.target_section_chars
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
        if sum(len(part) for part in buf) >= cfg.target_section_chars:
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
    if len(text) <= limit * 1.4:
        return [text]
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    parts, buf = [], []
    for sentence in sentences:
        buf.append(sentence)
        if sum(len(item) + 1 for item in buf) >= limit:
            parts.append(" ".join(buf))
            buf = []
    if buf:
        if parts and sum(len(item) for item in buf) < limit * 0.3:
            parts[-1] += " " + " ".join(buf)
        else:
            parts.append(" ".join(buf))
    return parts


def _merge_tiny(sections: list[Section], cfg: Settings) -> list[Section]:
    merged: list[Section] = []
    for sec in sections:
        if (
            merged
            and len(sec.transcript_text) < cfg.min_section_chars
            and len(merged[-1].slide_indices) + len(sec.slide_indices)
            <= cfg.max_slides_per_section + 1
        ):
            prev = merged[-1]
            prev.end = sec.end
            prev.transcript_text = (prev.transcript_text + " " + sec.transcript_text).strip()
            prev.slide_indices = list(dict.fromkeys(prev.slide_indices + sec.slide_indices))
            continue
        merged.append(sec)
    for i, sec in enumerate(merged, 1):
        sec.index = i
    return merged


# --------------------------------------------------------------------------- #
# Parsing & Document Assembly
# --------------------------------------------------------------------------- #
_CODE_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
_TOP_HEADING_RE = re.compile(r"^#{1,3}\s+")


def toggle_code_fence(line: str, active_fence: str) -> tuple[bool, str]:
    """`(is_fence_line, active_fence)` after `line`; `active_fence` is "`", "~" or "" outside code."""
    match = _CODE_FENCE_RE.match(line)
    if not match:
        return False, active_fence
    fence_char = match.group(1)[0]
    if not active_fence:
        return True, fence_char
    if fence_char == active_fence:
        return True, ""
    return False, active_fence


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
        first = next((line.strip(" #*") for line in body.splitlines() if line.strip()), "")
        title = (first[:70] + "…") if len(first) > 70 else first
    if not title:
        title = f"{fmt_ts(sec.start, True)} – {fmt_ts(sec.end, True)}"
    return title.rstrip(".").strip(), _demote_headings(body)


def _demote_headings(body: str) -> str:
    """Turn `#`..`###` headings into `####`, leaving `#` comments inside code fences alone."""
    lines: list[str] = []
    active_fence = ""
    for line in body.splitlines():
        is_fence_line, active_fence = toggle_code_fence(line, active_fence)
        if not is_fence_line and not active_fence:
            line = _TOP_HEADING_RE.sub("#### ", line)
        lines.append(line)
    return "\n".join(lines)


def build_digest(sections: list[Section], limit_per_section: int = 700) -> str:
    """Build a compact truncated excerpt of all sections."""
    parts = []
    for sec in sections:
        body = re.sub(r"\n{2,}", "\n", remove_markers(sec.body_md)).strip()
        if limit_per_section > 0 and len(body) > limit_per_section:
            body = body[:limit_per_section].rsplit(" ", 1)[0] + "…"
        parts.append(
            f"[{sec.index}] {fmt_ts(sec.start, True)}–{fmt_ts(sec.end, True)} {sec.title}\n{body}"
        )
    return "\n\n".join(parts)


def build_full_digest(
    sections: list[Section],
    max_chars: int = DEFAULT_FULL_DIGEST_MAX_CHARS,
) -> str:
    """Build a full-text compilation of all sections for consistency review and digest writing."""
    parts = []
    for sec in sections:
        body = remove_markers(sec.body_md).strip()
        parts.append(
            f"=== SECTION {sec.index} ({fmt_ts(sec.start, True)}–{fmt_ts(sec.end, True)}): "
            f"{sec.title} ===\n{body}"
        )
    full = "\n\n".join(parts)
    if max_chars <= 0 or len(full) <= max_chars:
        return full
    per_section = max(1200, max_chars // max(1, len(sections)))
    return build_digest(sections, limit_per_section=per_section)


MARKERS = {
    "TITLE": ("TITLE", "НАЗВАНИЕ", "ЗАГОЛОВОК"),
    "ABSTRACT": ("ABSTRACT", "АННОТАЦИЯ"),
    "OUTLINE": ("OUTLINE", "ПЛАН"),
    "GLOSSARY": ("GLOSSARY", "СЛОВАРЬ", "ТЕРМИНЫ", "СЛОВАРЬ ТЕРМИНОВ"),
}
_MARKER_LOOKUP = {alias: key for key, aliases in MARKERS.items() for alias in aliases}
_MARKER_RE = re.compile(r"^\s*(?:#{1,4}\s*)?\**\s*([A-ZА-ЯЁ][A-ZА-ЯЁ \-]{1,30})\**\s*:?\s*(.*)$")
_HEADING_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")


def _marker(line: str) -> tuple[str | None, str]:
    match = _MARKER_RE.match(line)
    if not match:
        return None, ""
    raw_name, rest = match.group(1), match.group(2)
    name = _MARKER_LOOKUP.get(raw_name.strip().upper())
    if not name:
        return None, ""
    stripped = line.strip()
    header_like = (
        stripped.startswith(("#", "*")) or not rest.strip() or ":" in stripped[: len(raw_name) + 4]
    )
    return (name, rest) if header_like else (None, "")


def parse_digest(raw: str) -> dict:
    blocks: dict[str, list[str]] = {}
    current: str | None = None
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
        re.sub(r"^\s*[-*•]\s*", "", line).strip()
        for line in blocks.get("OUTLINE", [])
        if line.strip().startswith(("-", "*", "•"))
    ]
    glossary: list[tuple[str, str]] = []
    for line in blocks.get("GLOSSARY", []):
        line = re.sub(r"^\s*[-*•]\s*", "", line).strip()
        if not line:
            continue
        match = re.match(r"^\**(.+?)\**\s+[—–−-]\s+(.+)$", line)
        if match:
            term = match.group(1).replace("**", "").replace("__", "").strip(" *_")
            glossary.append((term, match.group(2).strip()))

    return {
        "title": (title[0].strip(' *#"«»:').strip()[:120] if title else ""),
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
        glossary=[tuple(item) for item in digest.get("glossary", [])],
        sections=sections,
        slides=slides,
    )
