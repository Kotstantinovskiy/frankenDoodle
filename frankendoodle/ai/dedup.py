"""Contact-sheet stitching and slide group merging for visual slide deduplication."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..core.models import Slide
from ..video.slides import diff_frac


def compose_sheet(
    images: list[Path], out: Path, cell_width: int = 1100, cols: int = 2
) -> Path:
    """Stitch slide images into a numbered JPEG contact sheet."""
    from PIL import Image, ImageDraw, ImageFont

    from ..render.fonts import sans_bold_file

    cols = max(1, min(cols, len(images)))
    gap = 14
    badge = max(28, cell_width // 14)
    font_file = sans_bold_file()
    font = ImageFont.truetype(str(font_file), badge) if font_file else ImageFont.load_default()

    cells: list[Image.Image] = []
    for path in images:
        with Image.open(path) as img:
            cell = img.convert("RGB")
            if cell.width != cell_width:
                height = max(1, round(cell.height * cell_width / cell.width))
                cell = cell.resize((cell_width, height), Image.LANCZOS)
            else:
                cell = cell.copy()
        cells.append(cell)

    rows = [cells[i : i + cols] for i in range(0, len(cells), cols)]
    row_heights = [max(cell.height for cell in row) for row in rows]
    width = cols * cell_width + (cols + 1) * gap
    height = sum(row_heights) + (len(rows) + 1) * gap

    canvas = Image.new("RGB", (width, height), (200, 30, 30))
    draw = ImageDraw.Draw(canvas)
    number = 0
    y = gap
    for row, row_height in zip(rows, row_heights):
        x = gap
        for cell in row:
            number += 1
            canvas.paste(cell, (x, y))
            label = str(number)
            box = draw.textbbox((0, 0), label, font=font)
            pad = badge // 3
            draw.rectangle(
                (x, y, x + (box[2] - box[0]) + 2 * pad, y + (box[3] - box[1]) + 2 * pad),
                fill=(200, 30, 30),
            )
            draw.text((x + pad - box[0], y + pad - box[1]), label, font=font, fill=(255, 255, 255))
            x += cell_width + gap
        y += row_height + gap

    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="JPEG", quality=85, optimize=True)
    return out


def parse_review(answer: str, count: int) -> tuple[list[tuple[list[int], int]], set[int]]:
    """Parse JSON review output into `(groups_with_keep, discarded_numbers)`."""
    text = (answer or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    groups: list[tuple[list[int], int]] = []
    discarded: set[int] = set()
    seen: set[int] = set()
    if match:
        try:
            data = json.loads(match.group(0))
        except ValueError:
            data = {}
        raw_discard = data.get("discard") or data.get("drop") or []
        if isinstance(raw_discard, list):
            discarded = {
                number
                for number in raw_discard
                if isinstance(number, int) and 1 <= number <= count
            }
            seen.update(discarded)
        for raw in data.get("groups") or []:
            if isinstance(raw, list):
                members, keep = raw, None
            elif isinstance(raw, dict):
                members = raw.get("same") or raw.get("frames") or []
                keep = raw.get("keep")
            else:
                continue
            numbers = sorted(
                {num for num in members if isinstance(num, int) and 1 <= num <= count and num not in seen}
            )
            if not numbers:
                continue
            seen.update(numbers)
            groups.append((numbers, keep if keep in numbers else numbers[-1]))

    for number in range(1, count + 1):
        if number not in seen:
            groups.append(([number], number))
    return sorted(groups, key=lambda pair: pair[0][0]), discarded


def parse_groups(answer: str, count: int) -> list[tuple[list[int], int]]:
    """Return only parsed `(members, keep)` groups."""
    return parse_review(answer, count)[0]


def chain_windows(slides: list[Slide], window: int) -> list[list[Slide]]:
    """Split slides into overlapping windows of `window` items with 1-slide overlap."""
    window = max(2, window)
    step = window - 1
    batches: list[list[Slide]] = []
    for start in range(0, len(slides), step):
        chunk = slides[start : start + window]
        if len(chunk) < 2 and batches:
            break
        batches.append(chunk)
    return batches


def frame_map(path: str):
    """Load a small grayscale map matching the slide-change detector."""
    from PIL import Image

    from ..video.slides import small_map

    try:
        with Image.open(path) as img:
            return small_map(np.asarray(img.convert("L"), dtype=np.float32))
    except (OSError, ValueError):
        return None


def split_drifted(members: list[Slide], limit: float) -> list[list[Slide]]:
    """Optionally split a merged chain whenever a frame drifts past `limit` from its anchor."""
    if limit <= 0 or len(members) < 2:
        return [members]

    chunks: list[list[Slide]] = [[members[0]]]
    anchor = frame_map(members[0].image)
    for member in members[1:]:
        current = frame_map(member.image)
        drifted = (
            anchor is not None
            and current is not None
            and anchor.shape == current.shape
            and diff_frac(anchor, current) > limit
        )
        if drifted:
            chunks.append([member])
            anchor = current
        else:
            chunks[-1].append(member)
    return chunks


def merge_slides(
    slides: list[Slide],
    same: set[tuple[int, int]],
    preferred: set[int] | None = None,
    drift_limit: float = 0.0,
) -> list[Slide]:
    """Collapse linked duplicate slides into single representatives with combined intervals.

    A group keeps a printable frame when it has one, so a poorly captured duplicate never
    replaces a clean one.
    """
    preferred = preferred or set()
    parent = {slide.index: slide.index for slide in slides}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in same:
        if left in parent and right in parent:
            parent[find(right)] = find(left)

    groups: dict[int, list[Slide]] = {}
    for slide in slides:
        groups.setdefault(find(slide.index), []).append(slide)

    pieces: dict[int, list[Slide]] = {}
    for members in groups.values():
        for chunk in split_drifted(members, drift_limit):
            pieces[chunk[0].index] = chunk

    merged: list[Slide] = []
    for slide in slides:
        if slide.index not in pieces:
            continue
        members = pieces[slide.index]
        slide.occurrences = sorted({occ for member in members for occ in member.occurrences})
        printable = [member for member in members if not member.is_reference_only] or members
        chosen = [member for member in printable if member.index in preferred]
        best = chosen[-1] if chosen else printable[-1]
        slide.image = best.image
        slide.captured_at = best.captured_at
        slide.phash = best.phash
        slide.is_reference_only = best.is_reference_only
        merged.append(slide)

    for position, slide in enumerate(merged, 1):
        slide.index = position
    return merged
