"""Deterministic layout preview grids and material-pane geometry helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..core.models import MediaInfo
from ..core.utils import ensure_dir
from .media import Region, grab_frame

KINDS = ("slides", "board", "screencast", "talking")
MODE_FOR_KIND = {
    "slides": "slides",
    "board": "board",
    "screencast": "screencast",
    "talking": "slides",
}

MIN_PANE_AREA = 0.15
MAX_PANE_AREA = 0.90
EDGE_SNAP = 0.04

PANE_CONTENT = {
    "slides": "slides",
    "presentation": "slides",
    "board": "board",
    "whiteboard": "board",
    "blackboard": "board",
    "screencast": "screencast",
    "screen": "screencast",
    "code": "screencast",
    "notebook": "screencast",
    "terminal": "screencast",
}


def parse_box(raw) -> Region | None:
    """Convert `[x1, y1, x2, y2]` in 0..1000 coordinates into unit fractions."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) / 1000.0 for value in raw)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((max(0.0, x1), min(1.0, x2)))
    y1, y2 = sorted((max(0.0, y1), min(1.0, y2)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (x1, y1, x2, y2)


def sample_grid(
    video: Path, info: MediaInfo, out: Path, count: int = 6, width: int = 640
) -> Path | None:
    """Build a 2-column JPEG grid of frames sampled evenly across the video."""
    from PIL import Image

    if info.duration <= 0:
        return None
    ensure_dir(out.parent)
    moments = [info.duration * (0.08 + 0.84 * i / max(1, count - 1)) for i in range(count)]

    tiles = []
    tmp = out.parent / ".grid"
    ensure_dir(tmp)
    for i, moment in enumerate(moments):
        piece = tmp / f"g{i}.png"
        try:
            grab_frame(video, moment, piece, width)
            with Image.open(piece) as img:
                tiles.append(img.convert("RGB").copy())
        except (RuntimeError, OSError):
            continue
        finally:
            piece.unlink(missing_ok=True)

    if not tiles:
        return None

    columns = 2
    rows = (len(tiles) + columns - 1) // columns
    cell_width = max(tile.width for tile in tiles)
    cell_height = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (columns * cell_width, rows * cell_height), (240, 240, 240))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % columns) * cell_width, (i // columns) * cell_height))
    canvas.save(out, format="JPEG", quality=85, optimize=True)
    return out


@dataclass
class Layout:
    """Detected lecture kind and optional cropped material pane."""

    kind: str
    region: Region | None = None

    @property
    def mode(self) -> str:
        return MODE_FOR_KIND[self.kind]


def parse_kind(answer: str) -> str:
    text = (answer or "").strip().upper()
    for kind in KINDS:
        if kind.upper() in text:
            return kind
    return "slides"


def is_split(answer: str) -> bool:
    return "SPLIT" in (answer or "").upper()


def normalize_pane(region: Region) -> Region:
    """Snap near-edge borders to frame edges and extend side panes to full height."""
    x1, y1, x2, y2 = region
    x1 = 0.0 if x1 < EDGE_SNAP else x1
    y1 = 0.0 if y1 < EDGE_SNAP else y1
    x2 = 1.0 if x2 > 1 - EDGE_SNAP else x2
    y2 = 1.0 if y2 > 1 - EDGE_SNAP else y2
    if (x1 == 0.0 or x2 == 1.0) and y2 - y1 >= 0.5:
        y1, y2 = 0.0, 1.0
    return (x1, y1, x2, y2)


def parse_material(answer: str) -> tuple[Region | None, str | None]:
    """Parse `{"material": [x1, y1, x2, y2], "content": "SLIDES"}` into `(region, kind)`."""
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    if not match:
        return None, None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    region = parse_box(data.get("material"))
    if region is None:
        return None, None
    region = normalize_pane(region)
    area = (region[2] - region[0]) * (region[3] - region[1])
    if not MIN_PANE_AREA <= area <= MAX_PANE_AREA:
        return None, None
    content = str(data.get("content") or "").strip().lower()
    return region, PANE_CONTENT.get(content)
