"""Board frame cleanup: remove the lecturer via SAM 2 temporal median and crop to the board.

1. Rough bounding boxes for the board/screen and lecturer are supplied externally
   (e.g., by an agent subagent inspecting the frames).
2. SAM 2 tracks the lecturer silhouette across neighboring video frames; masked pixels
   are excluded from the temporal median so real board pixels replace the person.
3. On the clean frame without the lecturer, SAM 2 refines the board/screen boundary
   and crops tightly with PIL (no generative inpainting).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..core.config import Settings
from ..core.models import Slide
from ..core.utils import Progress, ensure_dir
from . import sam2_mask
from .media import grab_frame

log = logging.getLogger("frankenDoodle.cleanup")

MOVED_ENOUGH = 0.12
Box = tuple[int, int, int, int]


@dataclass
class Regions:
    board: tuple[float, float, float, float] | None = None
    person: tuple[float, float, float, float] | None = None


def parse_box(raw) -> tuple[float, float, float, float] | None:
    """Convert `[x1, y1, x2, y2]` in 0..1000 coordinates into unit fractions."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        values = [float(value) for value in raw]
    except (TypeError, ValueError):
        return None
    if max(values) <= 1.0 and min(values) >= 0.0:
        x1, y1, x2, y2 = values
    else:
        x1, y1, x2, y2 = (value / 1000.0 for value in values)
    x1, x2 = sorted((max(0.0, x1), min(1.0, x2)))
    y1, y2 = sorted((max(0.0, y1), min(1.0, y2)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (x1, y1, x2, y2)


def regions_from_dict(data: object) -> Regions:
    """Extract `Regions(board, person)` from a parsed JSON dict."""
    if not isinstance(data, dict):
        return Regions()
    return Regions(board=parse_box(data.get("board")), person=parse_box(data.get("person")))


def parse_regions(answer: str) -> Regions:
    """Parse JSON string containing `board` and `person` boxes into `Regions`."""
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    if not match:
        return Regions()
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return Regions()
    return regions_from_dict(data)


def load_regions_map(raw_data: object, slide_indices: list[int]) -> dict[int, Regions]:
    """Resolve per-slide `Regions` from a JSON object or list supplied by an agent.

    Supported shapes:
    - `{"default": {"board": [...], "person": null}, "slides": {"1": {"person": [...]}}}`
    - `{"slides": [{"slide_index": 1, "board": [...], "person": [...]}]}`
    - `[{"slide_index": 1, "board": [...], "person": [...]}]`
    """
    default = Regions()
    entries: dict[int, dict] = {}

    if isinstance(raw_data, list):
        for item in raw_data:
            if isinstance(item, dict) and isinstance(item.get("slide_index"), int):
                entries[item["slide_index"]] = item
    elif isinstance(raw_data, dict):
        default = regions_from_dict(raw_data.get("default"))
        raw_slides = raw_data.get("slides")
        if isinstance(raw_slides, dict):
            for key, value in raw_slides.items():
                try:
                    slide_id = int(key)
                except (TypeError, ValueError):
                    continue
                if isinstance(value, dict):
                    entries[slide_id] = value
        elif isinstance(raw_slides, list):
            for item in raw_slides:
                if isinstance(item, dict) and isinstance(item.get("slide_index"), int):
                    entries[item["slide_index"]] = item
        elif "board" in raw_data or "person" in raw_data:
            default = regions_from_dict(raw_data)
    else:
        raise ValueError("regions JSON must be an object or a list of per-slide entries")

    resolved: dict[int, Regions] = {}
    for slide_index in slide_indices:
        entry = entries.get(slide_index)
        if entry is None:
            resolved[slide_index] = Regions(board=default.board, person=default.person)
            continue
        board = parse_box(entry["board"]) if "board" in entry else default.board
        person = parse_box(entry["person"]) if "person" in entry else default.person
        resolved[slide_index] = Regions(board=board, person=person)
    return resolved


def to_pixels(box: tuple[float, float, float, float], width: int, height: int) -> Box:
    left = int(round(box[0] * width))
    top = int(round(box[1] * height))
    right = int(round(box[2] * width))
    bottom = int(round(box[3] * height))
    return (max(0, left), max(0, top), min(width, right), min(height, bottom))


def crop_is_sane(box: tuple[float, float, float, float], cfg: Settings) -> bool:
    """Reject tiny board boxes smaller than `cfg.clean_min_area` of the frame."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    return area >= cfg.clean_min_area


def crop_to_box(image: Path, box: tuple[float, float, float, float]) -> bool:
    """Crop `image` in-place to unit-fraction `box` without altering pixels."""
    try:
        with Image.open(image) as img:
            rgb = img.convert("RGB")
            pixels = to_pixels(box, rgb.width, rgb.height)
            if pixels[2] - pixels[0] < 32 or pixels[3] - pixels[1] < 32:
                return False
            if pixels == (0, 0, rgb.width, rgb.height):
                return False
            rgb.crop(pixels).save(image)
    except (OSError, ValueError) as exc:
        log.warning("не смог обрезать %s: %s", image.name, exc)
        return False
    return True


def crop_to_sam_box(image: Path, rough_box: Box, cfg: Settings) -> bool:
    """Refine `rough_box` with SAM 2 and crop `image` tightly to the segmented board/screen."""
    try:
        with Image.open(image) as img:
            rgb = img.convert("RGB")
            frame = np.asarray(rgb, dtype=np.uint8)
        mask = sam2_mask.segment_object(
            frame,
            rough_box,
            model_id=cfg.sam_model,
            device=cfg.sam_device,
        )
        bounds = sam2_mask.mask_bounds(mask, min_area=cfg.clean_min_area)
        if bounds is None or bounds == (0, 0, rgb.width, rgb.height):
            return False
        rough_width = max(1, rough_box[2] - rough_box[0])
        rough_height = max(1, rough_box[3] - rough_box[1])
        overlap_width = max(0, min(bounds[2], rough_box[2]) - max(bounds[0], rough_box[0]))
        overlap_height = max(0, min(bounds[3], rough_box[3]) - max(bounds[1], rough_box[1]))
        if overlap_width / rough_width < 0.60 or overlap_height / rough_height < 0.60:
            log.info("SAM выбрал только часть материала на %s — оставляю грубую рамку", image.name)
            return False
        if bounds[2] - bounds[0] < 32 or bounds[3] - bounds[1] < 32:
            return False
        rgb.crop(bounds).save(image)
    except sam2_mask.Sam2Unavailable as exc:
        log.warning("SAM 2 не смог уточнить края %s: %s", image.name, exc)
        return False
    except (OSError, ValueError) as exc:
        log.warning("не смог обрезать %s по SAM-маске: %s", image.name, exc)
        return False
    return True


def median_patch(
    video: Path,
    moment: float,
    image: Path,
    box: Box,
    tmp_dir: Path,
    window: float = 90.0,
    count: int = 9,
    max_width: int = 1600,
    tolerance: int = 24,
    sam_model: str = "",
    sam_device: str = "auto",
    sam_mask_dilation: int = 9,
    crop: Box | None = None,
) -> float | None:
    """Replace only the SAM 2 lecturer mask on `image` with a masked temporal median."""
    if not sam_model:
        log.warning("SAM 2 не настроен для %s — лектора не удаляю", image.name)
        return None
    if not sam2_mask.available():
        log.warning("SAM 2 не установлен — лектора на %s не удаляю", image.name)
        return None

    ensure_dir(tmp_dir)
    count = max(3, int(count))
    if count % 2 == 0:
        count += 1
    with Image.open(image) as img:
        target = img.convert("RGB")
        size = target.size
        before = np.asarray(target, dtype=np.int16)

    samples: list[tuple[float, np.ndarray]] = []
    for i, offset in enumerate(np.linspace(-window / 2, window / 2, count)):
        piece = tmp_dir / f"{image.stem}_{i}.png"
        try:
            grab_frame(video, max(0.0, moment + float(offset)), piece, max_width)
            with Image.open(piece) as frame:
                rgb = frame.convert("RGB")
                if crop and rgb.size != size:
                    rgb = rgb.crop(crop)
                if rgb.size != size:
                    rgb = rgb.resize(size, Image.LANCZOS)
                samples.append((float(offset), np.asarray(rgb, dtype=np.uint8)))
        except (RuntimeError, OSError):
            continue
        finally:
            piece.unlink(missing_ok=True)

    if len(samples) < 3:
        return 0.0

    frames = [frame for _, frame in samples]
    anchor_index = min(range(len(samples)), key=lambda index: abs(samples[index][0]))
    try:
        person_masks = sam2_mask.lecturer_masks(
            frames,
            anchor_index,
            box,
            model_id=sam_model,
            device=sam_device,
            dilation=sam_mask_dilation,
        )
    except sam2_mask.Sam2Unavailable as exc:
        log.warning("SAM 2 недоступен для %s — лектора не удаляю: %s", image.name, exc)
        return None

    if len(person_masks) != len(frames):
        log.warning("SAM 2 вернул неполную последовательность масок для %s", image.name)
        return 0.0
    anchor_mask = np.asarray(person_masks[anchor_index], dtype=bool)
    if anchor_mask.shape != before.shape[:2] or not anchor_mask.any():
        log.info("SAM 2 не нашёл лектора на опорном кадре %s", image.name)
        return 0.0

    median = sam2_mask.masked_median(frames, person_masks)
    patched = before.copy()
    patched[anchor_mask] = median[anchor_mask]
    Image.fromarray(patched.astype(np.uint8)).save(image)

    region_before = before[anchor_mask]
    region_after = patched[anchor_mask]
    changed = np.abs(region_after - region_before).max(axis=1) > tolerance
    return float(changed.mean())


def clean_slide(
    slide: Slide,
    video: Path,
    regions: Regions,
    cfg: Settings,
    cache_dir: Path,
    *,
    remove_person: bool | None = None,
    crop_material: bool | None = None,
) -> dict:
    """Clean one slide image in-place using supplied `regions` and SAM 2."""
    image = Path(slide.image)
    report = {"cropped": False, "person": "", "moved": 0.0}
    if not image.exists():
        return report

    remove_person = cfg.clean_person if remove_person is None else remove_person
    crop_material = cfg.clean_crop if crop_material is None else crop_material

    board = regions.board if crop_material else None
    if board and not crop_is_sane(board, cfg):
        log.info("рамка доски на слайде %d слишком мала — не режу", slide.index)
        board = None

    # Always remove the lecturer in full-frame coordinates before cropping so SAM sees clean edges.
    if remove_person and regions.person:
        with Image.open(image) as img:
            pixels = to_pixels(regions.person, img.width, img.height)
        moved = median_patch(
            video,
            slide.frame_time,
            image,
            pixels,
            cache_dir / ".frames",
            window=cfg.clean_window,
            count=cfg.clean_samples,
            max_width=cfg.slide_max_width,
            sam_model=cfg.sam_model,
            sam_device=cfg.sam_device,
            sam_mask_dilation=cfg.sam_mask_dilation,
            crop=slide.crop,
        )
        if moved is None:
            report["person"] = "нет SAM"
        else:
            report["moved"] = moved
            report["person"] = "медиана" if moved >= MOVED_ENOUGH else "остался"

    if board:
        with Image.open(image) as img:
            rough_pixels = to_pixels(board, img.width, img.height)
        report["cropped"] = crop_to_sam_box(image, rough_pixels, cfg)
        if not report["cropped"]:
            report["cropped"] = crop_to_box(image, board)
    return report


def stage_copies(slides: list[Slide], out_dir: Path) -> None:
    """Copy slide images to `out_dir` before in-place cleaning so raw slide cache stays intact."""
    ensure_dir(out_dir)
    for slide in slides:
        source = Path(slide.image)
        if not source.exists():
            continue
        target = out_dir / f"slide_{slide.index:03d}{source.suffix}"
        if source != target:
            shutil.copyfile(source, target)
        slide.image = str(target)


def refresh_slide(slide: Slide, cfg: Settings) -> None:
    """Recompute slide perceptual hash after cropping or lecturer removal."""
    from .slides import dhash, small_map

    image = Path(slide.image)
    if not image.exists():
        return
    try:
        with Image.open(image) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32)
        slide.phash = f"{dhash(small_map(gray).astype(np.uint8), cfg.hash_size):x}"
    except (OSError, ValueError):
        pass


def clean_slides(
    slides: list[Slide],
    video: Path,
    regions_by_slide: dict[int, Regions],
    cfg: Settings,
    cache_dir: Path,
    progress: Progress | None = None,
    *,
    remove_person: bool | None = None,
    crop_material: bool | None = None,
) -> tuple[list[str], set[int]]:
    """Clean all slides using per-slide `Regions` and return `(warnings, occluded_slide_indices)`."""
    ensure_dir(cache_dir)
    cropped = 0
    removed = 0
    no_sam = 0
    occluded: set[int] = set()

    for i, slide in enumerate(slides, 1):
        if progress:
            progress(i / max(1, len(slides)), f"чистка кадров {i}/{len(slides)}")
        regions = regions_by_slide.get(slide.index, Regions())
        try:
            report = clean_slide(
                slide,
                video,
                regions,
                cfg,
                cache_dir,
                remove_person=remove_person,
                crop_material=crop_material,
            )
        except Exception as exc:  # noqa: BLE001 — one broken frame must not abort the run
            log.warning("не смог почистить слайд %d: %s", slide.index, exc)
            continue

        cropped += bool(report["cropped"])
        removed += report["person"] == "медиана"
        if report["person"] in ("остался", "нет SAM"):
            occluded.add(slide.index)
        no_sam += report["person"] == "нет SAM"
        if report["cropped"] or report["person"] == "медиана":
            refresh_slide(slide, cfg)

    log.info(
        "чистка: обрезано %d, лектор убран на %d, остался на %d",
        cropped,
        removed,
        len(occluded),
    )
    if progress:
        progress(1.0, f"обрезано {cropped}, лектор убран на {removed}")

    warnings: list[str] = []
    if no_sam:
        warnings.append(
            f"SAM 2 не установлен или не настроен — лектор оставлен на {no_sam} кадрах. "
            "Поставьте `uv sync --extra sam` (на NVIDIA он входит в `--extra cuda`) и "
            "скачайте модель: `uv run hf download facebook/sam2.1-hiera-tiny`."
        )
    stuck = len(occluded) - no_sam
    if stuck > 0:
        warnings.append(
            f"На {stuck} кадрах лектор закрывает доску и стоял там всё время — "
            "подставить настоящие пиксели неоткуда; кадры оставлены как есть."
        )
    return warnings, occluded
