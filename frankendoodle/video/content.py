"""Что показывают на записи: слайды, доска или экран с кодом.

Отдельный классификатор для этого заводить незачем — в пайплайне уже есть
мультимодальная модель. Один вызов на сетку из нескольких кадров отвечает на
вопрос точнее, чем любая эвристика, и не тянет за собой ни весов, ни обучения.

От ответа зависит стратегия съёмки: у колоды слайдов есть дискретные смены, а у
доски и экрана с кодом — непрерывно растущий холст, и там надо снимать регулярно.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ..ai.llm import LLMClient
from ..ai.prompting import Prompts, prompt_version
from ..core.config import Settings
from ..core.models import MediaInfo
from ..core.utils import Progress, ensure_dir, read_json, text_key, write_json
from .cleanup import parse_box
from .media import Region, grab_frame, region_to_box

log = logging.getLogger("frankenDoodle.content")

KINDS = ("slides", "board", "screencast", "talking")
# «Говорящая голова» — это тот же режим слайдов: там просто нечего снимать,
# и отбраковка кадров без текста отработает как надо
MODE_FOR_KIND = {
    "slides": "slides",
    "board": "board",
    "screencast": "screencast",
    "talking": "slides",
}


def sample_grid(
    video: Path, info: MediaInfo, out: Path, count: int = 6, width: int = 640
) -> Path | None:
    """Сетка из кадров, равномерно разбросанных по записи."""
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
    cell_w = max(t.width for t in tiles)
    cell_h = max(t.height for t in tiles)
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h), (240, 240, 240))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % columns) * cell_w, (i // columns) * cell_h))
    canvas.save(out, format="JPEG", quality=85, optimize=True)
    return out


@dataclass
class Layout:
    """Что на записи и где именно в кадре лежит материал."""

    kind: str
    # панель с материалом в долях кадра; None — весь кадр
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
    """Модель сказала, что кадр склеен из нескольких панелей."""
    return "SPLIT" in (answer or "").upper()


# Панель меньше этой доли кадра — не панель, а плашка или логотип; больше —
# по сути весь кадр, резать нечего
MIN_PANE_AREA = 0.15
MAX_PANE_AREA = 0.90


# Ближе этого к краю кадра рамка считается упирающейся в край
EDGE_SNAP = 0.04


def normalize_pane(region: Region) -> Region:
    """Прижимает рамку к краям кадра и растягивает боковую панель на всю высоту.

    Модель, даже когда просишь всю панель, норовит обвести только текст. Для
    склейки «камера | экран» панель занимает всю высоту кадра, поэтому рамка,
    упёршаяся в левый или правый край, тянется сверху донизу.
    """
    x1, y1, x2, y2 = region
    x1 = 0.0 if x1 < EDGE_SNAP else x1
    y1 = 0.0 if y1 < EDGE_SNAP else y1
    x2 = 1.0 if x2 > 1 - EDGE_SNAP else x2
    y2 = 1.0 if y2 > 1 - EDGE_SNAP else y2
    if (x1 == 0.0 or x2 == 1.0) and y2 - y1 >= 0.5:
        y1, y2 = 0.0, 1.0
    return (x1, y1, x2, y2)


# Как модель называет содержимое панели -> наш вид записи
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


def parse_material(answer: str) -> tuple[Region | None, str | None]:
    """`{"material": [x1, y1, x2, y2], "content": "SLIDES"}` -> (доли кадра, вид панели)."""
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


def detect_material_region(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    client: LLMClient,
    cache_dir: Path,
) -> tuple[Region | None, str | None]:
    """Один кадр -> рамка панели с материалом и что на ней (для составного кадра)."""
    frame = cache_dir / "layout_frame.png"
    try:
        grab_frame(video, info.duration * 0.5, frame, cfg.vision_max_width)
    except RuntimeError as exc:
        log.warning("не смог достать кадр для разметки панелей: %s", exc)
        return None, None
    prompts = Prompts(cfg.doc_language)
    question = (
        "Кадр составной. Где панель с учебным материалом? Ответ — JSON."
        if cfg.doc_language != "en"
        else "The frame is composite. Where is the pane with the teaching material? Answer with JSON."
    )
    try:
        answer = client.chat(
            [
                {"role": "system", "content": prompts.render("material_region")},
                {"role": "user", "content": question},
            ],
            images=[frame],
            max_tokens=80,
        )
    except Exception as exc:  # noqa: BLE001 — без рамки работаем по всему кадру
        log.warning("не удалось разметить панели (%s), беру кадр целиком", exc)
        return None, None
    region, content = parse_material(answer)
    log.info(
        "панель с материалом: %s, на ней %s (ответ модели: %r)",
        region, content or "?", answer.strip()[:80],
    )
    if region and not dropped_pane_is_junk(frame, region, client, cfg, cache_dir):
        return None, None
    return region, content


def _keeps_material(answer: str) -> bool:
    text = (answer or "").strip().upper()
    if "DROP" in text or "НЕТ" in text:
        return False
    return "KEEP" in text or "ЕСТЬ" in text


def dropped_pane_is_junk(
    frame: Path, region: Region, client: LLMClient, cfg: Settings, cache_dir: Path
) -> bool:
    """Проверяет отрезаемую часть кадра: нет ли материала и на ней.

    Одного вопроса «где панель с материалом» мало. Замер на составном кадре
    (камера с доской слева, слайд справа): модель уверенно отдавала правую
    половину и содержимое SLIDES, отрезая доску с написанным от руки, — и
    правка промпта её не переубедила. Поэтому смотрим не на то, что модель
    выбрала, а на то, что она выбрасывает: если там есть материал, резать
    нельзя вовсе.
    """
    from PIL import Image

    with Image.open(frame) as img:
        rgb = img.convert("RGB")
        box = region_to_box(region, rgb.width, rgb.height)
        # берём самый широкий отрезаемый кусок — слева или справа от панели
        left, right = box[0], rgb.width - box[2]
        if max(left, right) < 0.08 * rgb.width:
            return True  # отрезаем полоску, там материалу не поместиться
        crop = (0, 0, box[0], rgb.height) if left >= right else (box[2], 0, rgb.width, rgb.height)
        piece = cache_dir / "dropped_pane.png"
        rgb.crop(crop).save(piece)

    prompts = Prompts(cfg.doc_language)
    question = (
        "Есть ли на этом куске учебный материал? Одно слово."
        if cfg.doc_language != "en"
        else "Does this piece carry teaching material? One word."
    )
    try:
        answer = client.chat(
            [
                {"role": "system", "content": prompts.render("dropped_pane")},
                {"role": "user", "content": question},
            ],
            images=[piece],
            max_tokens=8,
        )
    except Exception as exc:  # noqa: BLE001 — не смогли спросить, значит не режем
        log.warning("не смог проверить отрезаемую панель (%s), беру кадр целиком", exc)
        return False
    keeps = _keeps_material(answer)
    log.info(
        "в отрезаемой части материал: %s (ответ модели: %r)",
        "есть" if keeps else "нет", answer.strip()[:40],
    )
    return not keeps


def detect_layout(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    client: LLMClient,
    cache_dir: Path,
    progress: Progress | None = None,
) -> Layout:
    """Один вызов модели на сетку кадров -> вид записи и панель с материалом.

    Если кадр составной (камера с лектором рядом со слайдами), вторым вызовом
    на одиночном кадре модель показывает панель, которую стоит оставить.
    """
    ensure_dir(cache_dir)
    key = text_key(
        prompt_version(), cfg.vision_key(), str(video), round(info.duration), cfg.split_layout
    )
    cache_path = cache_dir / f"kind_{key}.json"
    cached = read_json(cache_path)
    if cached:
        region = cached.get("region")
        return Layout(cached.get("kind", "slides"), tuple(region) if region else None)

    grid = sample_grid(video, info, cache_dir / "grid.jpg")
    if grid is None:
        return Layout("slides")

    prompts = Prompts(cfg.doc_language)
    question = (
        "Что показывают на этих кадрах и как устроен кадр? Ответ — JSON."
        if cfg.doc_language != "en"
        else "What do these frames mostly show and how is the frame composed? Answer with JSON."
    )
    try:
        answer = client.chat(
            [
                {"role": "system", "content": prompts.render("content_kind")},
                {"role": "user", "content": question},
            ],
            images=[grid],
            max_tokens=40,
        )
    except Exception as exc:  # noqa: BLE001 — не повод останавливать разбор
        log.warning("не удалось определить вид записи (%s), считаю слайдами", exc)
        return Layout("slides")

    kind = parse_kind(answer)
    log.info("вид записи: %s (ответ модели: %r)", kind, answer.strip()[:60])
    region = None
    if cfg.split_layout and is_split(answer):
        region, pane_kind = detect_material_region(video, info, cfg, client, cache_dir)
        if region and pane_kind and pane_kind != kind:
            # вид записи по сетке — про весь кадр (там доминирует камера), а
            # снимать будем панель, и режим съёмки должен быть про неё
            log.info("вид записи по панели: %s вместо %s", pane_kind, kind)
            kind = pane_kind
    write_json(
        cache_path,
        {"kind": kind, "region": list(region) if region else None, "answer": answer.strip()[:80]},
    )
    if progress:
        progress(1.0, f"вид записи: {kind}" + (", составной кадр" if region else ""))
    return Layout(kind, region)


def detect_content_kind(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    client: LLMClient,
    cache_dir: Path,
    progress: Progress | None = None,
) -> str:
    """Только вид записи — для тех, кому панель не нужна."""
    return detect_layout(video, info, cfg, client, cache_dir, progress).kind
