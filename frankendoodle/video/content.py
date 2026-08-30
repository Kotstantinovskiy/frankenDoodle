"""Что показывают на записи: слайды, доска или экран с кодом.

Отдельный классификатор для этого заводить незачем — в пайплайне уже есть
мультимодальная модель. Один вызов на сетку из нескольких кадров отвечает на
вопрос точнее, чем любая эвристика, и не тянет за собой ни весов, ни обучения.

От ответа зависит стратегия съёмки: у колоды слайдов есть дискретные смены, а у
доски и экрана с кодом — непрерывно растущий холст, и там надо снимать регулярно.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..ai.llm import LLMClient
from ..ai.prompting import Prompts, prompt_version
from ..core.config import Settings
from ..core.models import MediaInfo
from ..core.utils import Progress, ensure_dir, read_json, text_key, write_json
from .media import grab_frame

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


def parse_kind(answer: str) -> str:
    text = (answer or "").strip().upper()
    for kind in KINDS:
        if kind.upper() in text:
            return kind
    return "slides"


def detect_content_kind(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    client: LLMClient,
    cache_dir: Path,
    progress: Progress | None = None,
) -> str:
    """Один вызов модели на сетку кадров -> вид записи."""
    ensure_dir(cache_dir)
    key = text_key(prompt_version(), cfg.llm_key(), str(video), round(info.duration))
    cache_path = cache_dir / f"kind_{key}.json"
    cached = read_json(cache_path)
    if cached:
        return cached.get("kind", "slides")

    grid = sample_grid(video, info, cache_dir / "grid.jpg")
    if grid is None:
        return "slides"

    prompts = Prompts(cfg.doc_language)
    question = (
        "Что показывают на этих кадрах?"
        if cfg.doc_language != "en"
        else "What do these frames mostly show?"
    )
    try:
        answer = client.chat(
            [
                {"role": "system", "content": prompts.render("content_kind")},
                {"role": "user", "content": question},
            ],
            images=[grid],
            max_tokens=8,
        )
    except Exception as exc:  # noqa: BLE001 — не повод останавливать разбор
        log.warning("не удалось определить вид записи (%s), считаю слайдами", exc)
        return "slides"

    kind = parse_kind(answer)
    log.info("вид записи: %s (ответ модели: %r)", kind, answer.strip()[:20])
    write_json(cache_path, {"kind": kind, "answer": answer.strip()[:40]})
    if progress:
        progress(1.0, f"вид записи: {kind}")
    return kind
