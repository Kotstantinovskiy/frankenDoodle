"""Чистка кадров: обрезать до доски и убрать лектора.

Кадр лекции у доски — это на треть стена, стол и ряды парт, а по центру стоит
человек, закрывающий как раз написанное. В PDF это лишнее место, а модели при
конспектировании — лишние токены и лишний повод отвлечься.

Порядок важен:

1. **Грубые рамки.** Мультимодальная модель показывает доску/экран и лектора.
2. **Лектор — правдой.** SAM 2 отслеживает его точный силуэт по соседним
   кадрам. Закрытые человеком пиксели не входят в медиану, поэтому достаточно,
   чтобы кусок доски был открыт хотя бы на нескольких кадрах окна.
3. **Точный край.** Уже на кадре без лектора SAM 2 выделяет саму доску или
   экран. Картинка обрезается по тесной рамке этой маски обычным `crop` из PIL;
   ни один пиксель не дорисовывается.

Кадры, с которых лектора убрать не удалось, возвращаются наружу отдельным
списком: сверка слайдов не должна выбирать их представителем группы.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..ai.llm import LLMClient
from ..ai.prompting import Prompts, prompt_version
from ..core.config import Settings
from ..core.models import Slide
from ..core.utils import Progress, ensure_dir, file_fingerprint, read_json, text_key, write_json
from .media import grab_frame
from . import sam2_mask

log = logging.getLogger("frankenDoodle.cleanup")

# Насколько кадр должен измениться внутри рамки с лектором, чтобы считать, что
# медиана его действительно убрала, а не просто размазала.
MOVED_ENOUGH = 0.12
Box = tuple[int, int, int, int]


@dataclass
class Regions:
    board: tuple[float, float, float, float] | None = None
    person: tuple[float, float, float, float] | None = None


def parse_box(raw) -> tuple[float, float, float, float] | None:
    """`[x1, y1, x2, y2]` в тысячных долях кадра → доли единицы."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) / 1000.0 for v in raw)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((max(0.0, x1), min(1.0, x2)))
    y1, y2 = sorted((max(0.0, y1), min(1.0, y2)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return (x1, y1, x2, y2)


def parse_regions(answer: str) -> Regions:
    """Разбор ответа модели. Всё непонятное — просто «не нашли»."""
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    if not match:
        return Regions()
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return Regions()
    if not isinstance(data, dict):
        return Regions()
    return Regions(board=parse_box(data.get("board")), person=parse_box(data.get("person")))


def to_pixels(box: tuple[float, float, float, float], width: int, height: int) -> Box:
    left = int(round(box[0] * width))
    top = int(round(box[1] * height))
    right = int(round(box[2] * width))
    bottom = int(round(box[3] * height))
    return (max(0, left), max(0, top), min(width, right), min(height, bottom))


def crop_is_sane(box: tuple[float, float, float, float], cfg: Settings) -> bool:
    """Рамка меньше четверти кадра почти наверняка означает, что модель
    показала на кусок доски, а не на доску. Резать по ней — потерять материал."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    return area >= cfg.clean_min_area


def ask_regions(
    image: Path, client: LLMClient, cfg: Settings, cache_dir: Path
) -> Regions:
    prompts = Prompts(cfg.doc_language)
    key = text_key(prompt_version(), cfg.vision_key(), file_fingerprint(image))
    cache_path = cache_dir / f"regions_{key}.json"
    cached = read_json(cache_path)
    if cached is not None:
        return Regions(
            board=tuple(cached["board"]) if cached.get("board") else None,
            person=tuple(cached["person"]) if cached.get("person") else None,
        )

    question = (
        "Найди на кадре рамку доски (или экрана) и рамку лектора. Ответ — JSON."
        if cfg.doc_language != "en"
        else "Find the board (or screen) rectangle and the lecturer rectangle. Answer with JSON."
    )
    answer = client.chat(
        [
            {"role": "system", "content": prompts.render("slide_regions")},
            {"role": "user", "content": question},
        ],
        images=[image],
        max_tokens=120,
    )
    regions = parse_regions(answer)
    write_json(
        cache_path,
        {
            "board": list(regions.board) if regions.board else None,
            "person": list(regions.person) if regions.person else None,
            "answer": answer[:200],
        },
    )
    return regions


def crop_to_box(image: Path, box: tuple[float, float, float, float]) -> bool:
    """Обычная обрезка, ничего не дорисовывая."""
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
    """Обрезает кадр по точному контуру доски/экрана, найденному SAM 2.

    ``rough_box`` лишь подсказывает SAM, какой большой объект нужен. Для
    прямоугольной картинки берётся тесная рамка маски; содержимое кадра не
    меняется и не дорисовывается.
    """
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
        # Промпт просит VLM накрыть все куски материала одной рамкой. Если SAM
        # выбрал только одну доску из двух или только слайд рядом с доской, его
        # рамка резко сожмётся по одной из осей. Лучше оставить грубую рамку,
        # чем незаметно потерять половину лекционного материала.
        rough_width = max(1, rough_box[2] - rough_box[0])
        rough_height = max(1, rough_box[3] - rough_box[1])
        overlap_width = max(
            0, min(bounds[2], rough_box[2]) - max(bounds[0], rough_box[0])
        )
        overlap_height = max(
            0, min(bounds[3], rough_box[3]) - max(bounds[1], rough_box[1])
        )
        if overlap_width / rough_width < 0.60 or overlap_height / rough_height < 0.60:
            log.info("SAM выбрал только часть материала на %s — оставляю рамку VLM", image.name)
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
    """Заменяет медианой только точную SAM-маску лектора на опорном кадре.

    Само изображение остаётся кадром в момент `moment`: фон, записи и положение
    камеры вне силуэта не смешиваются с другими секундами. Возвращается доля
    изменившихся пикселей внутри маски; если SAM не настроен или недоступен —
    None, чтобы вызывающий код отличал «не двигался» от «нечем убирать».
    Если силуэт пуст, кадр не меняется — прямоугольником по доске не рискуем.

    `crop` — рамка, по которой сохранённый кадр обрезан от полей: соседние
    кадры режутся по ней же, а не сплющиваются под размер обрезки.
    """
    if not sam_model:
        log.warning("SAM 2 не настроен для %s — лектора не удаляю", image.name)
        return None
    if not sam2_mask.available():
        log.warning("SAM 2 не установлен — лектора на %s не удаляю", image.name)
        return None

    ensure_dir(tmp_dir)
    # Центральный сэмпл обязан совпадать с сохранённым опорным кадром: именно
    # его SAM-маску мы затем заменяем. Старые конфиги могли содержать чётное
    # число сэмплов, где нулевого смещения у linspace нет.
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
    client: LLMClient,
    cfg: Settings,
    cache_dir: Path,
    *,
    remove_person: bool | None = None,
    crop_material: bool | None = None,
) -> dict:
    """Чистит картинку одного слайда на месте. Возвращает, что удалось сделать."""
    image = Path(slide.image)
    report = {"cropped": False, "person": "", "moved": 0.0}
    if not image.exists():
        return report

    remove_person = cfg.clean_person if remove_person is None else remove_person
    crop_material = cfg.clean_crop if crop_material is None else crop_material
    regions = ask_regions(image, client, cfg, cache_dir)

    board = regions.board if crop_material else None
    if board and not crop_is_sane(board, cfg):
        log.info("рамка доски на слайде %d слишком мала — не режу", slide.index)
        board = None

    # Лектора всегда убираем в координатах полного кадра. Только после этого
    # SAM видит чистый край доски и не принимает силуэт человека за её границу.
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
        # Если SAM не установлен или отверг подозрительную маску, сохраняем
        # прежнее безопасное поведение: грубая рамка VLM, без генерации.
        report["cropped"] = crop_to_sam_box(image, rough_pixels, cfg)
        if not report["cropped"]:
            report["cropped"] = crop_to_box(image, board)
    return report


def stage_copies(slides: list[Slide], out_dir: Path) -> None:
    """Переносит слайды на копии картинок и переключает на них ссылки.

    Чистка меняет пиксели, а исходные png лежат в кэше этапа слайдов. Если
    править их на месте, выключить чистку станет нельзя: кэш уже испорчен, а
    видео заново не разбирается.
    """
    import shutil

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
    """Пересчитывает хэш: после обрезки старый относится к другой картинке."""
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
    client: LLMClient,
    cfg: Settings,
    cache_dir: Path,
    progress: Progress | None = None,
    *,
    remove_person: bool | None = None,
    crop_material: bool | None = None,
) -> tuple[list[str], set[int]]:
    """Проход по всем слайдам.

    Возвращает предупреждения для интерфейса и номера кадров, с которых лектора
    убрать не удалось: сверка слайдов не должна выбирать их представителем.
    """
    ensure_dir(cache_dir)
    def clean_one(slide: Slide):
        try:
            return slide, clean_slide(
                slide,
                video,
                client,
                cfg,
                cache_dir,
                remove_person=remove_person,
                crop_material=crop_material,
            ), None
        except Exception as exc:  # noqa: BLE001 — один кадр не повод ронять прогон
            return slide, None, exc

    workers = max(1, min(int(cfg.llm_concurrency), len(slides)))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        log.info("чистка %d кадров в %d параллельных потоках", len(slides), workers)
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="slide-clean")
        reports = pool.map(clean_one, slides)
    else:
        pool = None
        reports = map(clean_one, slides)

    cropped = 0
    removed = 0
    no_sam = 0
    occluded: set[int] = set()
    for i, (slide, report, error) in enumerate(reports, 1):
        if progress:
            progress(i / max(1, len(slides)), f"чистка кадров {i}/{len(slides)}")
        if error is not None:
            log.warning("не смог почистить слайд %d: %s", slide.index, error)
            continue
        assert report is not None
        cropped += bool(report["cropped"])
        removed += report["person"] == "медиана"
        if report["person"] in ("остался", "нет SAM"):
            occluded.add(slide.index)
        no_sam += report["person"] == "нет SAM"
        if report["cropped"] or report["person"] == "медиана":
            refresh_slide(slide, cfg)

    if pool is not None:
        pool.shutdown()

    log.info(
        "чистка: обрезано %d, лектор убран на %d, остался на %d",
        cropped, removed, len(occluded),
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
