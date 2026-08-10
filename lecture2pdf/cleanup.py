"""Чистка кадров: обрезать до доски и убрать лектора.

Кадр лекции у доски — это на треть стена, стол и ряды парт, а по центру стоит
человек, закрывающий как раз написанное. В PDF это лишнее место, а модели при
конспектировании — лишние токены и лишний повод отвлечься.

Порядок ровно такой, потому что каждый следующий шаг дороже и грязнее
предыдущего:

1. **Рамка.** Мультимодальная модель называет прямоугольник со всем материалом
   сразу — если на кадре и доска, и спроецированный слайд, рамка накрывает оба.
   Дальше обычный `crop` из PIL, ни одного придуманного пикселя.
2. **Лектор — правдой.** Человек движется, поэтому в большинстве соседних
   кадров закрытый им кусок доски открыт. Попиксельная медиана по широкому
   окну времени подставляет туда настоящие пиксели из записи.
3. **Лектор — дорисовкой.** Остаётся полупрозрачный след там, где медиана не
   набрала большинства. Только его и закрашиваем — маской, посчитанной по
   времени (см. `median_patch`), а не по цвету.

Шаг 3 по умолчанию выключен: дорисованная доска выглядит убедительно и при
этом может содержать формулу, которой никто не писал.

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
from PIL import Image, ImageFilter

from .config import Settings
from .imageedit import Box, blend_mask, make_editor
from .llm import LLMClient
from .media import grab_frame
from .models import Slide
from .prompting import Prompts, prompt_version
from .utils import Progress, ensure_dir, read_json, text_key, write_json

log = logging.getLogger("lecture2pdf.cleanup")

# Насколько кадр должен измениться внутри рамки с лектором, чтобы считать, что
# медиана его действительно убрала, а не просто размазала.
MOVED_ENOUGH = 0.12


@dataclass
class Regions:
    board: tuple[float, float, float, float] | None = None
    person: tuple[float, float, float, float] | None = None


def _box(raw) -> tuple[float, float, float, float] | None:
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
    return Regions(board=_box(data.get("board")), person=_box(data.get("person")))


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
    key = text_key(prompt_version(), cfg.llm_key(), image.name, image.stat().st_size)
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


def median_patch(
    video: Path,
    moment: float,
    image: Path,
    box: Box,
    tmp_dir: Path,
    window: float = 90.0,
    count: int = 9,
    crop: tuple[float, float, float, float] | None = None,
    max_width: int = 1600,
    ghost_out: Path | None = None,
    support: float = 0.5,
    tolerance: int = 24,
) -> float:
    """Подставляет в `box` попиксельную медиану соседних кадров.

    Возвращает долю изменившихся пикселей внутри рамки. Много — лектор ушёл, и
    на его месте теперь настоящая доска из других кадров. Мало — он там стоял
    всё окно, и медиана взяла его же.

    В `ghost_out` пишется маска пикселей, где медиане **нельзя верить**. Она
    считается из того же стека кадров и ничего не знает про цвет доски.

    Идея простая. Для спокойного пикселя доски все кадры окна почти совпадают,
    и медиана лежит рядом с каждым из них. Для пикселя, где лектор простоял
    примерно половину окна, медиана оказывается между человеком и доской — то
    есть далеко и от кадров с человеком, и от кадров без него. Это и даёт
    полупрозрачный след. Поэтому «доля кадров, которые согласны с медианой»
    отделяет призрак от доски: у доски она около единицы, у следа — ниже
    половины. Про мел и маркер при этом не нужно знать ничего: написанное
    появляется один раз и дальше стоит, то есть с медианой согласно.
    """
    ensure_dir(tmp_dir)
    with Image.open(image) as img:
        target = img.convert("RGB")
        size = target.size
        before = np.asarray(target, dtype=np.int16)

    frames: list[np.ndarray] = []
    for i, offset in enumerate(np.linspace(-window / 2, window / 2, count)):
        piece = tmp_dir / f"{image.stem}_{i}.png"
        try:
            grab_frame(video, max(0.0, moment + float(offset)), piece, max_width)
            with Image.open(piece) as frame:
                rgb = frame.convert("RGB")
                if crop:
                    rgb = rgb.crop(to_pixels(crop, rgb.width, rgb.height))
                if rgb.size != size:
                    rgb = rgb.resize(size, Image.LANCZOS)
                frames.append(np.asarray(rgb, dtype=np.uint8))
        except (RuntimeError, OSError):
            continue
        finally:
            piece.unlink(missing_ok=True)

    if len(frames) < 3:
        return 0.0

    stack = np.stack(frames).astype(np.int16)
    median = np.median(stack, axis=0).astype(np.uint8)
    left, top, right, bottom = box
    patched = before.copy()
    patched[top:bottom, left:right] = median[top:bottom, left:right]
    Image.fromarray(patched.astype(np.uint8)).save(image)

    if ghost_out is not None:
        agrees = (np.abs(stack - median.astype(np.int16)).max(axis=3) <= tolerance).mean(axis=0)
        ghost = np.zeros(agrees.shape, dtype=bool)
        ghost[top:bottom, left:right] = agrees[top:bottom, left:right] < support
        ghost_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((ghost * 255).astype(np.uint8)).save(ghost_out)

    region_before = before[top:bottom, left:right]
    region_after = patched[top:bottom, left:right]
    if region_before.size == 0:
        return 0.0
    changed = np.abs(region_after - region_before).max(axis=2) > tolerance
    return float(changed.mean())


def ghost_mask(ghost: Path, cfg: Settings, box: Box, out: Path) -> Path | None:
    """Проверяет и расширяет маску следа, посчитанную `median_patch`.

    Раньше здесь было цветовое правило: «лектор насыщенный и не в тон доски».
    Оно было выведено на одной зелёной доске и на другие не переносится —
    белая доска почти нейтральна, а цветной маркер на ней насыщеннее одежды.
    Замер на пяти записях показал и то, что правило почти никогда не
    доходило до дела: до дорисовки добирались 8 кадров из 155.

    Теперь маска приходит из времени, а не из цвета, и здесь остаётся только
    санитарная проверка: если «следом» оказалась половина рамки, значит
    посчиталось не то, и трогать кадр не нужно.
    """
    try:
        with Image.open(ghost) as img:
            mask = np.asarray(img.convert("L")) > 127
    except (OSError, ValueError):
        return None
    if not mask.any():
        return None

    left, top, right, bottom = box
    area = max(1, (right - left) * (bottom - top))
    share = mask.sum() / area
    if share > cfg.person_mask_limit or mask.mean() > cfg.person_mask_frame:
        log.info(
            "след занял %.0f%% рамки (%.0f%% кадра) на %s — не дорисовываю",
            100 * share, 100 * mask.mean(), ghost.name,
        )
        return None

    holes = Image.fromarray((mask * 255).astype(np.uint8))
    # расширяем: по краю следа всегда остаётся кайма полупрозрачных пикселей
    holes = holes.filter(ImageFilter.MaxFilter(9))
    out.parent.mkdir(parents=True, exist_ok=True)
    holes.save(out)
    log.debug("след лектора на %s: %.2f%% кадра", ghost.name, 100 * mask.mean())
    return out


def inpaint_person(
    image: Path, box: Box, cfg: Settings, editor, cache_dir: Path, ghost: Path
) -> bool:
    """Закрашивает след лектора моделью. True, если картинка изменилась.

    Модель правит весь кадр, поэтому берём из её ответа только маску следа.
    Нет маски — нет и дорисовки: без неё пришлось бы вклеивать прямоугольник
    целиком, вместе с тем, что медиана уже успела вернуть.
    """
    mask = ghost_mask(ghost, cfg, box, cache_dir / f"mask_{image.stem}.png")
    if mask is None:
        return False
    painted = cache_dir / f"inpaint_{image.stem}.png"
    drawn = editor.edit(image, painted)
    done = bool(drawn) and blend_mask(image, drawn, mask)
    mask.unlink(missing_ok=True)
    painted.unlink(missing_ok=True)
    return done


def clean_slide(
    slide: Slide,
    video: Path,
    client: LLMClient,
    cfg: Settings,
    cache_dir: Path,
    editor=None,
) -> dict:
    """Чистит картинку одного слайда на месте. Возвращает, что удалось сделать."""
    image = Path(slide.image)
    report = {"cropped": False, "person": "", "moved": 0.0}
    if not image.exists():
        return report

    regions = ask_regions(image, client, cfg, cache_dir)

    board = regions.board if cfg.clean_crop else None
    if board and crop_is_sane(board, cfg):
        report["cropped"] = crop_to_box(image, board)
    elif board:
        log.info("рамка доски на слайде %d слишком мала — не режу", slide.index)
        board = None

    if not (cfg.clean_person and regions.person):
        return report

    # рамку лектора считаем в координатах уже обрезанной картинки
    person = regions.person
    if report["cropped"] and board:
        width = board[2] - board[0]
        height = board[3] - board[1]
        person = (
            (person[0] - board[0]) / width,
            (person[1] - board[1]) / height,
            (person[2] - board[0]) / width,
            (person[3] - board[1]) / height,
        )
        if person[2] <= 0 or person[0] >= 1 or person[3] <= 0 or person[1] >= 1:
            return report  # лектор остался за краем обрезки — и хорошо
        person = (
            min(max(person[0], 0.0), 1.0),
            min(max(person[1], 0.0), 1.0),
            min(max(person[2], 0.0), 1.0),
            min(max(person[3], 0.0), 1.0),
        )

    with Image.open(image) as img:
        pixels = to_pixels(person, img.width, img.height)

    ghost = cache_dir / f"ghost_{image.stem}.png"
    moved = median_patch(
        video,
        slide.start + 0.5 * max(0.0, slide.end - slide.start),
        image,
        pixels,
        cache_dir / ".frames",
        window=cfg.clean_window,
        count=cfg.clean_samples,
        crop=board if report["cropped"] else None,
        max_width=cfg.slide_max_width,
        ghost_out=ghost,
    )
    report["moved"] = moved
    report["ghost"] = ghost_share(ghost)

    # Дорисовка идёт по следу, а не по «медиана не справилась». Раньше она
    # запускалась ровно там, где помочь не может: если лектор простоял всё
    # окно, следа нет — есть непрозрачный человек, и отличить его от доски
    # нечем. А там, где медиана сработала наполовину, остаётся полупрозрачная
    # клякса — вот её и закрашиваем.
    if editor is not None and report["ghost"] > 0:
        try:
            if inpaint_person(image, pixels, cfg, editor, cache_dir, ghost):
                report["person"] = "дорисован"
                ghost.unlink(missing_ok=True)
                return report
        except Exception as exc:  # noqa: BLE001 — дорисовка не повод падать
            log.warning("дорисовка не удалась на слайде %d: %s", slide.index, exc)

    ghost.unlink(missing_ok=True)
    report["person"] = "медиана" if moved >= MOVED_ENOUGH else "остался"
    return report


def ghost_share(ghost: Path) -> float:
    """Доля кадра, где медиане верить нельзя."""
    try:
        with Image.open(ghost) as img:
            return float((np.asarray(img.convert("L")) > 127).mean())
    except (OSError, ValueError):
        return 0.0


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
    """Пересчитывает OCR и хэш: после обрезки старые относятся к другой картинке."""
    from . import ocr as ocr_mod
    from .slides import dhash, small_map

    image = Path(slide.image)
    if not image.exists():
        return
    if cfg.use_ocr:
        slide.ocr_text = ocr_mod.ocr_image(image)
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
) -> tuple[list[str], set[int]]:
    """Проход по всем слайдам.

    Возвращает предупреждения для интерфейса и номера кадров, с которых лектора
    убрать не удалось: сверка слайдов не должна выбирать их представителем.
    """
    ensure_dir(cache_dir)
    editor = make_editor(cfg)
    if editor is not None:
        note = editor.check()
        if not note.startswith("OK"):
            log.warning("дорисовка недоступна: %s", note)
            editor = None

    cropped = 0
    removed = 0
    occluded: set[int] = set()
    for i, slide in enumerate(slides, 1):
        if progress:
            progress(i / max(1, len(slides)), f"чистка кадров {i}/{len(slides)}")
        try:
            report = clean_slide(slide, video, client, cfg, cache_dir, editor)
        except Exception as exc:  # noqa: BLE001 — один кадр не повод ронять прогон
            log.warning("не смог почистить слайд %d: %s", slide.index, exc)
            continue
        cropped += bool(report["cropped"])
        removed += report["person"] in ("медиана", "дорисован")
        if report["person"] == "остался":
            occluded.add(slide.index)
        if report["cropped"] or report["person"] in ("медиана", "дорисован"):
            refresh_slide(slide, cfg)

    log.info(
        "чистка: обрезано %d, лектор убран на %d, остался на %d",
        cropped, removed, len(occluded),
    )
    if progress:
        progress(1.0, f"обрезано {cropped}, лектор убран на {removed}")

    warnings: list[str] = []
    if occluded:
        warnings.append(
            f"На {len(occluded)} кадрах лектор закрывает доску и стоял там всё время — "
            "подставить настоящие пиксели неоткуда. "
            + (
                "Дорисовка не справилась."
                if cfg.inpaint_backend != "none"
                else "Можно включить дорисовку генеративной моделью в настройках."
            )
        )
    return warnings, occluded
