"""Детекция и дедупликация слайдов.

Идея: лекция на 3 часа — это десятки уникальных слайдов и сотни тысяч кадров.
Поэтому:

1. дёшево семплируем видео в серые кадры 320x180 (пайпом, без записи на диск);
2. считаем dHash + грубую карту яркости, режем поток на «прогоны» — участки,
   где картинка не меняется;
3. выкидываем короткие прогоны (перелистывания, анимации, мышь);
4. склеиваем «постепенно наполняющиеся» слайды (пункты появляются по одному)
   в один — берём самый полный кадр;
5. глобально дедуплицируем: если к слайду вернулись через полчаса, это тот же
   слайд, у него просто два интервала показа;
6. для уцелевших достаём опорный кадр в полном разрешении.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from PIL import Image

from ..core.config import Settings
from ..core.models import MediaInfo, Slide
from ..core.utils import Progress, ensure_dir
from .media import Region, grab_frame, iter_gray_frames, region_to_box, sampled_region_box

log = logging.getLogger("frankenDoodle.slides")

SMALL = 64  # сторона грубой карты яркости; мельче — теряются строки текста


# --------------------------------------------------------------------------- #
# Перцептивные хэши
# --------------------------------------------------------------------------- #
def dhash(gray: np.ndarray, n: int) -> int:
    """Разностный хэш: n*n бит, устойчив к яркости и лёгкому шуму."""
    img = Image.fromarray(gray).resize((n + 1, n), Image.BOX)
    arr = np.asarray(img, dtype=np.int16)
    bits = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_frac(a: int, b: int, nbits: int) -> float:
    return bin(a ^ b).count("1") / nbits


def small_map(gray: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(gray).resize((SMALL, SMALL), Image.BOX), dtype=np.float32)


def pixel_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Средняя разница яркости. Годится только для грубых сцен."""
    return float(np.abs(a - b).mean() / 255.0)


def diff_frac(
    a: np.ndarray, b: np.ndarray, threshold: float = 25.0, mask: np.ndarray | None = None
) -> float:
    """Доля участков кадра, изменившихся заметно.

    Именно эта величина разделяет слайды: у двух разных слайдов одной
    презентации она 0.018–0.03, у одного и того же слайда — около нуля,
    а курсор мыши или мигающая каретка дают меньше 0.001. Средняя разница
    яркости на таких парах отличается всего в полтора раза и порога не даёт.

    `mask` (True = игнорировать) исключает живое видео — плашку с камерой
    лектора, таймер, бегущую строку.
    """
    changed = np.abs(a - b) > threshold
    if mask is None:
        return float(changed.mean())
    usable = ~mask
    return float((changed & usable).sum() / max(1, int(usable.sum())))


def live_video_mask(
    smalls: list[np.ndarray], threshold: float = 25.0, ratio: float = 0.30
) -> np.ndarray | None:
    """Участки кадра, которые меняются почти всё время.

    Врезка с камерой лектора занимает пару процентов площади, но шевелится
    в каждом кадре — и одна перебивает порог смены слайда, из-за чего один
    слайд разваливается на пять «разных». Контент слайда, наоборот, меняется
    только на переходах, поэтому частота изменений их надёжно разделяет.

    Возвращает None, если маскировать нечего или если «живой» оказалась
    слишком большая часть кадра (запись с камеры целиком — там маскировать
    нельзя, иначе сравнивать станет нечего).
    """
    if len(smalls) < 12:
        return None
    changes = np.zeros(smalls[0].shape, dtype=np.int32)
    for previous, current in zip(smalls, smalls[1:]):
        changes += np.abs(previous - current) > threshold
    frequency = changes / (len(smalls) - 1)
    mask = frequency > ratio

    share = float(mask.mean())
    if share < 0.002:
        return None
    if share > 0.40:
        log.info("«живым» оказалось %.0f%% кадра — маску не применяю", share * 100)
        return None
    log.info("маскирую постоянно меняющиеся области: %.1f%% кадра", share * 100)
    return mask


def edge_density(small: np.ndarray) -> float:
    """Насколько «насыщен» кадр — прокси для количества контента на слайде."""
    gx = np.abs(np.diff(small, axis=1)).mean()
    gy = np.abs(np.diff(small, axis=0)).mean()
    return float((gx + gy) / 2 / 255.0)


def is_progressive_build(
    prev: np.ndarray,
    cur: np.ndarray,
    threshold: float = 18.0,
    mask: np.ndarray | None = None,
) -> bool:
    """Похоже ли, что к слайду просто дорисовали содержимое.

    Признак — односторонность изменений: контент появился, но ничего не
    исчезло. Направление «появления» задаёт фон: на светлой теме новое
    содержимое делает пиксели темнее, на тёмной — светлее.

    Расстояние между хэшами для этой задачи не годится: слайды одной
    презентации сделаны по общему шаблону и различаются как раз в пределах
    любого разумного порога.
    """
    diff = prev - cur
    usable = ~mask if mask is not None else np.ones_like(diff, dtype=bool)
    total = max(1, int(usable.sum()))
    darker = float(((diff > threshold) & usable).sum() / total)
    lighter = float(((diff < -threshold) & usable).sum() / total)
    light_background = float(np.median(prev[usable])) > 127.0
    grew, shrank = (darker, lighter) if light_background else (lighter, darker)
    if not 0.0005 < grew < 0.30:
        return False
    # «Исчезло» должно быть пренебрежимо и в абсолюте, и относительно
    # появившегося: у настоящей дорисовки shrank ровно ноль, а у двух разных
    # слайдов одного шаблона — уже вдвое больше абсолютного порога.
    return shrank < max(0.003, 0.10 * grew)


# --------------------------------------------------------------------------- #
# Прогоны
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    start: float
    end: float
    rep_hash: int
    rep_small: np.ndarray
    rep_time: float
    occurrences: list[tuple[float, float]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def sample_video(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    progress: Progress | None = None,
    region: Region | None = None,
) -> tuple[list[float], list[int], list[np.ndarray], list[np.ndarray]]:
    """Один проход декодирования: времена, хэши и карты яркости кадров.

    Кадры складываем целиком (три часа при 0.5 к/с — это 22 МБ), потому что
    маску живого видео можно построить только увидев всю запись, а
    декодировать её второй раз слишком дорого.

    `region` — панель с материалом в долях кадра: у составного кадра сравниваем
    только её, иначе лектор в соседней панели с камерой выглядит как «слайд
    меняется каждую секунду».
    """
    expected = max(1.0, info.duration * cfg.sample_fps)
    times: list[float] = []
    hashes: list[int] = []
    smalls: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    pane = sampled_region_box(region, info.width, info.height) if region else None

    for count, (t, gray) in enumerate(iter_gray_frames(video, cfg.sample_fps), 1):
        if pane:
            gray = gray[pane[1] : pane[3], pane[0] : pane[2]]
        times.append(t)
        hashes.append(dhash(gray, cfg.hash_size))
        smalls.append(small_map(gray))
        profiles.append(column_profile(gray))
        if progress and count % 40 == 0:
            # в минутах записи, а не только в кадрах: «80/3292» ни о чём не
            # говорит, а «3 из 110 мин» сразу показывает, сколько ещё ждать
            progress(
                0.8 * count / expected,
                f"разобрано {t / 60:.0f} из {info.duration / 60:.0f} мин "
                f"({count}/{int(expected)} кадров)",
            )

    return times, hashes, smalls, profiles


def column_profile(gray: np.ndarray, top_share: float = 0.3) -> np.ndarray:
    """Средняя яркость по столбцам — дешёвый отпечаток положения камеры.

    Считаем только по верхней части кадра: внизу стоит лектор, и профиль по
    всему кадру измеряет его перемещение, а не движение камеры. Замер на живой
    лекции: по всему кадру 90-й процентиль сдвига 110 px, по верхней трети —
    50 px, и доля неподвижных кадров выше.
    """
    rows = max(1, int(gray.shape[0] * top_share))
    return gray[:rows].mean(axis=0).astype(np.float32)


def horizontal_shift(a: np.ndarray, b: np.ndarray, limit: int = 80) -> int:
    """Насколько кадр b сдвинут относительно a, пикселей."""
    x, y = a - a.mean(), b - b.mean()
    corr = np.correlate(x, y, mode="full")
    center = len(x) - 1
    lo, hi = max(0, center - limit), min(len(corr), center + limit + 1)
    return int(np.argmax(corr[lo:hi]) + lo - center)


def static_flags(profiles: list[np.ndarray], tolerance: int = 6) -> list[bool]:
    """Для каждого сэмпла: стоит ли камера на месте.

    На живой лекции оператор ведёт камеру за лектором. Во время проводки кадр
    смазан, доска видна кусками, а любое сравнение кадров теряет смысл — сдвиг
    на треть кадра выглядит как «изменилось всё».
    """
    if len(profiles) < 2:
        return [True] * len(profiles)
    flags = [True]
    for i in range(1, len(profiles)):
        flags.append(abs(horizontal_shift(profiles[i - 1], profiles[i])) <= tolerance)
    log.info("камера неподвижна в %.0f%% сэмплов", 100 * sum(flags) / len(flags))
    return flags


def snap_to_static(index: int, flags: list[bool], radius: int) -> int:
    """Ближайший к `index` момент, когда камера стояла."""
    for offset in range(radius + 1):
        for candidate in (index - offset, index + offset):
            if 0 <= candidate < len(flags) and flags[candidate]:
                return candidate
    return index


def rolling_median(smalls: list[np.ndarray], window: int) -> list[np.ndarray]:
    """Медиана карт яркости по скользящему окну — так уходит движущийся лектор."""
    if window <= 1 or len(smalls) < 3:
        return list(smalls)
    stack = np.stack(smalls)
    half = window // 2
    out = []
    for i in range(len(smalls)):
        lo, hi = max(0, i - half), min(len(smalls), i + half + 1)
        out.append(np.median(stack[lo:hi], axis=0))
    return out


def ink(small: np.ndarray, threshold: float = 28.0) -> float:
    """Доля «написанного» — насколько кадр темнее собственного фона."""
    background = float(np.percentile(small, 90))  # доска светлее написанного
    return float((background - small > threshold).mean())


def find_erasures(smalls: list[np.ndarray], drop: float = 0.4) -> list[int]:
    """Индексы кадров, ПОСЛЕ которых доску стёрли.

    Самый ценный кадр у доски — последний перед стиранием: на нём написанное
    целиком. Стирание видно как резкое падение количества написанного.
    """
    inks = [ink(s) for s in smalls]
    marks = []
    for i in range(1, len(inks)):
        if inks[i - 1] > 0.01 and inks[i] < inks[i - 1] * (1 - drop):
            marks.append(i - 1)
    return marks


def periodic_runs(
    times: list[float],
    smalls: list[np.ndarray],
    cfg: Settings,
    interval: float,
    median: list[np.ndarray] | None = None,
    profiles: list[np.ndarray] | None = None,
) -> list[Run]:
    """Кадры через равные промежутки плюс кадры перед стиранием.

    Доска и экран с кодом — это не колода слайдов, а непрерывно растущий холст:
    искать «смену слайда» там нечего. Поэтому снимаем регулярно, а дальше
    работают те же склейка постепенного наполнения и дедупликация.
    """
    if not times:
        return []

    if median is None:
        window = max(3, int(round(cfg.median_window * cfg.sample_fps)))
        median = rolling_median(smalls, window) if cfg.person_removal else list(smalls)

    step = max(1, int(round(interval * cfg.sample_fps)))
    flags = static_flags(profiles, cfg.camera_tolerance) if profiles else [True] * len(times)

    # Сетка по времени, каждая точка притянута к ближайшему статичному моменту.
    # Так число кадров задаётся сеткой, а не поведением оператора: группировка
    # по «участкам неподвижности» на живой лекции даёт сотни огрызков.
    picks = {snap_to_static(i, flags, step // 2) for i in range(step - 1, len(times), step)}
    picks.update(snap_to_static(i, flags, step // 2) for i in find_erasures(median))
    picks.add(snap_to_static(len(times) - 1, flags, step))

    runs: list[Run] = []
    for index in sorted(picks):
        start = times[max(0, index - step + 1)]
        end = times[min(index + 1, len(times) - 1)]
        small = median[index]
        runs.append(
            Run(
                start=start,
                end=max(end, start + interval),
                rep_hash=dhash(small.astype(np.uint8), cfg.hash_size),
                rep_small=small,
                rep_time=times[index],
            )
        )
    log.info("периодических кадров: %d (интервал %.0f с)", len(runs), interval)
    return runs


def detect_runs(
    times: list[float],
    hashes: list[int],
    smalls: list[np.ndarray],
    cfg: Settings,
    mask: np.ndarray | None = None,
) -> list[Run]:
    nbits = cfg.hash_size * cfg.hash_size
    step = 1.0 / cfg.sample_fps if cfg.sample_fps else 1.0

    runs: list[Run] = []
    cur: Run | None = None
    # копим кадры текущего прогона, чтобы взять «самый поздний спокойный»
    cur_frames: list[tuple[float, int, np.ndarray]] = []

    def close(run: Run, frames: list[tuple[float, int, np.ndarray]]) -> None:
        # берём кадр на 70% длительности: анимации уже отыграли,
        # а переход к следующему слайду ещё не начался
        target = run.start + 0.7 * max(0.0, run.end - run.start)
        t, h, s = min(frames, key=lambda f: abs(f[0] - target))
        run.rep_time, run.rep_hash, run.rep_small = t, h, s
        runs.append(run)

    for t, h, s in zip(times, hashes, smalls):
        if cur is None:
            cur = Run(start=t, end=t + step, rep_hash=h, rep_small=s, rep_time=t)
            cur_frames = [(t, h, s)]
            continue

        changed = (
            diff_frac(s, cur.rep_small, mask=mask) > cfg.change_diff
            or hamming_frac(h, cur.rep_hash, nbits) > cfg.change_hash
        )
        if changed:
            cur.end = t
            close(cur, cur_frames)
            cur = Run(start=t, end=t + step, rep_hash=h, rep_small=s, rep_time=t)
            cur_frames = [(t, h, s)]
        else:
            cur.end = t + step
            cur_frames.append((t, h, s))

    if cur is not None and cur_frames:
        close(cur, cur_frames)

    log.info("прогонов до фильтрации: %d", len(runs))
    return runs


def filter_and_merge(runs: list[Run], cfg: Settings, mask: np.ndarray | None = None) -> list[Run]:
    """Отсев коротких прогонов и склейка постепенно наполняющихся слайдов."""
    nbits = cfg.hash_size * cfg.hash_size
    kept = [r for r in runs if r.duration >= cfg.min_slide_seconds]
    log.info("после отсева коротких (<%.0fс): %d", cfg.min_slide_seconds, len(kept))

    merged: list[Run] = []
    for run in kept:
        if merged:
            prev = merged[-1]
            similar = hamming_frac(run.rep_hash, prev.rep_hash, nbits) < cfg.build_hash
            if similar and is_progressive_build(prev.rep_small, run.rep_small, mask=mask):
                # тот же слайд, просто дорисовали пункты — оставляем более
                # насыщенный кадр, а интервал показа расширяем
                prev.end = run.end
                if edge_density(run.rep_small) >= edge_density(prev.rep_small):
                    prev.rep_hash = run.rep_hash
                    prev.rep_small = run.rep_small
                    prev.rep_time = run.rep_time
                continue
        run.occurrences = []
        merged.append(run)
    log.info("после склейки постепенных слайдов: %d", len(merged))
    return merged


def deduplicate(runs: list[Run], cfg: Settings, mask: np.ndarray | None = None) -> list[Run]:
    """Глобальная дедупликация: возврат к уже показанному слайду."""
    nbits = cfg.hash_size * cfg.hash_size
    unique: list[Run] = []
    for run in runs:
        match = None
        for u in unique:
            if (
                diff_frac(run.rep_small, u.rep_small, mask=mask) < cfg.dup_diff
                and hamming_frac(run.rep_hash, u.rep_hash, nbits) < cfg.dup_hash
            ):
                match = u
                break
        if match is not None:
            match.occurrences.append((run.start, run.end))
        else:
            run.occurrences = [(run.start, run.end)]
            unique.append(run)
    log.info("уникальных слайдов: %d", len(unique))

    if len(unique) > cfg.max_slides:
        log.warning(
            "слайдов %d > лимита %d — оставляю самые долго показанные",
            len(unique),
            cfg.max_slides,
        )
        by_time = sorted(unique, key=lambda r: -sum(e - s for s, e in r.occurrences))
        unique = sorted(by_time[: cfg.max_slides], key=lambda r: r.start)
    return unique


def crop_to_region(image: Path, region: Region) -> None:
    """Вырезает из сохранённого кадра панель с материалом; если резать нечего, кадр не меняется."""
    try:
        with Image.open(image) as img:
            rgb = img.convert("RGB")
            box = region_to_box(region, rgb.width, rgb.height)
            if box[2] - box[0] < 32 or box[3] - box[1] < 32:
                return
            if box == (0, 0, rgb.width, rgb.height):
                return
            rgb.crop(box).save(image)
    except Exception:  # noqa: BLE001
        return


# Dark letterbox / player chrome: a dark, flat band at the edge that steps up sharply
# into the slide. Brightness is 0..255; spread is the 90th minus the 10th percentile.
DARK_BORDER_MIN_LINES = 10
DARK_BORDER_WINDOW = 4  # lines checked at the edge and on each side of the step
DARK_BORDER_MAX_LEVEL = 95.0
# a border line has next to no bright pixels; thin light text on a dark slide has more
DARK_BORDER_MAX_BRIGHT_SHARE = 0.002
DARK_BORDER_PROBE_SPREAD = 30.0
DARK_BORDER_LINE_SPREAD = 35.0
DARK_BORDER_MIN_STEP = 35.0
# Fallback for a non-dark solid frame shared by all four edges.
RING_MAX_SPREAD = 40.0
RING_MIN_CONTENT_PIXELS = 3  # fewer differing pixels in a line is noise, not a page number
RING_PADDING = 2
# the sampled ring is 1/20 of the shorter side deep, but at most 4 lines
RING_DEPTH_DIVISOR = 20
RING_MAX_DEPTH = 4


def _spread(pixels: np.ndarray) -> float:
    low, high = np.percentile(pixels, [10, 90])
    return float(high - low)


def _is_dark_and_flat(pixels: np.ndarray, *, max_spread: float) -> bool:
    bright_share = float(np.mean(pixels > DARK_BORDER_MAX_LEVEL))
    return bright_share <= DARK_BORDER_MAX_BRIGHT_SHARE and _spread(pixels) <= max_spread


def _dark_border_depth(ordered: np.ndarray) -> int:
    """Thickness of a dark letterbox band at the start of `ordered` lines, 0 if there is none.

    Pass the lines in scan order: rows from the top, `gray[::-1]` from the bottom, and the
    transposed image for columns.
    """
    count = len(ordered)
    if count < DARK_BORDER_MIN_LINES:
        return 0

    # line 0 is skipped: H.264 edge noise and 1px drop shadows live there
    probe = ordered[1:DARK_BORDER_WINDOW]
    if not _is_dark_and_flat(probe, max_spread=DARK_BORDER_PROBE_SPREAD):
        return 0

    depth = 1
    while depth < count and _is_dark_and_flat(ordered[depth], max_spread=DARK_BORDER_LINE_SPREAD):
        depth += 1

    if depth <= 1 or depth >= count - DARK_BORDER_WINDOW:
        return 0
    border_level = float(np.median(ordered[max(1, depth - DARK_BORDER_WINDOW) : depth]))
    inside_level = float(np.percentile(ordered[depth : depth + DARK_BORDER_WINDOW], 75))
    if inside_level - border_level < DARK_BORDER_MIN_STEP:
        return 0
    return depth


def _uniform_ring_box(gray: np.ndarray, tolerance: int) -> tuple[int, int, int, int] | None:
    """Content box inside a solid-colour frame around all four edges, or None if there is none."""
    height, width = gray.shape
    ring_depth = min(RING_MAX_DEPTH, max(1, min(height, width) // RING_DEPTH_DIVISOR))
    ring = np.concatenate(
        [
            gray[:ring_depth, :].ravel(),
            gray[-ring_depth:, :].ravel(),
            gray[:, :ring_depth].ravel(),
            gray[:, -ring_depth:].ravel(),
        ]
    )
    if _spread(ring) > RING_MAX_SPREAD:
        return None

    border = float(np.median(ring))
    content = np.abs(gray - border) > tolerance
    rows = np.where(content.sum(axis=1) >= RING_MIN_CONTENT_PIXELS)[0]
    cols = np.where(content.sum(axis=0) >= RING_MIN_CONTENT_PIXELS)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (
        max(0, int(cols[0]) - RING_PADDING),
        max(0, int(rows[0]) - RING_PADDING),
        min(width, int(cols[-1]) + 1 + RING_PADDING),
        min(height, int(rows[-1]) + 1 + RING_PADDING),
    )


def crop_borders(
    image: Path, tolerance: int = 16, min_keep: float = 0.35
) -> tuple[int, int, int, int] | None:
    """Trim dark letterbox/player chrome or uniform outer borders around a slide frame.

    Checks each of the 4 sides independently for uniform dark borders with a sharp
    transition into slide content (robust to H.264 edge noise, 1px drop-shadow lines,
    and asymmetric top bars or 4:3 pillarboxes). Falls back to uniform-ring detection
    for non-dark solid borders. Returns the crop box in original pixel coordinates, or None.
    """
    try:
        with Image.open(image) as img:
            rgb = img.convert("RGB")
            gray = np.asarray(rgb.convert("L"), dtype=np.int16)
    except Exception:  # noqa: BLE001
        return None

    height, width = gray.shape
    top = _dark_border_depth(gray)
    bottom = height - _dark_border_depth(gray[::-1])
    left = _dark_border_depth(gray.T)
    right = width - _dark_border_depth(gray.T[::-1])

    if (left, top, right, bottom) == (0, 0, width, height):
        ring_box = _uniform_ring_box(gray, tolerance)
        if ring_box is None:
            return None
        left, top, right, bottom = ring_box

    if bottom <= top or right <= left:
        return None
    kept = ((bottom - top) * (right - left)) / (height * width)
    if kept > 0.985 or kept < min_keep:
        return None

    box = (left, top, right, bottom)
    try:
        with Image.open(image) as img:
            img.convert("RGB").crop(box).save(image)
    except Exception:  # noqa: BLE001
        return None
    log.debug("обрезал поля у %s: осталось %.0f%%", image.name, kept * 100)
    return box


def extract_slides(
    video: Path,
    info: MediaInfo,
    cfg: Settings,
    out_dir: Path,
    progress: Progress | None = None,
    mode: str = "slides",
    region: Region | None = None,
) -> list[Slide]:
    """Полный проход: кадры -> уникальные слайды с картинками.

    `mode` выбирает стратегию съёмки: у колоды слайдов есть дискретные смены,
    у доски и экрана с кодом — нет, там снимаем регулярно. `region` — панель
    с материалом у составного кадра: сравниваются и сохраняются только она.
    """
    if not info.has_video:
        return []

    if progress:
        progress.stage_start("slides", "разбор видеоряда")

    times, hashes, smalls, profiles = sample_video(video, info, cfg, progress, region)
    if not times:
        return []

    if mode in ("board", "screencast"):
        interval = cfg.board_interval if mode == "board" else cfg.screencast_interval
        if progress:
            progress(0.82, f"регулярная съёмка каждые {interval:.0f} с")
        # Оператор ведёт камеру за лектором. Во время проводки снимать нечего,
        # а сравнивать кадры бессмысленно: сдвиг на треть кадра выглядит как
        # «изменилось всё». Поэтому работаем только на статичных участках.
        # Интервал подгоняем под длительность: фиксированные 20 с на записи в
        # полтора часа дали бы триста кадров, а нужен десяток-другой снимков
        # доски.
        interval = max(interval, info.duration / max(1, cfg.board_target_frames))
        window = max(3, int(round(cfg.median_window * cfg.sample_fps)))
        median = rolling_median(smalls, window) if cfg.person_removal else list(smalls)
        # Маску считаем по УЖЕ усреднённой последовательности: там колеблется
        # только то, что медиана не добила — остаточный след лектора. Написанное
        # на доске меняется односторонне и в маску не попадает.
        mask = live_video_mask(median, threshold=18.0, ratio=0.25)
        runs = periodic_runs(
            times,
            smalls,
            cfg,
            interval,
            median,
            profiles if cfg.stabilise_camera else None,
        )
        runs = filter_and_merge(runs, cfg, mask)
    else:
        if progress:
            progress(0.82, "поиск постоянно меняющихся областей")
        mask = live_video_mask(smalls, ratio=cfg.live_ratio) if cfg.mask_live_video else None
        runs = detect_runs(times, hashes, smalls, cfg, mask)
        runs = filter_and_merge(runs, cfg, mask)

    runs = deduplicate(runs, cfg, mask)
    del smalls

    ensure_dir(out_dir)
    slides: list[Slide] = []
    for i, run in enumerate(runs):
        if progress:
            progress(
                (i + 1) / max(1, len(runs)),
                f"слайд {i + 1}/{len(runs)}: извлечение кадра",
            )
        png = out_dir / f"slide_{len(slides) + 1:03d}.png"
        try:
            grab_frame(video, run.rep_time, png, cfg.slide_max_width)
        except RuntimeError as exc:
            log.warning("не удалось достать кадр на %.1fs: %s", run.rep_time, exc)
            continue

        if region:
            crop_to_region(png, region)
        # Поиск однотонного поля принял бы чистые края доски за рамку и срезал
        # бы их до написанного, поэтому доску не трогаем.
        if cfg.crop_borders and mode != "board":
            crop_borders(png)

        slides.append(
            Slide(
                index=len(slides) + 1,
                image=str(png),
                occurrences=sorted(run.occurrences),
                captured_at=run.rep_time,
                phash=f"{run.rep_hash:x}",
            )
        )

    log.info("итог: %d слайдов", len(slides))
    if progress:
        progress(1.0, f"найдено уникальных слайдов: {len(slides)}")
    return slides
