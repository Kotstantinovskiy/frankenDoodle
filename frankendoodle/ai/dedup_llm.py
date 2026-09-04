"""Финальная дедупликация слайдов мультимодальной моделью.

Пиксельные метрики видят кадр целиком и не знают, что врезка с камерой —
не контент. Маска постоянно меняющихся областей снимает основную часть
проблемы, но остаётся хвост: лектор переставил окно, всплыла нотификация,
видеокодек размазал кадр на переходе.

Модели показывают сразу несколько кадров подряд, собранных в пронумерованную
сетку, и просят её самой разбить их на группы и назвать в каждой группе самый
полный кадр. Это ближе к тому, как задачу решает человек: «одно и то же или
разное» на паре кадров с постепенно появляющимися пунктами — вопрос без
хорошего ответа, а «вот четыре кадра, оставь лучший» — вопрос осмысленный.
Заодно вызовов выходит втрое меньше, чем пар.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from ..core.config import Settings
from ..core.models import Slide
from ..core.utils import Progress, ensure_dir, file_fingerprint, read_json, text_key, write_json
from .llm import LLMClient
from ..video.slides import diff_frac
from .prompting import Prompts, prompt_version

log = logging.getLogger("frankenDoodle.dedup")


def compose_sheet(
    images: list[Path], out: Path, cell_width: int = 1100, cols: int = 2
) -> Path:
    """Собирает кадры в пронумерованную сетку — одной картинкой.

    Несколько картинок одним сообщением модель не различает: на просьбу описать
    каждую она описывает первую. Поэтому «цепочку» тоже склеиваем в одно
    изображение, а порядок задаём крупными номерами на плашках — по ним модель
    и отвечает.
    """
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
    row_heights = [max(c.height for c in row) for row in rows]
    width = cols * cell_width + (cols + 1) * gap
    height = sum(row_heights) + (len(rows) + 1) * gap

    # красный фон: границы кадров видны даже там, где сам слайд белый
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
    """Разбирает группы полезных кадров и номера кадров без учебного материала.

    Модель отвечает JSON, но не всегда чистым: то в ```json```, то с болтовнёй
    вокруг. Разбираем терпимо, а всё, что не разобралось или вышло за границы,
    считаем отдельными кадрами — потерять слайд хуже, чем не склеить дубль.
    """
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
            if isinstance(raw, list):  # {"groups": [[1, 2], [3]]}
                members, keep = raw, None
            elif isinstance(raw, dict):
                members, keep = raw.get("same") or raw.get("frames") or [], raw.get("keep")
            else:
                continue
            numbers = sorted(
                {n for n in members if isinstance(n, int) and 1 <= n <= count and n not in seen}
            )
            if not numbers:
                continue
            seen.update(numbers)
            groups.append((numbers, keep if keep in numbers else numbers[-1]))

    for number in range(1, count + 1):
        if number not in seen:
            groups.append(([number], number))
    return sorted(groups, key=lambda g: g[0][0]), discarded


def parse_groups(answer: str, count: int) -> list[tuple[list[int], int]]:
    """Совместимая обёртка для разбора только групп."""
    return parse_review(answer, count)[0]


def chain_windows(slides: list[Slide], window: int) -> list[list[Slide]]:
    """Окна по `window` кадров с перекрытием в один.

    Общий кадр на стыке нужен, чтобы группа, начавшаяся в конце одного окна,
    срослась с её продолжением в начале следующего: объединение идёт по номерам
    слайдов, и один общий номер связывает два окна.
    """
    window = max(2, window)
    step = window - 1
    out: list[list[Slide]] = []
    for start in range(0, len(slides), step):
        chunk = slides[start : start + window]
        if len(chunk) < 2 and out:
            break  # хвост из одного кадра уже был в предыдущем окне
        out.append(chunk)
    return out


def frame_map(path: str):
    """Карта яркости кадра — та же, на которой стоит детектор смены слайда."""
    from PIL import Image

    from ..video.slides import small_map

    try:
        with Image.open(path) as img:
            return small_map(np.asarray(img.convert("L"), dtype=np.float32))
    except (OSError, ValueError):
        return None


def split_drifted(members: list[Slide], limit: float) -> list[list[Slide]]:
    """Режет группу там, где кадр ушёл слишком далеко от её начала.

    Модель видит только окно из нескольких кадров, а окна перекрываются на
    один кадр. На доске, которую дописывают непрерывно, каждая соседняя пара
    честно выглядит «одним и тем же», и объединение по цепочке склеивает всю
    лекцию: замер на 20 минутах у доски дал 37 кадров -> 2. Поэтому сравниваем
    не с соседом, а с первым кадром группы — той же метрикой, на которой стоит
    детектор смены слайда.
    """
    if limit <= 0 or len(members) < 2:
        return [members]

    out: list[list[Slide]] = [[members[0]]]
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
            out.append([member])
            anchor = current
        else:
            out[-1].append(member)
    return out


def merge_slides(
    slides: list[Slide],
    same: set[tuple[int, int]],
    preferred: set[int] | None = None,
    occluded: set[int] | None = None,
    drift_limit: float = 0.0,
) -> list[Slide]:
    """Схлопывает цепочки «тот же слайд» в один, объединяя интервалы показа.

    `preferred` — кадры, которые модель назвала самыми полными. `occluded` —
    те, с которых чистка не смогла убрать лектора: на замере по белой доске
    модель дважды выбрала «самым полным» кадр, где человек стоит перед
    написанным, хотя в той же группе были кадры чище. Поэтому закрытый кадр
    берётся представителем только если в группе нет ни одного открытого.
    """
    preferred = preferred or set()
    occluded = occluded or set()
    by_index = {s.index: s for s in slides}
    parent = {s.index: s.index for s in slides}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in same:
        if a in parent and b in parent:
            parent[find(b)] = find(a)

    groups: dict[int, list[Slide]] = {}
    for slide in slides:
        groups.setdefault(find(slide.index), []).append(slide)

    # Разрезаем разъехавшиеся группы и переносим «первый кадр подгруппы» в роль
    # представителя: дальше по нему и собирается слайд.
    pieces: dict[int, list[Slide]] = {}
    for root, members in groups.items():
        for chunk in split_drifted(members, drift_limit):
            pieces[chunk[0].index] = chunk

    merged: list[Slide] = []
    for slide in slides:
        if slide.index not in pieces:
            continue
        members = pieces[slide.index]
        slide.occurrences = sorted({o for member in members for o in member.occurrences})

        # Самый полный кадр группы выбирает мультимодальная модель. Если окна
        # перекрываются и она назвала несколько, берём поздний: при постепенном
        # появлении он обычно содержит всё, что было в раннем.
        open_frames = [m for m in members if m.index not in occluded] or members
        chosen = [m for m in open_frames if m.index in preferred]
        best = chosen[-1] if chosen else open_frames[-1]
        slide.image = best.image
        slide.captured_at = best.captured_at
        slide.phash = best.phash
        merged.append(slide)
        # картинки не удаляем: на них ссылается кэш слайдов, а места они
        # занимают немного

    for position, slide in enumerate(merged, 1):
        slide.index = position
    return merged


def deduplicate_with_llm(
    slides: list[Slide],
    client: LLMClient,
    cfg: Settings,
    cache_dir: Path,
    progress: Progress | None = None,
    occluded: set[int] | None = None,
) -> list[Slide]:
    """Модель цепочкой убирает мусор, группирует дубли и выбирает лучший кадр."""
    if not slides:
        return slides
    ensure_dir(cache_dir)
    prompts = Prompts(cfg.doc_language)
    windows = chain_windows(slides, cfg.llm_dedup_window)

    same: set[tuple[int, int]] = set()
    preferred: set[int] = set()
    reviewed: dict[int, int] = {}
    discard_votes: dict[int, int] = {}

    for step, batch in enumerate(windows, 1):
        if progress:
            progress(step / max(1, len(windows)), f"сверка слайдов, окно {step}/{len(windows)}")

        key = text_key(
            prompt_version(),
            cfg.vision_key(),
            *(file_fingerprint(Path(slide.image)) for slide in batch),
        )
        cache_path = cache_dir / f"chain_{key}.json"
        cached = read_json(cache_path)
        if cached is not None:
            groups = [(g["same"], g["keep"]) for g in cached["groups"]]
            local_discarded = set(cached.get("discard", []))
        else:
            sheet = compose_sheet(
                [Path(s.image) for s in batch],
                cache_dir / f"chain_{key}.jpg",
                cfg.vision_max_width,
                cfg.llm_dedup_cols,
            )
            system = prompts.render(
                "slide_chain",
                count=len(batch),
                numbers=", ".join(str(i) for i in range(1, len(batch) + 1)),
            )
            question = (
                f"Разбей {len(batch)} кадров с картинки на группы и верни JSON."
                if cfg.doc_language != "en"
                else f"Group the {len(batch)} frames in the image and return JSON."
            )
            try:
                answer = client.chat(
                    [{"role": "system", "content": system},
                     {"role": "user", "content": question}],
                    images=[sheet],
                    max_tokens=400,
                )
            except Exception as exc:  # noqa: BLE001 — дедупликация не повод падать
                log.warning("модель не ответила про окно %d: %s", step, exc)
                sheet.unlink(missing_ok=True)
                continue
            groups, local_discarded = parse_review(answer, len(batch))
            write_json(
                cache_path,
                {
                    "groups": [{"same": m, "keep": k} for m, k in groups],
                    "discard": sorted(local_discarded),
                    "answer": answer[:400],
                },
            )
            sheet.unlink(missing_ok=True)

        for local_number, slide in enumerate(batch, 1):
            reviewed[slide.index] = reviewed.get(slide.index, 0) + 1
            if local_number in local_discarded:
                discard_votes[slide.index] = discard_votes.get(slide.index, 0) + 1

        for members, keep in groups:
            first = batch[members[0] - 1].index
            if cfg.llm_dedup:
                for number in members[1:]:
                    same.add((first, batch[number - 1].index))
            if cfg.llm_dedup and len(members) > 1:
                preferred.add(batch[keep - 1].index)

    # Кадр на стыке окон удаляем только при единогласной оценке. Одна ошибка
    # модели не должна уничтожить учебный материал.
    discarded = {
        index
        for index, votes in discard_votes.items()
        if votes == reviewed.get(index, 0)
    }
    useful = [slide for slide in slides if slide.index not in discarded]
    merged = merge_slides(useful, same, preferred, occluded, cfg.dedup_drift)
    log.info("цепочкой: %d слайдов (было %d), окон %d", len(merged), len(slides), len(windows))
    if progress:
        progress(1.0, f"осталось уникальных слайдов: {len(merged)}")
    return merged
