"""Рендер LaTeX-формул в картинки через matplotlib mathtext.

Нужно для PDF-движка на ReportLab, который сам математику не умеет. mathtext
покрывает не весь LaTeX, поэтому здесь выстроена лесенка деградации:
исходная формула -> «причёсанная» -> построчная разбивка окружений -> текст.
Если у пользователя стоит tectonic, используется движок `latex` и весь этот
файл не задействуется вовсе.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("frankenDoodle.math")

_READY = False
_CACHE: dict[str, "MathImage | None"] = {}

ENV_RE = re.compile(r"\\(begin|end)\{(aligned|align\*?|gather\*?|split|cases|array)\}(\{[^}]*\})?")
MATRIX_RE = re.compile(
    r"\\begin\{(?P<env>pmatrix|bmatrix|vmatrix|matrix|Bmatrix)\}"
    r"(?P<body>.*?)"
    r"\\end\{(?P=env)\}",
    re.DOTALL,
)
UNSUPPORTED_ENV = re.compile(r"\\begin\{(?:pmatrix|bmatrix|vmatrix|matrix|Bmatrix)\}")
PX_PER_PT = 320 / 72


@dataclass
class MathImage:
    path: Path
    width: float  # пункты
    height: float
    depth: float  # насколько уходит ниже базовой линии


def _init() -> None:
    global _READY
    if _READY:
        return
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["mathtext.fontset"] = "stix"  # есть кириллица в \mathrm
    matplotlib.rcParams["mathtext.default"] = "it"
    _READY = True


# --------------------------------------------------------------------------- #
# Приведение LaTeX к тому, что понимает mathtext
# --------------------------------------------------------------------------- #
def _replace_braced(text: str, command: str, replacement: str) -> str:
    """`\\text{a b}` -> `\\mathrm{a\\ b}` с учётом вложенных скобок."""
    out = []
    i = 0
    token = "\\" + command + "{"
    while True:
        j = text.find(token, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth = 1
        k = j + len(token)
        start = k
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        body = text[start : k - 1]
        out.append("\\" + replacement + "{" + body.replace(" ", "\\ ") + "}")
        i = k
    return "".join(out)


# mathtext знает не все привычные сокращения LaTeX
ALIASES = {
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\lt": "<",
    r"\gt": ">",
    r"\implies": r"\Rightarrow",
    r"\impliedby": r"\Leftarrow",
    r"\iff": r"\Leftrightarrow",
    r"\dots": r"\ldots",
    r"\bmod": r"\mathrm{mod}",
    r"\argmax": r"\mathrm{arg\,max}",
    r"\argmin": r"\mathrm{arg\,min}",
    r"\coloneqq": ":=",
    r"\varnothing": r"\emptyset",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\lvert": "|",
    r"\rvert": "|",
}
_ALIAS_RE = re.compile(
    "(?:" + "|".join(re.escape(k) for k in sorted(ALIASES, key=len, reverse=True)) + r")(?![a-zA-Z])"
)


def sanitize(latex: str) -> str:
    s = latex.strip()
    s = s.replace("\\displaystyle", "").replace("\\textstyle", "").replace("\\limits", "")
    s = _ALIAS_RE.sub(lambda m: ALIASES[m.group(0)], s)
    s = re.sub(r"\\(?:label|tag|nonumber|notag)\{[^}]*\}", "", s)
    for command, replacement in (
        ("text", "mathrm"),
        ("textrm", "mathrm"),
        ("textbf", "mathbf"),
        ("textit", "mathit"),
        ("operatorname", "mathrm"),
        ("mathbfit", "mathbf"),
    ):
        s = _replace_braced(s, command, replacement)
    s = s.replace("\\%", "\\ \\%").replace("\\&", "\\ ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_environments(latex: str) -> list[str]:
    """Многострочные окружения -> отдельные строки (mathtext их не знает)."""
    if not ENV_RE.search(latex):
        return [latex]
    body = ENV_RE.sub("", latex)
    lines = [l.strip() for l in re.split(r"\\\\", body)]
    return [l.replace("&", " ") for l in lines if l.strip()]


def can_render(latex: str) -> bool:
    return UNSUPPORTED_ENV.search(latex) is None


# --------------------------------------------------------------------------- #
def render(latex: str, cache_dir: Path, fontsize: float = 11.0) -> MathImage | None:
    """Картинка формулы или None, если mathtext не справился."""
    key = hashlib.sha1(f"{latex}|{fontsize}".encode()).hexdigest()[:20]
    # кэш в памяти живёт столько же, сколько процесс Streamlit; папка прогона —
    # нет, поэтому она часть ключа, а картинка перепроверяется на диске
    mem_key = (str(cache_dir), key)
    cached = _CACHE.get(mem_key)
    if cached is not None and cached.path.exists():
        return cached
    if mem_key in _CACHE and cached is None:
        return None

    if MATRIX_RE.search(latex):
        result = _render_matrix_expression(latex, cache_dir, fontsize, key)
    else:
        result = _render_uncached(latex, cache_dir, fontsize, key)
    _CACHE[mem_key] = result
    return result


def _split_top_level(text: str, separator: str) -> list[str]:
    """Разбить строки/колонки матрицы, не заходя внутрь фигурных скобок."""
    out: list[str] = []
    start = 0
    depth = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif char == "}" and (i == 0 or text[i - 1] != "\\"):
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, i):
            out.append(text[start:i].strip())
            i += len(separator)
            if separator == r"\\":
                spacing = re.match(r"\s*\[[^]]*\]", text[i:])
                if spacing:
                    i += spacing.end()
            start = i
            continue
        i += 1
    out.append(text[start:].strip())
    return out


def _paste_math(canvas, part: MathImage, x: int, y: int) -> None:
    from PIL import Image

    width = max(1, round(part.width * PX_PER_PT))
    height = max(1, round(part.height * PX_PER_PT))
    with Image.open(part.path) as source:
        image = source.convert("RGBA")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        canvas.alpha_composite(image, (x, y))


def _draw_matrix_delimiters(image, env: str, area: int, stroke: int) -> None:
    from PIL import ImageDraw

    if env == "matrix":
        return
    draw = ImageDraw.Draw(image)
    width, height = image.size
    top = stroke
    bottom = height - stroke - 1
    left = max(stroke, area // 3)
    right = width - left - 1
    tick = max(stroke * 2, area // 3)

    if env == "pmatrix":
        draw.arc((left, top, left + area, bottom), 90, 270, fill="black", width=stroke)
        draw.arc((right - area, top, right, bottom), -90, 90, fill="black", width=stroke)
    elif env == "bmatrix":
        draw.line((left + tick, top, left, top, left, bottom, left + tick, bottom), fill="black", width=stroke)
        draw.line((right - tick, top, right, top, right, bottom, right - tick, bottom), fill="black", width=stroke)
    elif env == "vmatrix":
        draw.line((left, top, left, bottom), fill="black", width=stroke)
        draw.line((right, top, right, bottom), fill="black", width=stroke)
    elif env == "Bmatrix":
        middle = height // 2
        quarter = max(stroke * 2, area // 3)
        draw.line(
            (
                left + tick, top,
                left, top + quarter,
                left + tick, middle,
                left, bottom - quarter,
                left + tick, bottom,
            ),
            fill="black",
            width=stroke,
            joint="curve",
        )
        draw.line(
            (
                right - tick, top,
                right, top + quarter,
                right - tick, middle,
                right, bottom - quarter,
                right - tick, bottom,
            ),
            fill="black",
            width=stroke,
            joint="curve",
        )


def _render_matrix(
    env: str, body: str, cache_dir: Path, fontsize: float, key: str
) -> MathImage | None:
    """Собрать матрицу из mathtext-картинок отдельных ячеек."""
    from PIL import Image

    rows = [_split_top_level(row, "&") for row in _split_top_level(body, r"\\")]
    if not rows or any(not row for row in rows):
        return None
    columns = max(len(row) for row in rows)
    rows = [row + [""] * (columns - len(row)) for row in rows]

    cells: list[list[MathImage | None]] = []
    for row_index, row in enumerate(rows):
        rendered_row: list[MathImage | None] = []
        for column_index, cell in enumerate(row):
            if not cell:
                rendered_row.append(None)
                continue
            cell_key = f"{key}_r{row_index}_c{column_index}"
            rendered = _render_uncached(cell, cache_dir, fontsize, cell_key)
            if rendered is None:
                return None
            rendered_row.append(rendered)
        cells.append(rendered_row)

    minimum = max(1, round(fontsize * 0.65 * PX_PER_PT))
    column_widths = [
        max(
            [minimum]
            + [
                round(row[column].width * PX_PER_PT)
                for row in cells
                if row[column] is not None
            ]
        )
        for column in range(columns)
    ]
    row_heights = [
        max([minimum] + [round(cell.height * PX_PER_PT) for cell in row if cell is not None])
        for row in cells
    ]
    column_gap = max(2, round(fontsize * 0.55 * PX_PER_PT))
    row_gap = max(2, round(fontsize * 0.20 * PX_PER_PT))
    delimiter_area = 0 if env == "matrix" else max(8, round(fontsize * 0.60 * PX_PER_PT))
    horizontal_pad = max(1, round(fontsize * 0.12 * PX_PER_PT))
    vertical_pad = max(1, round(fontsize * 0.16 * PX_PER_PT))
    content_width = sum(column_widths) + column_gap * (columns - 1)
    content_height = sum(row_heights) + row_gap * (len(rows) - 1)
    width = content_width + 2 * (delimiter_area + horizontal_pad)
    height = content_height + 2 * vertical_pad
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))

    y = vertical_pad
    for row_index, row in enumerate(cells):
        x = delimiter_area + horizontal_pad
        for column_index, cell in enumerate(row):
            if cell is not None:
                cell_width = round(cell.width * PX_PER_PT)
                cell_height = round(cell.height * PX_PER_PT)
                cell_x = x + (column_widths[column_index] - cell_width) // 2
                cell_y = y + (row_heights[row_index] - cell_height) // 2
                _paste_math(image, cell, cell_x, cell_y)
            x += column_widths[column_index] + column_gap
        y += row_heights[row_index] + row_gap

    stroke = max(2, round(fontsize * 0.08 * PX_PER_PT))
    _draw_matrix_delimiters(image, env, delimiter_area, stroke)
    path = cache_dir / f"m_{key}_matrix.png"
    cache_dir.mkdir(parents=True, exist_ok=True)
    image.save(path)
    point_height = height / PX_PER_PT
    depth = max(0.0, point_height / 2 - fontsize * 0.18)
    return MathImage(path, width / PX_PER_PT, point_height, depth)


def _render_matrix_expression(
    latex: str, cache_dir: Path, fontsize: float, key: str
) -> MathImage | None:
    """Склеить обычный mathtext и одну или несколько матриц в одну формулу."""
    from PIL import Image

    parts: list[MathImage] = []
    cursor = 0
    for index, match in enumerate(MATRIX_RE.finditer(latex)):
        prefix = latex[cursor : match.start()].strip()
        if prefix:
            plain = _render_uncached(prefix, cache_dir, fontsize, f"{key}_p{index}")
            if plain is None:
                return None
            parts.append(plain)
        matrix = _render_matrix(
            match.group("env"), match.group("body"), cache_dir, fontsize, f"{key}_m{index}"
        )
        if matrix is None:
            return None
        parts.append(matrix)
        cursor = match.end()
    suffix = latex[cursor:].strip()
    if suffix:
        plain = _render_uncached(suffix, cache_dir, fontsize, f"{key}_tail")
        if plain is None:
            return None
        parts.append(plain)
    if not parts or UNSUPPORTED_ENV.search(latex[cursor:]):
        return None

    above = max(part.height - part.depth for part in parts)
    below = max(part.depth for part in parts)
    gap = max(1, round(fontsize * 0.12 * PX_PER_PT))
    widths = [max(1, round(part.width * PX_PER_PT)) for part in parts]
    width = sum(widths) + gap * (len(parts) - 1)
    height = max(1, round((above + below) * PX_PER_PT))
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    x = 0
    for part, part_width in zip(parts, widths):
        y = round((above - (part.height - part.depth)) * PX_PER_PT)
        _paste_math(image, part, x, max(0, y))
        x += part_width + gap
    path = cache_dir / f"m_{key}.png"
    cache_dir.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return MathImage(path, width / PX_PER_PT, height / PX_PER_PT, below)


def _render_uncached(
    latex: str, cache_dir: Path, fontsize: float, key: str
) -> MathImage | None:
    _init()
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"m_{key}.png"
    prop = FontProperties(size=fontsize)

    for candidate in (latex.strip(), sanitize(latex)):
        if not candidate or not can_render(candidate):
            continue
        expr = f"${candidate}$"
        try:
            width, height, depth, _, _ = mathtext.MathTextParser("path").parse(
                expr, dpi=72, prop=prop
            )
            if not path.exists():
                mathtext.math_to_image(expr, str(path), prop=prop, dpi=320, format="png")
        except Exception as exc:  # noqa: BLE001 — падать из-за одной формулы нельзя
            log.debug("mathtext не осилил %r: %s", candidate[:60], exc)
            continue
        return MathImage(path=path, width=float(width), height=float(height), depth=float(depth))

    return None


def render_display(latex: str, cache_dir: Path, fontsize: float = 12.0) -> list[MathImage] | None:
    """Выключная формула: возвращает строки (окружения бьются построчно)."""
    lines = strip_environments(latex)
    images: list[MathImage] = []
    for line in lines:
        image = render(line, cache_dir, fontsize)
        if image is None:
            return None
        images.append(image)
    return images or None
