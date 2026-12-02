"""Шрифты для ReportLab.

Берём DejaVu из поставки matplotlib: он уже есть в зависимостях, содержит
кириллицу и не требует ничего скачивать. Если вдруг файлов нет — откатываемся
на встроенные Helvetica/Times (тогда кириллица сломается, поэтому предупреждаем).
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("frankenDoodle.fonts")

BODY = "L2P-Body"
HEAD = "L2P-Head"
MONO = "L2P-Mono"

_REGISTERED = False

# regular, bold, italic, bold italic
_SERIF_FILES = (
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
    "DejaVuSerif-Italic.ttf",
    "DejaVuSerif-BoldItalic.ttf",
)
_SANS_FILES = (
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique.ttf",
    "DejaVuSans-BoldOblique.ttf",
)
_MONO_FILES = (
    "DejaVuSansMono.ttf",
    "DejaVuSansMono-Bold.ttf",
    "DejaVuSansMono-Oblique.ttf",
    "DejaVuSansMono-BoldOblique.ttf",
)


def _mpl_font_dir() -> Path | None:
    try:
        import matplotlib
    except ImportError:
        return None
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return path if path.is_dir() else None


def sans_bold_file() -> Path | None:
    """Файл жирного шрифта — нужен там, где рисуем поверх картинки."""
    directory = _mpl_font_dir()
    if directory is None:
        return None
    path = directory / "DejaVuSans-Bold.ttf"
    return path if path.is_file() else None


def _variant_paths(font_dir: Path, files: tuple[str, ...]) -> list[Path]:
    """Paths of the four variants in `files` order; a missing one falls back to the regular file."""
    paths: list[Path] = []
    for filename in files:
        path = font_dir / filename
        # у некоторых сборок matplotlib нет курсивов
        paths.append(path if path.exists() else font_dir / files[0])
    return paths


def register_fonts() -> bool:
    """True, если удалось поставить юникодные шрифты."""
    global _REGISTERED
    if _REGISTERED:
        return True

    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font_dir = _mpl_font_dir()
    if font_dir is None:
        log.warning("шрифты DejaVu не найдены — кириллица в PDF может не отрисоваться")
        return False

    families = {BODY: _SERIF_FILES, HEAD: _SANS_FILES, MONO: _MONO_FILES}
    for family, files in families.items():
        variants = [f"{family}", f"{family}-Bold", f"{family}-Italic", f"{family}-BoldItalic"]
        for name, path in zip(variants, _variant_paths(font_dir, files)):
            pdfmetrics.registerFont(TTFont(name, str(path)))
        for bold in (0, 1):
            for italic in (0, 1):
                addMapping(family, bold, italic, variants[bold + 2 * italic])

    _REGISTERED = True
    return True


SVG_SANS = "DejaVu Sans"
# SVG font-family names that should resolve to DejaVu (which has Cyrillic) inside svglib
_SVG_FAMILIES = (
    (_SANS_FILES, (SVG_SANS, "sans-serif", "Arial")),
    (_SERIF_FILES, ("DejaVu Serif", "serif", "Times New Roman")),
    (_MONO_FILES, ("DejaVu Sans Mono", "monospace", "Courier New")),
)
# (weight, style, ReportLab name suffix) in the order of the font file tuples
_SVG_VARIANTS = (
    ("normal", "normal", ""),
    ("bold", "normal", "-Bold"),
    ("normal", "italic", "-Italic"),
    ("bold", "italic", "-BoldItalic"),
)
_SVG_REGISTERED = False


def register_svg_fonts() -> bool:
    """Map common SVG font families to DejaVu for svglib; True when the fonts were found."""
    global _SVG_REGISTERED
    if _SVG_REGISTERED:
        return True

    from svglib.fonts import register_font

    font_dir = _mpl_font_dir()
    if font_dir is None:
        log.warning("шрифты DejaVu не найдены — кириллица в рисунках SVG может не отрисоваться")
        return False

    for files, svg_families in _SVG_FAMILIES:
        variant_paths = _variant_paths(font_dir, files)
        for (weight, style, suffix), path in zip(_SVG_VARIANTS, variant_paths):
            for family in svg_families:
                register_font(
                    family,
                    str(path),
                    weight=weight,
                    style=style,
                    rlgFontName=f"L2P-Svg-{family}{suffix}",
                )

    _SVG_REGISTERED = True
    return True
