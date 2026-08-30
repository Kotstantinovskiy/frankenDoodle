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

    families = {
        BODY: (
            "DejaVuSerif.ttf",
            "DejaVuSerif-Bold.ttf",
            "DejaVuSerif-Italic.ttf",
            "DejaVuSerif-BoldItalic.ttf",
        ),
        HEAD: (
            "DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf",
            "DejaVuSans-Oblique.ttf",
            "DejaVuSans-BoldOblique.ttf",
        ),
        MONO: (
            "DejaVuSansMono.ttf",
            "DejaVuSansMono-Bold.ttf",
            "DejaVuSansMono-Oblique.ttf",
            "DejaVuSansMono-BoldOblique.ttf",
        ),
    }

    for family, files in families.items():
        variants = [f"{family}", f"{family}-Bold", f"{family}-Italic", f"{family}-BoldItalic"]
        for name, filename in zip(variants, files):
            path = font_dir / filename
            if not path.exists():  # у некоторых сборок matplotlib нет курсивов
                path = font_dir / files[0]
            pdfmetrics.registerFont(TTFont(name, str(path)))
        for bold in (0, 1):
            for italic in (0, 1):
                addMapping(family, bold, italic, variants[bold + 2 * italic])

    _REGISTERED = True
    return True
